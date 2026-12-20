package rpc

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"nook/internal/agent"
	"nook/internal/tools"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestInvalidContinuationRemainsAnswerable(t *testing.T) {
	for _, req := range []Request{{Decision: "invalid"}, {Decision: "once", UpdatedArgs: `{broken`}, {Decision: "once", UpdatedArgs: `[]`}, {Decision: "once", UpdatedArgs: `null`}} {
		ch := make(chan dialogResult[agent.ContinuationDecision], 1)
		s := &Server{out: io.Discard}
		s.continuations.pending = map[string]dialogEntry[struct{}, agent.ContinuationDecision]{"cont-1": {ch: ch}}
		req.ContinuationID = "cont-1"
		s.handleContinuationResponse(req)
		if _, ok := s.continuations.pending["cont-1"]; !ok {
			t.Fatalf("invalid response consumed waiter: %+v", req)
		}
		s.handleContinuationResponse(Request{ContinuationID: "cont-1", Decision: "once", UpdatedArgs: `{"path":"file"}`})
		select {
		case res := <-ch:
			if res.err != nil || res.ans.Outcome != agent.ContinuationOnce || res.ans.UpdatedArgs != `{"path":"file"}` {
				t.Fatalf("wrong answer: %+v", res)
			}
		default:
			t.Fatal("corrected answer did not unblock waiter")
		}
		s.handleContinuationResponse(Request{ContinuationID: "cont-1", Decision: "session"})
		select {
		case <-ch:
			t.Fatal("duplicate answer delivered")
		default:
		}
	}
}

func TestContinuationRegisteredAfterAbortDoesNotWait(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	s := &Server{out: io.Discard, done: make(chan struct{}), turnCtx: ctx}
	done := make(chan error, 1)
	go func() { _, err := s.confirmContinuation(agent.ContinuationRequest{ToolName: "read"}); done <- err }()
	select {
	case err := <-done:
		if err != context.Canceled {
			t.Fatalf("err=%v", err)
		}
	case <-time.After(time.Second):
		t.Fatal("cancelled continuation stuck")
	}
	s.continuations.mu.Lock()
	defer s.continuations.mu.Unlock()
	if len(s.continuations.pending) != 0 {
		t.Fatal("cancelled waiter retained")
	}
}

func TestContinuationCancellationRemovesRegisteredWaiter(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var output bytes.Buffer
	s := &Server{out: &output, done: make(chan struct{}), turnCtx: ctx}
	done := make(chan error, 1)
	go func() { _, err := s.confirmContinuation(agent.ContinuationRequest{ToolName: "read"}); done <- err }()
	deadline := time.Now().Add(time.Second)
	for {
		s.writeMu.Lock()
		emitted := output.Len() > 0
		s.writeMu.Unlock()
		if emitted {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("request not emitted")
		}
		time.Sleep(time.Millisecond)
	}
	cancel()
	select {
	case err := <-done:
		if err != context.Canceled {
			t.Fatalf("err=%v", err)
		}
	case <-time.After(time.Second):
		t.Fatal("cancelled waiter stuck")
	}
	s.continuations.mu.Lock()
	defer s.continuations.mu.Unlock()
	if len(s.continuations.pending) != 0 {
		t.Fatal("cancelled waiter retained")
	}
}

func TestAbortCleanupPrecedesNextTurnRegistration(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	s := &Server{out: io.Discard, turnCtx: ctx, turnCancel: cancel}
	// Pause abort after cancellation, while the old turn can already exit.
	s.approvals.mu.Lock()
	aborted := make(chan struct{})
	go func() { s.handleAbort(Request{}); close(aborted) }()
	<-ctx.Done()
	registered := make(chan struct{})
	ch := make(chan dialogResult[agent.ContinuationDecision], 1)
	go func() {
		s.turnMu.Lock()
		s.turnCtx = context.Background()
		s.continuations.mu.Lock()
		if s.continuations.pending == nil {
			s.continuations.pending = map[string]dialogEntry[struct{}, agent.ContinuationDecision]{}
		}
		s.continuations.pending["next-turn"] = dialogEntry[struct{}, agent.ContinuationDecision]{ch: ch}
		s.continuations.mu.Unlock()
		s.turnMu.Unlock()
		close(registered)
	}()
	select {
	case <-registered:
		s.approvals.mu.Unlock()
		<-aborted
		t.Fatal("next turn advanced before abort cleanup finished")
	case <-time.After(100 * time.Millisecond):
	}
	s.approvals.mu.Unlock()
	<-aborted
	<-registered
	select {
	case <-ch:
		t.Fatal("abort denied next turn's continuation")
	default:
	}
}

// The doom-loop guard over RPC: a model that asks for the same read
// five times gets a continuation_request (not an approval_request),
// the GUI denies it, and the turn settles with the structured
// reason repeated_tool_call_denied.
func TestContinuationRequestDeny(t *testing.T) {
	a, runner, _ := setupTestApp(t, "auto", []fakeStep{
		{kind: "tool", tool: "read", args: map[string]any{"path": "t.txt"}},
	})
	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "Read t.txt"})
	d.waitFor("response", 5*time.Second)
	cont := d.waitFor("continuation_request", 10*time.Second)
	if cont["tool"] != "read" {
		t.Fatalf("continuation tool = %v, want read", cont["tool"])
	}
	if cont["repeat_count"] != float64(5) {
		t.Fatalf("continuation repeat_count = %v, want 5", cont["repeat_count"])
	}
	id, _ := cont["id"].(string)
	if id == "" {
		t.Fatal("continuation_request has no id")
	}
	d.send(map[string]any{"id": "c1", "type": "continuation_response", "continuation_id": id, "decision": "deny"})
	resp := d.waitFor("response", 5*time.Second)
	if resp["type"] != "response" {
		t.Fatalf("continuation_response reply = %v", resp)
	}
	settled := d.waitFor("agent_settled", 10*time.Second)
	if settled["reason"] != "repeated_tool_call_denied" {
		t.Fatalf("settled reason = %v, want repeated_tool_call_denied", settled["reason"])
	}
	if settled["aborted"] == true {
		t.Fatalf("settled aborted = true, want false for a denied continuation")
	}
	errStr, _ := settled["error"].(string)
	if !strings.Contains(errStr, "repeated tool call denied") {
		t.Fatalf("settled error = %q, want it to mention the denial", errStr)
	}
	auditBytes, err := os.ReadFile(a.Store.AuditPath())
	if err != nil {
		t.Fatal(err)
	}
	entry := decodeSingleRPCAuditEntry(t, auditBytes)
	if entry.Kind != tools.AuditKindContinuation || entry.Decision != tools.AuditDispositionDenied || entry.Disposition != tools.AuditDispositionDenied || entry.OutcomeSource != tools.AuditSourceUser || entry.Approver != tools.AuditSourceUser {
		t.Fatalf("unexpected continuation explicit denial audit entry: %+v", entry)
	}
	if entry.Error != "repeated tool call denied" || entry.ToolCallID == "" || entry.InvocationID == "" {
		t.Fatalf("audit missing error or correlation IDs: %+v", entry)
	}
	if got := entry.Classify(); got.Kind != tools.AuditKindContinuation || got.Disposition != tools.AuditDispositionDenied || got.OutcomeSource != tools.AuditSourceUser {
		t.Fatalf("Classify() = %+v", got)
	}
	d.quit(t)
}

// The same guard, answered "once": the call runs a fifth time, then
// the streak restarts and trips again after four more repeats —
// answered "session" the second time, the turn finishes.
func TestContinuationRequestOnceThenSession(t *testing.T) {
	a, runner, _ := setupTestApp(t, "auto", []fakeStep{
		{kind: "tool", tool: "read", args: map[string]any{"path": "t.txt"}},
	})
	// The fake handler repeats its single step, so the model asks
	// for the same read on every call.
	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "Read t.txt"})
	d.waitFor("response", 5*time.Second)
	cont := d.waitFor("continuation_request", 10*time.Second)
	id, _ := cont["id"].(string)
	d.send(map[string]any{"id": "c1", "type": "continuation_response", "continuation_id": id, "decision": "once"})
	resp := d.waitFor("response", 5*time.Second)
	if resp["type"] != "response" {
		t.Fatalf("continuation_response reply = %v", resp)
	}
	// After "once" the streak restarts: four more identical calls
	// trip the guard again.
	cont2 := d.waitFor("continuation_request", 10*time.Second)
	id2, _ := cont2["id"].(string)
	if id2 == id {
		t.Fatal("second continuation_request reused the first id")
	}
	d.send(map[string]any{"id": "c2", "type": "continuation_response", "continuation_id": id2, "decision": "session"})
	d.waitFor("response", 5*time.Second)
	// Session-allowed: the call now runs freely until the fake
	// steps run out — the turn ends at the step cap with reason
	// max_turns, not with another continuation prompt.
	settled := d.waitFor("agent_settled", 10*time.Second)
	if settled["reason"] != "max_turns" {
		t.Fatalf("settled reason = %v, want max_turns after session allow", settled["reason"])
	}
	d.quit(t)
}

func TestContinuationRequestTimeout(t *testing.T) {
	a, runner, _ := setupTestApp(t, "auto", []fakeStep{
		{kind: "tool", tool: "read", args: map[string]any{"path": "t.txt"}},
	})
	observeRPCServer = func(s *Server) {
		s.approvalTimeout = 30 * time.Millisecond
	}
	t.Cleanup(func() { observeRPCServer = nil })

	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "Read t.txt"})
	d.waitFor("response", 5*time.Second)
	cont := d.waitFor("continuation_request", 10*time.Second)
	id, _ := cont["id"].(string)
	if id == "" {
		t.Fatal("continuation_request has no id")
	}

	settled := d.waitFor("agent_settled", 10*time.Second)
	if settled["reason"] != "continuation_timed_out" {
		t.Fatalf("settled reason = %v, want continuation_timed_out", settled["reason"])
	}
	if settled["outcome"] != "incomplete" {
		t.Fatalf("settled outcome = %v, want incomplete", settled["outcome"])
	}
	if settled["aborted"] == true {
		t.Fatalf("settled aborted = true, want false")
	}
	errStr, _ := settled["error"].(string)
	if !strings.Contains(errStr, "approval timed out") || !strings.Contains(errStr, "continuation request "+id) {
		t.Fatalf("settled error = %q, want timeout error naming %s", errStr, id)
	}

	// Expired continuation requests must reject late answers.
	d.send(map[string]any{"id": "late", "type": "continuation_response", "continuation_id": id, "decision": "once"})
	lateResp := d.waitFor("error", 5*time.Second)
	lateErr, _ := lateResp["error"].(string)
	if !strings.Contains(lateErr, "unknown continuation id") {
		t.Fatalf("late continuation_response error = %q, want unknown continuation id", lateErr)
	}

	auditBytes, err := os.ReadFile(a.Store.AuditPath())
	if err != nil {
		t.Fatal(err)
	}
	entry := decodeSingleRPCAuditEntry(t, auditBytes)
	if entry.Kind != tools.AuditKindContinuation || entry.Decision != tools.AuditDispositionTimedOut || entry.Disposition != tools.AuditDispositionTimedOut || entry.OutcomeSource != tools.AuditSourceTimeout || entry.Approver != tools.AuditSourceTimeout {
		t.Fatalf("unexpected continuation timeout audit classification: %+v", entry)
	}
	if entry.Reason != "continuation prompt timed out" || !strings.Contains(entry.Error, "continuation request "+id) || entry.ToolCallID == "" || entry.InvocationID == "" {
		t.Fatalf("audit missing timeout details or correlation IDs: %+v", entry)
	}
	if got := entry.Classify(); got.Kind != tools.AuditKindContinuation || got.Disposition != tools.AuditDispositionTimedOut || got.OutcomeSource != tools.AuditSourceTimeout || got.ToolCallID != entry.ToolCallID || got.InvocationID != entry.InvocationID {
		t.Fatalf("Classify() = %+v", got)
	}
	if strings.Contains(string(auditBytes), "repeated tool call denied") {
		t.Fatalf("audit entry recorded timeout as user denial: %s", auditBytes)
	}
	d.quit(t)
}

func TestApprovalRequestTimeoutBlocksOnlyInvocationAndAudits(t *testing.T) {
	a, runner, root := setupTestApp(t, "suggest", []fakeStep{
		{kind: "tool", tool: "bash", args: map[string]any{"command": "touch timedout.txt"}},
		{kind: "text", text: "continued after approval timeout"},
	})
	observeRPCServer = func(s *Server) {
		s.approvalTimeout = 30 * time.Millisecond
	}
	t.Cleanup(func() { observeRPCServer = nil })

	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "Write timedout.txt"})
	d.waitFor("response", 5*time.Second)

	appr := d.waitFor("approval_request", 10*time.Second)
	id, _ := appr["id"].(string)
	toolCallID, _ := appr["tool_call_id"].(string)
	invocationID, _ := appr["invocation_id"].(string)
	if id == "" || toolCallID == "" || invocationID == "" {
		t.Fatalf("approval_request missing IDs: %+v", appr)
	}

	toolEnd := d.waitFor("tool_end", 10*time.Second)
	if toolEnd["status"] != "error" || toolEnd["tool_call_id"] != toolCallID || toolEnd["invocation_id"] != invocationID {
		t.Fatalf("unexpected tool_end after approval timeout: %+v", toolEnd)
	}
	toolErr, _ := toolEnd["error"].(string)
	if !strings.Contains(toolErr, "approval timed out") || !strings.Contains(toolErr, id) {
		t.Fatalf("tool_end error = %q, want approval timeout naming %s", toolErr, id)
	}

	settled := d.waitFor("agent_settled", 10*time.Second)
	if settled["reason"] != "end_turn" {
		t.Fatalf("settled reason = %v, want end_turn (approval timeout must block only one invocation)", settled["reason"])
	}
	if _, err := os.Stat(filepath.Join(root, "timedout.txt")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("bash command awaiting approval created its file: %v", err)
	}

	auditBytes, err := os.ReadFile(a.Store.AuditPath())
	if err != nil {
		t.Fatal(err)
	}
	entry := decodeSingleRPCAuditEntry(t, auditBytes)
	if entry.Kind != tools.AuditKindApproval || entry.Tool != "bash" || entry.Decision != tools.AuditDispositionTimedOut || entry.Disposition != tools.AuditDispositionTimedOut || entry.OutcomeSource != tools.AuditSourceTimeout || entry.Approver != tools.AuditSourceTimeout {
		t.Fatalf("unexpected approval timeout audit classification: %+v", entry)
	}
	if entry.Reason != "Approval request timed out before a response arrived." || !strings.Contains(entry.Error, "approval request "+id) {
		t.Fatalf("audit missing timeout reason or error: %+v", entry)
	}
	if entry.ToolCallID != toolCallID || entry.InvocationID != invocationID {
		t.Fatalf("audit IDs (%q, %q) != request IDs (%q, %q)", entry.ToolCallID, entry.InvocationID, toolCallID, invocationID)
	}
	if got := entry.Classify(); got.Kind != tools.AuditKindApproval || got.Disposition != tools.AuditDispositionTimedOut || got.OutcomeSource != tools.AuditSourceTimeout || got.ToolCallID != toolCallID || got.InvocationID != invocationID {
		t.Fatalf("Classify() = %+v", got)
	}
	d.quit(t)
}

func TestApprovalRequestExplicitDenyAuditClassification(t *testing.T) {
	a, runner, root := setupTestApp(t, "suggest", []fakeStep{
		{kind: "tool", tool: "write", args: map[string]any{"path": "denied.txt", "content": "nope"}},
		{kind: "text", text: "understood denial"},
	})
	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "Write denied.txt"})
	d.waitFor("response", 5*time.Second)

	appr := d.waitFor("approval_request", 10*time.Second)
	id, _ := appr["id"].(string)
	toolCallID, _ := appr["tool_call_id"].(string)
	invocationID, _ := appr["invocation_id"].(string)
	d.send(map[string]any{"id": "a1", "type": "approval_response", "approval_id": id, "approved": false})
	resp := d.waitFor("response", 5*time.Second)
	if resp["type"] != "response" {
		t.Fatalf("approval_response reply = %v", resp)
	}

	settled := d.waitFor("agent_settled", 10*time.Second)
	if settled["reason"] != "end_turn" {
		t.Fatalf("settled reason = %v, want end_turn", settled["reason"])
	}
	if _, err := os.Stat(filepath.Join(root, "denied.txt")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("denied write reached disk: %v", err)
	}

	auditBytes, err := os.ReadFile(a.Store.AuditPath())
	if err != nil {
		t.Fatal(err)
	}
	entry := decodeSingleRPCAuditEntry(t, auditBytes)
	if entry.Kind != tools.AuditKindApproval || entry.Decision != tools.AuditDispositionDenied || entry.Disposition != tools.AuditDispositionDenied || entry.OutcomeSource != tools.AuditSourceUser || entry.Approver != tools.AuditSourceUser {
		t.Fatalf("unexpected explicit denial audit classification: %+v", entry)
	}
	if entry.Error != "" || entry.ToolCallID != toolCallID || entry.InvocationID != invocationID {
		t.Fatalf("audit error or IDs mismatch: %+v", entry)
	}
	if got := entry.Classify(); got.Kind != tools.AuditKindApproval || got.Disposition != tools.AuditDispositionDenied || got.OutcomeSource != tools.AuditSourceUser || got.ToolCallID != toolCallID || got.InvocationID != invocationID {
		t.Fatalf("Classify() = %+v", got)
	}
	d.quit(t)
}

func decodeSingleRPCAuditEntry(t *testing.T, data []byte) tools.AuditEntry {
	t.Helper()
	var matched []tools.AuditEntry
	for _, line := range strings.Split(strings.TrimSpace(string(data)), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		var entry tools.AuditEntry
		if err := json.Unmarshal([]byte(line), &entry); err != nil {
			t.Fatalf("decode audit line %q: %v", line, err)
		}
		switch entry.Kind {
		case tools.AuditKindApproval, tools.AuditKindContinuation, tools.AuditKindDenied, tools.AuditKindBash:
			matched = append(matched, entry)
		}
	}
	if len(matched) != 1 {
		t.Fatalf("got %d tool audit entries (%+v), want 1; raw=%s", len(matched), matched, data)
	}
	return matched[0]
}
