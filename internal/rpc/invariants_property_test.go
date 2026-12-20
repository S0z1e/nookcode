package rpc

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"nook/internal/agent"
	"nook/internal/app"
	"nook/internal/approvalmode"
	"nook/internal/llm"
	"nook/internal/tools"
)

// TestPropertyDialogBrokerConnectionScopeAndTeardown exercises randomized
// interleavings of all 3 dialog types (approvals, continuations, questions),
// set_approval_mode, abort, detach, shutdown, and wrong-ConnectionID responses.
func TestPropertyDialogBrokerConnectionScopeAndTeardown(t *testing.T) {
	t.Run("no_ghost_requests_after_shutdown", func(t *testing.T) {
		var buf bytes.Buffer
		s, _ := usageRegressionServer(t, false)
		s.out = &buf
		s.done = make(chan struct{})
		s.connectionID = "conn-shutdown"
		s.app.Cfg.SetApprovalMode(approvalmode.AskForApproval)
		s.shutdown()

		if ok, err := s.ask(agent.ApprovalRequest{ToolName: "write"}); ok || !errors.Is(err, errShutdown) {
			t.Fatalf("ask after shutdown = (%v, %v), want (false, errShutdown)", ok, err)
		}
		if _, err := s.confirmContinuation(agent.ContinuationRequest{ToolName: "read"}); !errors.Is(err, errShutdown) {
			t.Fatalf("confirmContinuation after shutdown = %v, want errShutdown", err)
		}
		if _, err := s.askQuestion(agent.QuestionRequest{}); !errors.Is(err, errShutdown) {
			t.Fatalf("askQuestion after shutdown = %v, want errShutdown", err)
		}
		if buf.Len() != 0 {
			t.Fatalf("ghost dialog frames emitted after shutdown: %s", buf.String())
		}
	})

	t.Run("randomized_interleaving_scope_and_mandatory_approval_preservation", func(t *testing.T) {
		rng := rand.New(rand.NewSource(4242))
		for iter := 0; iter < 40; iter++ {
			s, _ := usageRegressionServer(t, false)
			s.out = io.Discard
			s.done = make(chan struct{})
			s.connectionID = fmt.Sprintf("conn-%d", iter)
			s.app.Cfg.SetApprovalMode(approvalmode.AskForApproval)
			s.app.Cfg.Exec.Sandbox = true

			var wg sync.WaitGroup
			ctx, cancel := context.WithCancel(context.Background())

			// Launch mixed approvals (including Protected & mandatory git_status),
			// continuations, and questions.
			protectedApproved := make(chan bool, 2)
			wg.Add(4)
			go func() {
				defer wg.Done()
				ok, _ := s.ask(agent.ApprovalRequest{Context: ctx, ToolName: "write", Protected: true})
				protectedApproved <- ok
			}()
			go func() {
				defer wg.Done()
				ok, _ := s.ask(agent.ApprovalRequest{Context: ctx, ToolName: tools.GitStatusTool})
				protectedApproved <- ok
			}()
			go func() {
				defer wg.Done()
				_, _ = s.confirmContinuation(agent.ContinuationRequest{Context: ctx, ToolName: "read"})
			}()
			go func() {
				defer wg.Done()
				_, _ = s.askQuestion(agent.QuestionRequest{Context: ctx})
			}()

			// Wait briefly for waiters to register, then interleave wrong-conn replies,
			// auto mode switch, and teardown.
			time.Sleep(2 * time.Millisecond)

			s.handleApprovalResponse(Request{ApprovalID: "appr-other-1", ConnectionID: "wrong-conn", Approved: true})
			s.handleContinuationResponse(Request{ContinuationID: "cont-other-1", ConnectionID: "wrong-conn", Decision: "once"})
			s.handleQuestionResponse(Request{QuestionID: "quest-other-1", ConnectionID: "wrong-conn"})

			// Switch to auto: MUST NEVER auto-approve Protected or git_status!
			s.handleSetApprovalMode(Request{Mode: approvalmode.Auto})

			// Randomly tear down via abort, detach, cancel, or shutdown.
			switch rng.Intn(4) {
			case 0:
				s.handleAbort(Request{})
			case 1:
				s.detach()
			case 2:
				cancel()
			case 3:
				s.shutdown()
			}
			cancel()
			wg.Wait()
			close(protectedApproved)
			for ok := range protectedApproved {
				if ok {
					t.Fatalf("iter %d: auto mode or wrong-conn response approved a Protected/mandatory tool!", iter)
				}
			}

			s.approvals.mu.Lock()
			apprN := len(s.approvals.pending)
			s.approvals.mu.Unlock()
			s.continuations.mu.Lock()
			contN := len(s.continuations.pending)
			s.continuations.mu.Unlock()
			s.questions.mu.Lock()
			questN := len(s.questions.pending)
			s.questions.mu.Unlock()
			if apprN != 0 || contN != 0 || questN != 0 {
				t.Fatalf("iter %d: leaked dialog waiters appr=%d cont=%d quest=%d", iter, apprN, contN, questN)
			}
		}
	})
}

// TestPropertySlashCommandRPCAndREPLParity verifies that every command in
// app.BuiltinSlashCommands() parses and routes identically between REPL and RPC,
// including /help, /status, /export, /model (no arg), /image (no arg), and
// /sessions search (empty query).
func TestPropertySlashCommandRPCAndREPLParity(t *testing.T) {
	// 1. Every entry in BuiltinSlashCommands must parse and map cleanly.
	for _, spec := range app.BuiltinSlashCommands() {
		input := spec.Name
		if spec.Name == "/skill" {
			input = "/skill:demo"
		}
		cmd, ok := app.ParseSlashCommand(input)
		if !ok {
			t.Fatalf("BuiltinSlashCommands entry %q did not parse via ParseSlashCommand(%q)", spec.Name, input)
		}
		if cmd.RPCType != spec.RPCType {
			t.Fatalf("command %q RPCType = %q, spec says %q", input, cmd.RPCType, spec.RPCType)
		}
		if req := slashToRequest("req", cmd); req.Type != cmd.RPCType {
			t.Fatalf("slashToRequest(%q).Type = %q, want %q", input, req.Type, cmd.RPCType)
		}
		for _, alias := range spec.Aliases {
			acmd, aok := app.ParseSlashCommand(alias)
			if !aok || acmd.RPCType != spec.RPCType {
				t.Fatalf("alias %q of %q parsed as (%+v, %v), want RPCType %q", alias, spec.Name, acmd, aok, spec.RPCType)
			}
		}
	}

	// 2. Live RPC driver verification of all parity commands and newly wired types.
	d, a, _, _ := startTestDriver(t, "auto", []fakeStep{{kind: "text", text: "should not be called"}})
	defer d.quit(t)

	// /help and direct "help"
	for _, req := range []map[string]any{
		{"id": "h1", "type": "help"},
		{"id": "h2", "type": "prompt", "message": "/help"},
	} {
		d.send(req)
		resp := d.waitForResponse(req["id"].(string), 5*time.Second)
		data := resp["data"].(map[string]any)
		cmds, _ := data["commands"].([]any)
		if len(cmds) != len(app.BuiltinSlashCommands()) {
			t.Fatalf("%s returned %d commands, want %d", req["id"], len(cmds), len(app.BuiltinSlashCommands()))
		}
		if !strings.Contains(fmt.Sprint(data["text"]), "/export") {
			t.Fatalf("%s help text missing /export: %v", req["id"], data["text"])
		}
	}

	// /status and direct "status"
	for _, req := range []map[string]any{
		{"id": "st1", "type": "status"},
		{"id": "st2", "type": "prompt", "message": "/status"},
	} {
		d.send(req)
		resp := d.waitForResponse(req["id"].(string), 5*time.Second)
		data := resp["data"].(map[string]any)
		if data["model"] != "mock" || data["mode"] != "auto" || data["root"] != a.Root {
			t.Fatalf("%s status data = %v", req["id"], data)
		}
	}

	// /model with no arg lists models (parity with REPL, no longer errors set_model)
	d.send(map[string]any{"id": "m-list", "type": "prompt", "message": "/model"})
	mResp := d.waitForResponse("m-list", 5*time.Second)
	if provs, _ := mResp["data"].(map[string]any)["providers"].([]any); len(provs) != 1 {
		t.Fatalf("/model (no arg) providers = %v", mResp)
	}

	// /image with no arg lists pending images (and direct list_pending_images)
	for _, req := range []map[string]any{
		{"id": "img1", "type": "list_pending_images"},
		{"id": "img2", "type": "prompt", "message": "/image"},
	} {
		d.send(req)
		resp := d.waitForResponse(req["id"].(string), 5*time.Second)
		imgs, ok := resp["data"].(map[string]any)["images"].([]any)
		if !ok || len(imgs) != 0 {
			t.Fatalf("%s images = %v", req["id"], resp)
		}
	}

	// /export and direct "export"
	d.send(map[string]any{"id": "exp1", "type": "prompt", "message": "/export out.md"})
	expResp := d.waitForResponse("exp1", 5*time.Second)
	expData := expResp["data"].(map[string]any)
	if expData["exported"] != true || expData["path"] != filepath.Join(a.Root, "out.md") {
		t.Fatalf("/export data = %v", expData)
	}
	if _, err := os.Stat(filepath.Join(a.Root, "out.md")); err != nil {
		t.Fatalf("exported markdown not written: %v", err)
	}

	// /sessions search with empty query returns usage error (never sent to LLM)
	d.send(map[string]any{"id": "ss-empty", "type": "prompt", "message": "/sessions search"})
	if errResp := waitForReply(d, "ss-empty", 5*time.Second); errResp["type"] != "error" || !strings.Contains(fmt.Sprint(errResp["error"]), "Usage: /sessions search") {
		t.Fatalf("/sessions search (empty) = %v, want usage error", errResp)
	}
}

// TestInlineSteeringReturnsActiveTurnID verifies that single-step inline
// steer_prompt returns the non-empty active_turn_id of the steered turn.
func TestInlineSteeringReturnsActiveTurnID(t *testing.T) {
	a, runner, _ := setupTestApp(t, "auto", []fakeStep{{kind: "text", text: "unused"}})
	started := make(chan struct{})
	release := make(chan struct{})
	onceStart := sync.OnceFunc(func() { close(started) })
	onceRelease := sync.OnceFunc(func() { close(release) })
	reply := fakeHandler(t, []fakeStep{
		{kind: "text", text: "first"},
		{kind: "text", text: "steered reply"},
	})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		onceStart()
		select {
		case <-release:
		case <-r.Context().Done():
			return
		}
		reply(w, r)
	}))
	defer srv.Close()
	defer onceRelease()
	a.Cfg.Client.BaseURL = srv.URL + "/v1"

	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "initial task"})
	p1Resp := d.waitForResponse("p1", 5*time.Second)
	activeTurnID := p1Resp["data"].(map[string]any)["turn_id"].(string)
	<-started

	d.send(map[string]any{"id": "st1", "type": "steer_prompt", "message": "pivot now"})
	stResp := d.waitForResponse("st1", 5*time.Second)
	stData := stResp["data"].(map[string]any)
	if stData["disposition"] != "steered" || stData["active_turn_id"] != activeTurnID {
		t.Fatalf("inline steer response = %v, want disposition=steered and active_turn_id=%q", stData, activeTurnID)
	}
	onceRelease()
	d.waitFor("agent_settled", 10*time.Second)
	d.quit(t)
}

// TestConcurrentHistoryAndStatusQueriesRaceFree verifies handleQuery("history")
// (via published st.store.Load()) and handleQuery("status") (via published st.status)
// are race-free alongside concurrent Store.Append and refreshState.
func TestConcurrentHistoryAndStatusQueriesRaceFree(t *testing.T) {
	a, runner, _ := setupTestApp(t, "auto", []fakeStep{{kind: "text", text: "ok"}})
	s := &Server{app: a, runner: runner, out: io.Discard}
	s.refreshState()

	done := make(chan struct{})
	go func() {
		defer close(done)
		for i := 0; i < 100; i++ {
			s.handleQuery(Request{Type: "status"})
			s.handleQuery(Request{Type: "history"})
		}
	}()
	for i := 0; i < 50; i++ {
		msg := llm.Message{Role: "user", Content: fmt.Sprintf("msg-%d", i)}
		if err := a.Store.Append(msg); err != nil {
			t.Fatal(err)
		}
		a.History = append(a.History, msg)
		s.refreshState()
	}
	<-done
}

// TestTurnSettledBeforeNextPromptStarted verifies agent_settled is always
// emitted with a lower sequence number than the next prompt's "started" ack.
func TestTurnSettledBeforeNextPromptStarted(t *testing.T) {
	d, _, _, _ := startTestDriver(t, "auto", []fakeStep{
		{kind: "text", text: "one"},
		{kind: "text", text: "two"},
	})
	defer d.quit(t)
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "first"})
	d.waitForResponse("p1", 5*time.Second)
	settled1 := d.waitFor("agent_settled", 5*time.Second)
	d.send(map[string]any{"id": "p2", "type": "prompt", "message": "second"})
	resp2 := d.waitForResponse("p2", 5*time.Second)
	if resp2["data"].(map[string]any)["disposition"] != "started" {
		t.Fatalf("second prompt disposition = %v, want started", resp2)
	}
	if resp2["sequence"].(float64) <= settled1["sequence"].(float64) {
		t.Fatalf("second prompt started seq %v preceded first agent_settled seq %v", resp2["sequence"], settled1["sequence"])
	}
	d.waitFor("agent_settled", 5*time.Second)
}
