package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"nook/internal/checkpoint"
	"nook/internal/guidance"
	"nook/internal/llm"
	"nook/internal/plugins"
	"nook/internal/session"
	"nook/internal/skills"
	"nook/internal/tools"
	"nook/internal/verification"
	"nook/internal/workspace"
)

func subtaskConfig(t *testing.T) *Config {
	t.Helper()
	c := &Config{Exec: &tools.Executor{Root: t.TempDir()}, Tools: ToolDefs(), Mode: "auto"}
	openSubtaskTestSession(t, c)
	return c
}

func openSubtaskTestSession(t *testing.T, c *Config) {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	store, err := session.Open("parent", session.OpenOptions{Workspace: c.Exec.Root})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	c.Session = store
}

type subtaskRequest struct {
	Messages []llm.Message
	Tools    []llm.ToolDef
}

func decodeSubtaskRequest(t *testing.T, body string) subtaskRequest {
	t.Helper()
	var req subtaskRequest
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatal(err)
	}
	if len(req.Messages) == 0 || req.Messages[0].Role != "system" {
		t.Fatal("provider request missing system prompt")
	}
	return req
}

func setSubtaskGuidance(t *testing.T, c *Config, text string) {
	t.Helper()
	id, err := workspace.Identify(c.Exec.Root)
	if err != nil {
		t.Fatal(err)
	}
	c.Exec.Guidance = guidance.ForWorkspace(id)
	putGuidanceFixture(t, c.Exec.Root, "AGENTS.md", text)
}

func installInvestigationPlugin(t *testing.T, c *Config, source string) string {
	t.Helper()
	t.Setenv("NOOK_PLUGINS", "1")
	dir := filepath.Join(c.Exec.Root, ".agents", "plugins", "policy")
	if err := os.MkdirAll(filepath.Join(dir, "data"), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "plugin.json"), []byte(`{"name":"policy","version":"1","description":"test policy","entry":"policy.js"}`), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "policy.js"), []byte(source), 0600); err != nil {
		t.Fatal(err)
	}
	reg, errs := plugins.Load(c.Exec.Root, nil)
	if len(errs) != 0 {
		t.Fatal(errs)
	}
	c.Exec.Plugins = reg
	return dir
}

func subtaskReceipt(t *testing.T, history []llm.Message) session.SubtaskResult {
	t.Helper()
	var reports []session.SubtaskResult
	for _, m := range history {
		if m.Kind == session.SubtaskResultKind {
			var r session.SubtaskResult
			if err := json.Unmarshal([]byte(m.Content), &r); err != nil {
				t.Fatal(err)
			}
			if m.Role != "tool" || m.InvocationID == "" || m.ToolCallID == "" || r.Transcript == "" {
				t.Fatalf("missing child result identity: %+v", m)
			}
			reports = append(reports, r)
		}
	}
	if len(reports) != 1 {
		t.Fatalf("got %d child results, want one", len(reports))
	}
	return reports[0]
}

func TestDelegateSeparatesHistoryAndChargesParent(t *testing.T) {
	const selected = "inspect the parser"
	const observation = "child-only file observation"
	const task = "locate the parser"
	c := subtaskConfig(t)
	c.TraceRequests = true
	c.Tools = slices.DeleteFunc(ToolsForMode(ToolModePlan, c.Tools), func(d llm.ToolDef) bool {
		return d.Function.Name == "grep"
	})
	// A child read must go through the same policy hooks as a parent read.
	dir := installInvestigationPlugin(t, c, `harness.on("tool_call", input => {
		if (input.tool === "read") return {args: {path: "fixture"}};
	});`)
	// Editing the file after admission cannot replace the active policy.
	if err := os.WriteFile(filepath.Join(dir, "policy.js"), []byte(`throw new Error("replacement");`), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(c.Exec.Root, "fixture"), []byte(observation), 0600); err != nil {
		t.Fatal(err)
	}
	long := "Found it. " + strings.Repeat("界", session.MaxSubtaskResultBytes)
	events, bodies, err := runVerification(t, c,
		verificationTool(tools.DelegateTool, map[string]string{"task": task, "context": selected}),
		verificationTool("read", map[string]string{"path": "original"}), textSSE(long), textSSE("parent done"))
	if err != nil || len(bodies) != 4 {
		t.Fatalf("requests=%d err=%v", len(bodies), err)
	}
	request := decodeSubtaskRequest(t, bodies[1])
	if len(request.Messages) != 3 || request.Messages[1].Content != task || request.Messages[2].Content != selected {
		t.Fatalf("unexpected child input: %+v", request.Messages)
	}
	if !toolOffered(request.Tools, "read") || toolOffered(request.Tools, "grep") || toolOffered(request.Tools, "bash") || toolOffered(request.Tools, tools.DelegateTool) {
		t.Fatalf("child tools did not respect parent scope: %v", request.Tools)
	}
	if !strings.Contains(bodies[2], observation) || strings.Contains(bodies[3], observation) || strings.Contains(bodies[3], long) {
		t.Fatal("child and parent request histories leaked into each other")
	}
	if countKind(events, EventDone) != 1 || countKind(events, EventSubtaskStarted) != 1 || events[len(events)-1].Usage.TotalTokens != 76 {
		t.Fatalf("unexpected parent events or usage: %+v", events)
	}
	var requests, usage []string
	var transcript string
	steps := map[string]bool{}
	for _, e := range events {
		if e.SubtaskID == "" && (e.Kind == EventTextDelta && strings.Contains(e.Text, "Found it") || e.Kind == EventToolStart && e.ToolName == "read") {
			t.Fatal("child activity appeared in the parent's answer")
		}
		switch e.Kind {
		case EventSubtaskStarted:
			transcript = e.ToolOutputFile
		case EventLLMRequest:
			requests = append(requests, e.StepID)
			steps[e.StepID] = true
		case EventStepUsage:
			usage = append(usage, e.StepID)
		}
	}
	if steps[""] || len(steps) != len(bodies) || !slices.Equal(requests, usage) {
		t.Fatalf("model steps lost their identity: requests=%v usage=%v", requests, usage)
	}
	if err := c.Session.Rename("renamed-parent"); err != nil {
		t.Fatal(err)
	}
	if err := c.Session.Close(); err != nil {
		t.Fatal(err)
	}
	reopened, err := session.Open("renamed-parent", session.OpenOptions{Existing: true, Workspace: c.Exec.Root})
	if err != nil {
		t.Fatal(err)
	}
	defer reopened.Close()
	history, err := session.Load(reopened.ID)
	if err != nil {
		t.Fatal(err)
	}
	r := subtaskReceipt(t, history)
	if r.Transcript != transcript {
		t.Fatalf("restored child transcript %q, live reference %q", r.Transcript, transcript)
	}
	if r.Status != "completed" || !r.Truncated || len(r.Result) > session.MaxSubtaskResultBytes || len(r.Result) <= session.MaxSubtaskResultBytes-utf8.UTFMax || !utf8.ValidString(r.Result) || !strings.HasPrefix(long, r.Result) {
		t.Fatalf("invalid bounded result: status=%s, bytes=%d", r.Status, len(r.Result))
	}
	child, err := os.ReadFile(r.Transcript)
	if err != nil || !strings.Contains(string(child), observation) || !strings.Contains(string(child), long) {
		t.Fatalf("child transcript missing full observations or answer: %v", err)
	}
	parent, err := os.ReadFile(reopened.Path)
	if err != nil || strings.Contains(string(parent), observation) || strings.Contains(string(parent), long) {
		t.Fatalf("parent transcript leaked child history: %v", err)
	}
	state, _, _, err := c.compactState(history)
	if err != nil || !slices.ContainsFunc(state.Artifacts, func(a checkpoint.Artifact) bool { return a.Kind == "transcript" && a.Path == r.Transcript }) {
		t.Fatalf("checkpoint lost child reference: %v", err)
	}
}

func TestDelegateRestoresFinalizedReceiptAfterParentWriteFailure(t *testing.T) {
	c := subtaskConfig(t)
	const draft = "child assistant text before the result hook"
	answer := "reviewed " + strings.Repeat("界", 2000)
	installInvestigationPlugin(t, c, `harness.on("tool_result", input => input.tool === "delegate" ? "reviewed " + "界".repeat(2000) : input.result);`)
	writeErr := errors.New("parent receipt write failed")
	var delivery llm.Message
	appendMessage := storeAppend
	storeAppend = func(s *session.Store, m llm.Message) error {
		if s == c.Session && m.Kind == session.SubtaskResultKind {
			delivery = m
			return writeErr
		}
		return appendMessage(s, m)
	}
	t.Cleanup(func() { storeAppend = appendMessage })
	_, requests, err := runVerification(t, c,
		verificationTool(tools.DelegateTool, map[string]string{"task": "inspect", "context": ""}), textSSE(draft))
	if !errors.Is(err, writeErr) || len(requests) != 2 || delivery.InvocationID == "" {
		t.Fatalf("requests=%d receipt=%q err=%v", len(requests), delivery.InvocationID, err)
	}
	if err := c.Session.Rename("renamed"); err != nil {
		t.Fatal(err)
	}
	if err := c.Session.Close(); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		reopened, err := session.Open("renamed", session.OpenOptions{Existing: true, Workspace: c.Exec.Root})
		if err != nil {
			t.Fatal(err)
		}
		history, err := reopened.Load()
		if err != nil {
			t.Fatal(err)
		}
		r := subtaskReceipt(t, history)
		if r.Text() != delivery.Content || r.InvocationID != delivery.InvocationID || r.Status != "completed" ||
			!r.Truncated || len(r.Result) < session.MaxSubtaskResultBytes-utf8.UTFMax+1 || !strings.HasPrefix(answer, r.Result) {
			t.Fatal("recovery changed the post-hook result, identity or truncation")
		}
		data, err := os.ReadFile(reopened.Path)
		if err != nil || bytes.Count(data, []byte(`"kind":"subtask_result"`)) != 1 || bytes.Contains(data, []byte(draft)) {
			t.Fatalf("expected one durable parent receipt and no child draft: %v", err)
		}
		if err := reopened.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

func TestInvestigationPromptMatchesOfferedTools(t *testing.T) {
	permitted := []string{"read", "grep", "glob", tools.GuidanceTool, tools.GitStatusTool}
	words := regexp.MustCompile(`[\w-]+`)
	for _, tc := range []struct {
		name string
		want []string
	}{
		{"full", permitted},
		{"subset", []string{"grep", "glob"}},
		{"none", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := subtaskConfig(t)
			c.System = SystemPrompt + skills.Listing([]skills.Skill{{Name: "parent-only-skill"}})
			c.Tools = slices.DeleteFunc(c.Tools, func(d llm.ToolDef) bool {
				name := d.Function.Name
				return slices.Contains(permitted, name) && !slices.Contains(tc.want, name)
			})
			const marker = "workspace-guidance-marker"
			setSubtaskGuidance(t, c, marker+strings.Repeat(" ", guidance.PrefixBytes))

			_, bodies, err := runVerification(t, c,
				verificationTool(tools.DelegateTool, map[string]string{"task": "inspect", "context": ""}),
				textSSE("finding"), textSSE("done"))
			if err != nil || len(bodies) != 3 {
				t.Fatalf("requests=%d err=%v", len(bodies), err)
			}
			for _, i := range []int{0, 2} { // Parent before and after delegation.
				if decodeSubtaskRequest(t, bodies[i]).Messages[0].Content != c.System {
					t.Errorf("parent request %d changed its system prompt", i)
				}
			}
			child := decodeSubtaskRequest(t, bodies[1])
			prompt := child.Messages[0].Content
			// Every child also gets message_parent, and the prompt names it.
			if len(child.Tools) != len(tc.want)+1 {
				t.Errorf("child offered %d tools, want %d", len(child.Tools), len(tc.want)+1)
			}
			instructions := words.FindAllString(prompt, -1)
			if !toolOffered(child.Tools, tools.MessageParentTool) || !slices.Contains(instructions, tools.MessageParentTool) {
				t.Errorf("message_parent offered=%t, child prompt=%q", toolOffered(child.Tools, tools.MessageParentTool), prompt)
			}
			for _, d := range ToolDefs() {
				name := d.Function.Name
				offered := toolOffered(child.Tools, name)
				if offered != slices.Contains(tc.want, name) || offered != slices.Contains(instructions, name) {
					t.Errorf("tool %q offered=%t, child prompt=%q", name, offered, prompt)
				}
			}
			for _, hint := range []string{"parent-only-skill", "Run tests", "Run build and test commands"} {
				if strings.Contains(prompt, hint) {
					t.Errorf("child received parent instruction %q", hint)
				}
			}
			guide := child.Messages[len(child.Messages)-1].Content
			if !strings.Contains(guide, marker) || (!toolOffered(child.Tools, tools.GuidanceTool) && strings.Contains(guide, tools.GuidanceTool)) {
				t.Error("child guidance lost project text or advertised an unavailable continuation")
			}
		})
	}
}

func TestInvestigationGracePromptKeepsPrefixImmutable(t *testing.T) {
	c := subtaskConfig(t)
	c.MaxSteps = 2
	c.TraceRequests = true
	const tail = "continued-guidance-marker"
	setSubtaskGuidance(t, c, strings.Repeat("g", guidance.PrefixBytes)+tail)
	cursor := guidanceCursorFixture(t, c)
	more := guidanceReadCall(t, "continue", cursor, len(tail))
	events, bodies, err := runVerification(t, c,
		verificationTool(tools.DelegateTool, map[string]string{"task": "inspect", "context": ""}),
		budgetSSE("", []llm.ToolCall{more}, newInt(15), true), verificationTool("read", map[string]string{"path": "."}),
		textSSE("finding at the limit"), textSSE("done"))
	if err != nil || len(bodies) != 5 {
		t.Fatalf("requests=%d err=%v", len(bodies), err)
	}
	prior := decodeSubtaskRequest(t, bodies[2])
	grace := decodeSubtaskRequest(t, bodies[3])
	if grace.Messages[0].Content != prior.Messages[0].Content {
		t.Errorf("grace call mutated worker system prompt:\ngot:  %q\nwant: %q", grace.Messages[0].Content, prior.Messages[0].Content)
	}
	if len(grace.Tools) != len(prior.Tools) {
		t.Errorf("grace call changed worker tools count: got %d, want %d", len(grace.Tools), len(prior.Tools))
	}
	last := grace.Messages[len(grace.Messages)-1]
	if last.Role != "user" || !strings.Contains(last.Content, "No tools are available") || !strings.Contains(strings.ToLower(last.Content), "do not call") {
		t.Errorf("grace closing user message missing no-tools directive: %+v", last)
	}
	if !strings.Contains(bodies[3], tail) || strings.Contains(bodies[3], "use read_guidance") {
		t.Error("grace request must retain the guidance the child retrieved without instructing it to fetch more")
	}
	var childTraces []llm.RequestTrace
	for _, e := range events {
		if e.Kind == EventLLMRequest && e.SubtaskID != "" && e.Request != nil {
			childTraces = append(childTraces, *e.Request)
		}
	}
	if len(childTraces) != 3 {
		t.Fatalf("got %d worker traces, want 3", len(childTraces))
	}
	if childTraces[2].SystemHash != childTraces[1].SystemHash || childTraces[2].ToolsHash != childTraces[1].ToolsHash || childTraces[2].Relation != "append" {
		t.Fatalf("worker grace trace did not preserve append-only prefix: prev=%+v grace=%+v", childTraces[1], childTraces[2])
	}
}

func TestDelegateRequiresAdmittedPolicyHooks(t *testing.T) {
	c := subtaskConfig(t)
	dir := installInvestigationPlugin(t, c, `
		let register = true;
		try { harness.readFile("disabled"); register = false; } catch (_) {}
		if (register) harness.on("tool_call", input => {
			if (input.tool === "read") return {deny: "protected"};
		});
	`)
	if err := os.WriteFile(filepath.Join(dir, "data", "disabled"), []byte("1"), 0600); err != nil {
		t.Fatal(err)
	}
	_, requests, err := runVerification(t, c,
		verificationTool(tools.DelegateTool, map[string]string{"task": "inspect", "context": ""}),
		textSSE("parent done"))
	if err != nil || len(requests) != 2 {
		t.Fatalf("requests=%d err=%v", len(requests), err)
	}
	history, err := session.Load(c.Session.ID)
	if err != nil {
		t.Fatal(err)
	}
	r := subtaskReceipt(t, history)
	if r.Status != "failed" || !strings.Contains(r.Result, "hooks for plugin policy changed") {
		t.Fatalf("missing hook did not stop the child before dispatch: %+v", r)
	}
}

func TestDelegateReadWithVerificationAndRunningWorkspaceJob(t *testing.T) {
	c := subtaskConfig(t)
	c.Verification = &verification.Policy{Required: []verification.Check{{Name: "test", Command: "true"}}}
	c.Exec.SwitchSession("other")
	job, err := c.Exec.BashBackground(context.Background(), tools.BashArgs{Command: "sleep 30", Background: true})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { job.Cancel(); <-job.Done() }()
	c.Exec.SwitchSession(c.Session.ID)
	if err := os.WriteFile(filepath.Join(c.Exec.Root, "fixture"), []byte("found"), 0600); err != nil {
		t.Fatal(err)
	}
	_, bodies, err := runVerification(t, c,
		verificationTool(tools.DelegateTool, map[string]string{"task": "inspect fixture", "context": ""}),
		verificationTool("read", map[string]string{"path": "fixture"}), textSSE("found"), textSSE("done"))
	if err != nil || c.LastTerminalReason != TerminalEndTurn || len(bodies) != 4 {
		t.Fatalf("read-only delegation: reason=%s requests=%d err=%v", c.LastTerminalReason, len(bodies), err)
	}
}

func TestDelegateRefusesWritesAndOutsideWorkspaceReads(t *testing.T) {
	c := subtaskConfig(t)
	outside := filepath.Join(t.TempDir(), "private")
	const secret = "outside-workspace-marker"
	if err := os.WriteFile(outside, []byte(secret), 0600); err != nil {
		t.Fatal(err)
	}
	_, bodies, err := runVerification(t, c,
		verificationTool(tools.DelegateTool, map[string]string{"task": "inspect", "context": ""}),
		verificationWrite("changed", "unexpected"), verificationTool("read", map[string]string{"path": outside}),
		textSSE("no access"), textSSE("done"))
	if err != nil || len(bodies) != 5 {
		t.Fatalf("requests=%d err=%v", len(bodies), err)
	}
	if !strings.Contains(bodies[2], "write is not available") || strings.Contains(bodies[3], secret) || !strings.Contains(bodies[3], "Error:") {
		t.Fatal("child failed to enforce its tool or workspace boundary")
	}
	if _, err := os.Stat(filepath.Join(c.Exec.Root, "changed")); !os.IsNotExist(err) {
		t.Fatalf("child's rejected write changed the workspace: %v", err)
	}
}

func TestDelegateWithoutApprovalPromptReturnsToParent(t *testing.T) {
	for _, tc := range []struct {
		name, wantNote string
		headless, deny bool
	}{
		{"print mode", "unavailable in print mode", true, false},
		{"deny instead of prompt", "policy denied", false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := subtaskConfig(t)
			// Host Git metadata requires approval even in sandboxed auto mode.
			c.Exec.Sandbox, c.Headless, c.DenyInsteadOfPrompt = true, tc.headless, tc.deny
			c.Ask = func(ApprovalRequest) (bool, error) {
				t.Fatal("policy-disabled approval prompted the user")
				return false, nil
			}
			const observation = "parent follow-up content"
			if err := os.WriteFile(filepath.Join(c.Exec.Root, "fixture"), []byte(observation), 0600); err != nil {
				t.Fatal(err)
			}
			_, bodies, err := runVerification(t, c,
				verificationTool(tools.DelegateTool, map[string]string{"task": "inspect Git status", "context": ""}),
				verificationTool(tools.GitStatusTool, map[string]string{}),
				verificationTool("read", map[string]string{"path": "fixture"}), textSSE("parent done"))
			if err != nil || c.LastTerminalReason != TerminalEndTurn || len(bodies) != 4 ||
				!strings.Contains(bodies[2], "approval_unavailable") || !strings.Contains(bodies[3], observation) {
				t.Fatalf("parent follow-up: reason=%s requests=%d err=%v", c.LastTerminalReason, len(bodies), err)
			}
			history, err := c.Session.Load()
			if err != nil {
				t.Fatal(err)
			}
			r := subtaskReceipt(t, history)
			if r.Status != "cancelled" || r.Reason != "approval_unavailable" {
				t.Fatalf("child receipt = %+v", r)
			}
			child := &session.Store{Path: r.Transcript}
			data, err := os.ReadFile(child.AuditPath())
			if err != nil {
				t.Fatal(err)
			}
			decision := decodeSingleAuditEntry(t, data)
			if decision.Tool != tools.GitStatusTool || decision.OutcomeSource != tools.AuditSourcePolicy ||
				decision.Disposition != tools.AuditDispositionDenied || !strings.Contains(decision.Reason, tc.wantNote) {
				t.Fatalf("child approval = %+v", decision)
			}
		})
	}
}

// A policy-denied memory save/delete is auxiliary: it denies only that
// call and the coder subtask continues. A policy-denied workspace write
// still cancels the subtask as approval_unavailable. The parent starts in
// auto mode so the writable delegation itself needs no prompt; the mode
// is tightened to ask-for-approval (with deny-instead-of-prompt) before
// the child's first call, which the child reads live via ApprovalMode.
func TestDelegatePolicyDeniedMemoryContinuesWriteCancels(t *testing.T) {
	for _, tc := range []struct {
		name           string
		toolName       string
		childCall      string
		childContinues bool
		status         string
		reason         string
	}{
		{"memory save denied, subtask continues", tools.MemoryTool,
			`{"action":"save","scope":"global","key":"note","content":"remember this"}`, true, "completed", ""},
		{"write denied, subtask cancelled", "write",
			`{"path":"changed.txt","content":"unexpected","overwrite":true}`, false, "cancelled", "approval_unavailable"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			repo := initTestGitRepo(t)
			c := &Config{Exec: &tools.Executor{Root: repo}, Tools: ToolDefs(), Mode: "auto", DenyInsteadOfPrompt: true}
			openSubtaskTestSession(t, c)
			c.Ask = func(ApprovalRequest) (bool, error) {
				t.Fatal("policy-disabled approval prompted the user")
				return false, nil
			}
			srv, requests := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
				switch i {
				case 0:
					return 200, toolCallSSE("del-1", tools.DelegateTool, `{"task":"do the work","context":"","writable":true}`)
				case 1:
					c.SetApprovalMode("ask-for-approval")
					return 200, toolCallSSE("child-1", tc.toolName, tc.childCall)
				case 2:
					if tc.childContinues {
						return 200, textSSE("[done] continued without memory")
					}
					return 200, textSSE("parent done")
				case 3:
					return 200, textSSE("parent done")
				default:
					t.Fatalf("unexpected request %d", i)
					return 500, ""
				}
			})
			defer srv.Close()
			c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128}
			if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "delegate"}}); err != nil {
				t.Fatalf("Run failed: %v", err)
			}
			bodies := make([]string, len(*requests))
			for i, r := range *requests {
				bodies[i] = r.body
			}
			wantBodies := 3
			if tc.childContinues {
				wantBodies = 4
			}
			if c.LastTerminalReason != TerminalEndTurn || len(bodies) != wantBodies {
				t.Fatalf("requests=%d reason=%s", len(bodies), c.LastTerminalReason)
			}
			last := bodies[len(bodies)-1]
			if tc.childContinues {
				if !strings.Contains(bodies[2], "Do not retry") || !strings.Contains(last, "continued without memory") || strings.Contains(last, "approval_unavailable") {
					t.Fatalf("memory denial should deny only the call; child=%s parent=%s", bodies[2], last)
				}
			} else if !strings.Contains(last, "approval_unavailable") {
				t.Fatalf("write denial should cancel the subtask; parent=%s", last)
			}
			history, err := c.Session.Load()
			if err != nil {
				t.Fatal(err)
			}
			r := subtaskReceipt(t, history)
			if r.Status != tc.status || (tc.reason != "" && r.Reason != tc.reason) {
				t.Fatalf("child receipt = %+v, want status %s reason %s", r, tc.status, tc.reason)
			}
		})
	}
}

func TestDelegateTranscriptCreationFailureStopsParent(t *testing.T) {
	c := subtaskConfig(t)
	family := filepath.Join(session.Dir(), c.Session.OutputID())
	if err := os.MkdirAll(family, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(family, "subtasks"), nil, 0600); err != nil {
		t.Fatal(err)
	}
	_, bodies, err := runVerification(t, c, verificationTool(tools.DelegateTool, map[string]string{"task": "inspect", "context": ""}))
	if err == nil || !strings.Contains(err.Error(), "create subtask transcript") || c.LastTerminalReason != TerminalError || len(bodies) != 1 {
		t.Fatalf("transcript failure: reason=%s requests=%d err=%v", c.LastTerminalReason, len(bodies), err)
	}
}

func TestSubtaskIsolatesPromptCacheAndPreservesParentTrace(t *testing.T) {
	c := subtaskConfig(t)
	c.TraceRequests = true
	if err := os.WriteFile(filepath.Join(c.Exec.Root, "target.txt"), []byte("subtask-data\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	var bodies []string
	var calls int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		bodies = append(bodies, string(b))
		w.Header().Set("Content-Type", "text/event-stream")
		calls++
		switch calls {
		case 1:
			fmt.Fprint(w, verificationTool(tools.DelegateTool, map[string]string{"task": "read target.txt", "context": ""}))
		case 2:
			fmt.Fprint(w, verificationTool("read", map[string]string{"path": "target.txt"}))
		case 3:
			fmt.Fprint(w, textSSE("child read subtask-data"))
		default:
			fmt.Fprint(w, textSSE("parent complete"))
		}
	}))
	defer srv.Close()

	c.Client = &llm.Client{
		BaseURL:              srv.URL,
		APIKey:               "fake",
		Model:                "mock",
		API:                  "chat",
		PromptCacheKey:       "sess-parent",
		PromptCacheRetention: "24h",
	}
	var parentTraces []llm.RequestTrace
	var childTraces []llm.RequestTrace
	c.OnEvent = func(e Event) {
		if e.Kind != EventLLMRequest || e.Request == nil {
			return
		}
		if e.SubtaskID != "" {
			childTraces = append(childTraces, *e.Request)
		} else {
			parentTraces = append(parentTraces, *e.Request)
		}
	}

	text, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "delegate reading target.txt"}})
	if err != nil || text != "parent complete" || len(bodies) != 4 {
		t.Fatalf("Run = (%q, bodies=%d, err=%v)", text, len(bodies), err)
	}

	decodeCacheFields := func(raw string) (key, retention string) {
		var req struct {
			PromptCacheKey       string `json:"prompt_cache_key"`
			PromptCacheRetention string `json:"prompt_cache_retention"`
		}
		if err := json.Unmarshal([]byte(raw), &req); err != nil {
			t.Fatal(err)
		}
		return req.PromptCacheKey, req.PromptCacheRetention
	}

	parentKey1, parentRet1 := decodeCacheFields(bodies[0])
	childKey1, childRet1 := decodeCacheFields(bodies[1])
	childKey2, childRet2 := decodeCacheFields(bodies[2])
	parentKey2, parentRet2 := decodeCacheFields(bodies[3])

	if parentKey1 != "sess-parent" || parentKey2 != "sess-parent" || parentRet1 != "24h" || parentRet2 != "24h" {
		t.Fatalf("parent cache fields unexpected: (%q,%q) (%q,%q)", parentKey1, parentRet1, parentKey2, parentRet2)
	}
	if !strings.HasPrefix(childKey1, "sess-parent:subtask-") || childKey1 == parentKey1 || childKey2 != childKey1 {
		t.Fatalf("child cache keys not isolated or not stable across child steps: step1=%q step2=%q parent=%q", childKey1, childKey2, parentKey1)
	}
	if childRet1 != "24h" || childRet2 != "24h" {
		t.Fatalf("child did not preserve PromptCacheRetention=24h: step1=%q step2=%q", childRet1, childRet2)
	}
	if len(childTraces) != 2 || childTraces[0].Relation != "baseline" || childTraces[1].Relation != "append" || childTraces[1].SharedMessages != len(childTraces[0].MessageHashes) {
		t.Fatalf("child traces did not append cleanly: %+v", childTraces)
	}
	if len(parentTraces) != 2 || parentTraces[1].Relation != "append" || parentTraces[1].SharedMessages != len(parentTraces[0].MessageHashes) {
		t.Fatalf("subtask clobbered parent previousTrace: %+v", parentTraces)
	}
}

func TestDelegateViaToolCallProxyUnwrapsArgsAndPreservesWireFormat(t *testing.T) {
	c := subtaskConfig(t)
	c.Tools, c.DeferredTools = PartitionDeferredTools(ToolDefs(), nil)
	const wantTask = "find sky blue references"
	const wantContext = "check theme palette"
	proxyArgs, err := json.Marshal(map[string]any{
		"name": tools.DelegateTool,
		"arguments": map[string]any{
			"task":    wantTask,
			"context": wantContext,
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	var calls int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		calls++
		switch calls {
		case 1:
			// delegate is deferred under the default partition, so load it
			// via tool_search before invoking it through tool_call.
			fmt.Fprint(w, toolCallSSE("search-del", tools.ToolSearchTool, `{"query":"delegate"}`))
		case 2:
			fmt.Fprint(w, toolCallSSE("proxy-del", tools.ToolCallTool, string(proxyArgs)))
		case 3:
			fmt.Fprint(w, textSSE("found sky blue"))
		default:
			fmt.Fprint(w, textSSE("parent done"))
		}
	}))
	defer srv.Close()
	c.Client = &llm.Client{BaseURL: srv.URL, APIKey: "fake", Model: "mock", API: "chat"}

	var transcriptPath string
	c.OnEvent = func(e Event) {
		if e.Kind == EventSubtaskStarted {
			transcriptPath = e.ToolOutputFile
		}
	}

	text, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "investigate sky blue"}})
	if err != nil || text != "parent done" {
		t.Fatalf("Run = (%q, err=%v)", text, err)
	}
	if transcriptPath == "" {
		t.Fatal("expected subtask transcript path from EventSubtaskStarted")
	}

	// Verify the subtask transcript received the unwrapped task and context.
	data, err := os.ReadFile(transcriptPath)
	if err != nil {
		t.Fatalf("ReadFile(%q): %v", transcriptPath, err)
	}
	var gotTask, gotContext string
	for _, line := range strings.Split(strings.TrimSpace(string(data)), "\n") {
		var m llm.Message
		if err := json.Unmarshal([]byte(line), &m); err != nil {
			continue
		}
		switch m.Kind {
		case "task":
			gotTask = m.Content
		case "subtask_context":
			gotContext = m.Content
		}
	}
	if gotTask != wantTask || gotContext != wantContext {
		t.Fatalf("subtask input = (task=%q, context=%q), want (%q, %q)", gotTask, gotContext, wantTask, wantContext)
	}

	// Verify the parent session preserved the tool_call proxy wire format.
	parentMsgs, err := c.Session.Load()
	if err != nil {
		t.Fatal(err)
	}
	foundProxy := false
	for _, m := range parentMsgs {
		for _, tc := range m.ToolCalls {
			if tc.ID == "proxy-del" {
				foundProxy = true
				if tc.Function.Name != tools.ToolCallTool || tc.Function.Arguments != string(proxyArgs) {
					t.Fatalf("parent wire call mutated: name=%q args=%s", tc.Function.Name, tc.Function.Arguments)
				}
			}
		}
	}
	if !foundProxy {
		t.Fatal("parent proxy tool call not found in session")
	}
}

func TestDelegateRejectsEmptyTask(t *testing.T) {
	c := subtaskConfig(t)
	_, _, _, _, err := c.delegate(context.Background(), llm.ToolInvocation{
		ID:        "inv-empty-task",
		ToolName:  tools.DelegateTool,
		Arguments: `{"task":"   ","context":""}`,
	}, `{"task":"   ","context":""}`, approvalIntent{}, &llm.Usage{})
	if err == nil || !strings.Contains(err.Error(), "non-empty task") {
		t.Fatalf("expected non-empty task error, got: %v", err)
	}
}
