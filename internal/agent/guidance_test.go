package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"nook/internal/guidance"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
	"nook/internal/verification"
	"nook/internal/workspace"
)

func guidanceFixture(t *testing.T) *Config {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USERPROFILE", t.TempDir())
	i, err := workspace.Identify(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	return &Config{Exec: &tools.Executor{Root: i.Path, Guidance: guidance.ForWorkspace(i)}, Tools: ToolDefs(), Mode: "auto", MaxSteps: 10, CompactGapPass: newBool(false)}
}

func putGuidanceFixture(t *testing.T, root, path, text string) string {
	t.Helper()
	p := filepath.Join(root, path)
	if err := os.MkdirAll(filepath.Dir(p), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(text), 0600); err != nil {
		t.Fatal(err)
	}
	return p
}

func guidanceWriteSSE(id, path, content string) string {
	args, _ := json.Marshal(map[string]string{"path": path, "content": content})
	return toolCallSSE(id, "write", string(args))
}

func openGuidanceSession(t *testing.T, name, root string) *session.Store {
	t.Helper()
	store, err := session.Open(name, session.OpenOptions{Workspace: root})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	return store
}

func guidanceCursorFixture(t *testing.T, cfg *Config) llm.GuidanceCursor {
	t.Helper()
	snapshot, err := cfg.Exec.Guidance.Resolve(context.Background(), "")
	if err != nil || len(snapshot.Files) != 1 || !snapshot.Files[0].More {
		t.Fatalf("fixture does not advertise a continuation: %+v, %v", snapshot.Files, err)
	}
	f := snapshot.Files[0]
	return llm.GuidanceCursor{Target: snapshot.Target, Path: f.Path, SHA256: f.SHA256, Offset: len(f.Prefix)}
}

func guidanceReadCall(t *testing.T, id string, cursor llm.GuidanceCursor, limit int) llm.ToolCall {
	t.Helper()
	args, err := json.Marshal(struct {
		llm.GuidanceCursor
		Limit int `json:"limit"`
	}{cursor, limit})
	if err != nil {
		t.Fatal(err)
	}
	return budgetCall(id, tools.GuidanceTool, string(args))
}

func newMultiTurnGuidanceServer(t *testing.T, cfg *Config, store *session.Store, responses []string) (func(string) []llm.Message, *[]string, *[]llm.RequestTrace) {
	t.Helper()
	var bodies []string
	var traces []llm.RequestTrace
	cfg.OnEvent = func(e Event) {
		if e.Request != nil {
			traces = append(traces, *e.Request)
		}
	}
	callIdx := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		bodies = append(bodies, string(b))
		w.Header().Set("Content-Type", "text/event-stream")
		if callIdx < len(responses) {
			fmt.Fprint(w, responses[callIdx])
		} else {
			fmt.Fprint(w, textSSE("extra"))
		}
		callIdx++
	}))
	t.Cleanup(srv.Close)
	cfg.Client = &llm.Client{BaseURL: srv.URL, APIKey: "fake", Model: "mock", PromptCacheKey: store.ID}
	runTurn := func(prompt string) []llm.Message {
		t.Helper()
		task := llm.Message{Role: "user", Kind: "task", Content: prompt}
		if err := store.Append(task); err != nil {
			t.Fatal(err)
		}
		loaded, err := session.Load(store.ID)
		if err != nil {
			t.Fatal(err)
		}
		if _, _, err := cfg.RunTask(context.Background(), loaded, prompt); err != nil {
			t.Fatalf("turn %q failed: %v", prompt, err)
		}
		after, err := session.Load(store.ID)
		if err != nil {
			t.Fatal(err)
		}
		return after
	}
	return runTurn, &bodies, &traces
}

func TestGuidanceFollowsEffectiveTargetAndDefersBatch(t *testing.T) {
	cfg := guidanceFixture(t)
	root := cfg.Exec.Root
	putGuidanceFixture(t, root, "AGENTS.md", "root-guide-marker")
	putGuidanceFixture(t, root, "pkg/AGENTS.md", "package-guide-marker")
	putGuidanceFixture(t, root, "sibling/AGENTS.md", "sibling-guide-marker")
	cfg.Exec.Plugins = &fakePluginRunner{rewrite: map[string]string{"write": `{"path":"pkg/new.go","content":"made"}`}}
	deferred := 0
	cfg.OnEvent = func(e Event) {
		if e.Kind == EventToolEnd && strings.HasPrefix(e.ToolOutput, "Not executed:") {
			deferred++
			if e.ToolStatus != tools.ResultDeferred || e.ToolErr != nil {
				t.Errorf("skipped call %q reported status %q with error %v", e.ToolCallID, e.ToolStatus, e.ToolErr)
			}
			if _, err := os.Stat(filepath.Join(root, "pkg/new.go")); !os.IsNotExist(err) {
				t.Errorf("target existed during deferral: %v", err)
			}
		}
	}
	first := budgetCall("first", "write", `{"path":"sibling/new.go","content":"wrong"}`)
	suffix := budgetCall("suffix", "read", `{"path":"sibling/AGENTS.md"}`)
	retry := budgetCall("retry", "write", first.Function.Arguments)
	_, requests, err := runVerification(t, cfg, budgetSSE("", []llm.ToolCall{first, suffix}, nil, true), budgetSSE("", []llm.ToolCall{retry}, nil, true))
	if err != nil || deferred != 2 || len(requests) != 3 {
		t.Fatalf("requests=%d deferred=%d err=%v", len(requests), deferred, err)
	}
	if strings.Contains(requests[0], "package-guide-marker") || !strings.Contains(requests[1], "package-guide-marker") || strings.Contains(requests[1], "sibling-guide-marker") || strings.Contains(requests[1], "outcome is unknown") {
		t.Fatalf("incorrect effective guidance after deferral: %s", requests[1])
	}
	got, err := os.ReadFile(filepath.Join(root, "pkg/new.go"))
	if err != nil || string(got) != "made" {
		t.Fatalf("written bytes = %q, err = %v", got, err)
	}
}

func TestGuidanceRefreshesAfterApproval(t *testing.T) {
	cfg := guidanceFixture(t)
	root := cfg.Exec.Root
	putGuidanceFixture(t, root, "AGENTS.md", "approved-against-old-guide")
	cfg.Mode = "suggest"
	approved := 0
	cfg.Ask = func(ApprovalRequest) (bool, error) {
		approved++
		if _, err := os.Stat(filepath.Join(root, "new.go")); !os.IsNotExist(err) {
			t.Errorf("target was written before its current guidance was approved: %v", err)
		}
		if approved == 1 {
			putGuidanceFixture(t, root, "AGENTS.md", "approval-wait-updated-guide")
		}
		return true, nil
	}
	_, requests, err := runVerification(t, cfg, verificationWrite("new.go", "old proposal"), verificationWrite("new.go", "updated proposal"))
	if err != nil || approved != 2 || len(requests) != 3 {
		t.Fatalf("requests=%d approvals=%d err=%v", len(requests), approved, err)
	}
	if !strings.Contains(requests[1], "approval-wait-updated-guide") || !strings.Contains(requests[1], "Not executed:") {
		t.Fatalf("provider did not see revised guidance and deferral: %s", requests[1])
	}
	if got, err := os.ReadFile(filepath.Join(root, "new.go")); err != nil || string(got) != "updated proposal" {
		t.Fatalf("written bytes = %q, err = %v", got, err)
	}
}

func TestGuidanceContinuationDoesNotLoadUntrustedSources(t *testing.T) {
	cfg := guidanceFixture(t)
	full := strings.Repeat("é", 4500) + "tail-guide-marker"
	putGuidanceFixture(t, cfg.Exec.Root, "AGENTS.md", full)
	s, err := cfg.Exec.Guidance.Resolve(context.Background(), "")
	if err != nil || len(s.Files) != 1 || !s.Files[0].More {
		t.Fatalf("snapshot files=%d err=%v", len(s.Files), err)
	}
	f := s.Files[0]
	args, err := json.Marshal(map[string]any{"target": s.Target, "path": f.Path, "sha256": f.SHA256, "offset": len(f.Prefix)})
	if err != nil {
		t.Fatal(err)
	}
	_, requests, err := runVerification(t, cfg, toolCallSSE("next", tools.GuidanceTool, string(args)))
	if err != nil || len(requests) != 2 || strings.Contains(requests[0], "tail-guide-marker") || !strings.Contains(requests[1], "tail-guide-marker") {
		t.Fatalf("trusted continuation: requests=%d err=%v", len(requests), err)
	}
	cfg.Exec.UntrustedWorkspace = true
	_, requests, err = runVerification(t, cfg, toolCallSSE("next", tools.GuidanceTool, string(args)))
	if err != nil || len(requests) != 2 || strings.Contains(requests[1], "tail-guide-marker") || !strings.Contains(requests[1], "unavailable without a trusted workspace") {
		t.Fatalf("untrusted continuation: requests=%d err=%v", len(requests), err)
	}
}

func TestGuidanceSwitchesTargetsAndDetectsRemovedScope(t *testing.T) {
	cfg := guidanceFixture(t)
	root := cfg.Exec.Root
	putGuidanceFixture(t, root, "AGENTS.md", "workspace-guidance")
	pathA := putGuidanceFixture(t, root, "a/AGENTS.md", "package-a-guidance")
	putGuidanceFixture(t, root, "b/AGENTS.md", "package-b-guidance")
	deferred := 0
	cfg.OnEvent = func(e Event) {
		if e.Kind != EventToolEnd || e.ToolName != "write" {
			return
		}
		if strings.HasPrefix(e.ToolOutput, "Not executed:") {
			deferred++
		}
		if e.ToolCallID == "run-b" {
			if err := os.Remove(pathA); err != nil {
				t.Error(err)
			}
		}
	}
	_, requests, err := runVerification(t, cfg,
		guidanceWriteSSE("learn-a", "a/a.go", "learn-a"),
		guidanceWriteSSE("run-a", "a/a.go", "run-a"),
		guidanceWriteSSE("learn-b", "b/b.go", "learn-b"),
		guidanceWriteSSE("run-b", "b/b.go", "run-b"),
		guidanceWriteSSE("removed-a", "a/c.go", "removed-a"),
		guidanceWriteSSE("retry-a", "a/c.go", "retry-a"),
	)
	if err != nil || deferred != 3 || len(requests) != 7 {
		t.Fatalf("requests=%d deferred=%d err=%v", len(requests), deferred, err)
	}
	for _, want := range []struct {
		request int
		marker  string
	}{{1, "package-a-guidance"}, {3, "package-b-guidance"}, {5, "workspace-guidance"}} {
		index := strings.LastIndex(requests[want.request], "[harness project guidance")
		if index < 0 {
			t.Fatalf("request %d did not contain live guidance", want.request)
		}
		guide := requests[want.request][index:]
		if !strings.Contains(guide, want.marker) || want.request == 5 && strings.Contains(guide, "package-a-guidance") {
			t.Fatalf("request %d had incorrect live guidance: %s", want.request, guide)
		}
	}
	for name, want := range map[string]string{"a/a.go": "run-a", "b/b.go": "run-b", "a/c.go": "retry-a"} {
		got, err := os.ReadFile(filepath.Join(root, name))
		if err != nil || string(got) != want {
			t.Errorf("%s = %q, err = %v; want %q", name, got, err, want)
		}
	}
}

func TestGuidanceRejectsReplacementWorkspace(t *testing.T) {
	cfg := guidanceFixture(t)
	original := cfg.Exec.Root
	putGuidanceFixture(t, original, "AGENTS.md", "original-guide")
	snapshot, err := cfg.Exec.Guidance.Resolve(context.Background(), "")
	if err != nil || len(snapshot.Files) != 1 {
		t.Fatalf("snapshot files=%d err=%v", len(snapshot.Files), err)
	}
	if err := os.Rename(original, filepath.Join(filepath.Dir(original), "moved")); err != nil {
		t.Fatal(err)
	}
	putGuidanceFixture(t, original, "AGENTS.md", "replacement-guide")
	f := snapshot.Files[0]
	read := verificationTool(tools.GuidanceTool, map[string]any{"target": snapshot.Target, "path": f.Path, "sha256": f.SHA256, "offset": 0})
	_, requests, err := runVerification(t, cfg, read, verificationWrite("new.go", "should not write"))
	if err != nil || len(requests) != 3 {
		t.Fatalf("requests=%d err=%v", len(requests), err)
	}
	for _, request := range requests {
		if strings.Contains(request, "original-guide") || strings.Contains(request, "replacement-guide") {
			t.Fatalf("unauthorized guidance reached the model: %s", request)
		}
	}
	if !strings.Contains(requests[2], "workspace directory identity changed") || !strings.Contains(requests[2], "Not executed:") {
		t.Fatalf("reason for refusing guidance and write missing: %s", requests[2])
	}
	if _, err := os.Stat(filepath.Join(original, "new.go")); !os.IsNotExist(err) {
		t.Fatalf("replacement workspace was written: %v", err)
	}
}

func TestGuidanceContinuationIsReadOnlyForVerification(t *testing.T) {
	cfg := guidanceFixture(t)
	cfg.Verification = &verification.Policy{Required: []verification.Check{{Name: "test", Command: "true"}}}
	putGuidanceFixture(t, cfg.Exec.Root, "AGENTS.md", strings.Repeat("instruction ", 800))
	if err := os.Symlink("AGENTS.md", filepath.Join(cfg.Exec.Root, "snapshot-unsupported")); err != nil {
		t.Skipf("cannot create fixture symlink: %v", err)
	}
	s, err := cfg.Exec.Guidance.Resolve(context.Background(), "")
	if err != nil || len(s.Files) != 1 {
		t.Fatalf("snapshot files=%d err=%v", len(s.Files), err)
	}
	f := s.Files[0]
	read := verificationTool(tools.GuidanceTool, llm.GuidanceCursor{Target: s.Target, Path: f.Path, SHA256: f.SHA256, Offset: len(f.Prefix)})
	_, requests, err := runVerification(t, cfg, read)
	if err != nil || len(requests) != 2 || !strings.Contains(requests[1], "[project guidance") {
		t.Fatalf("a read-only continuation activated completion verification: requests=%d err=%v", len(requests), err)
	}
}

func TestGuidanceDoesNotReuseNestedVersionAcrossRootRefresh(t *testing.T) {
	cfg := guidanceFixture(t)
	root := cfg.Exec.Root
	putGuidanceFixture(t, root, "AGENTS.md", "original-root-rule")
	putGuidanceFixture(t, root, "pkg/AGENTS.md", "nested-rule")
	requestsDone := 0
	cfg.OnEvent = func(e Event) {
		if e.Kind == EventStepUsage {
			requestsDone++
			if requestsDone == 2 {
				putGuidanceFixture(t, root, "AGENTS.md", "original-root-rule")
			}
		}
		if e.Kind == EventToolEnd && e.ToolCallID == "first" {
			putGuidanceFixture(t, root, "AGENTS.md", "changed-root-rule-must-invalidate-nested")
		}
	}
	_, requests, err := runVerification(t, cfg,
		guidanceWriteSSE("first", "pkg/new.go", "first"),
		guidanceWriteSSE("stale", "pkg/new.go", "stale"),
		guidanceWriteSSE("new", "pkg/new.go", "new"),
	)
	if err != nil || len(requests) != 4 || !strings.Contains(requests[1], "changed-root-rule-must-invalidate-nested") {
		t.Fatalf("root refresh fixture unsound: requests=%d err=%v", len(requests), err)
	}
	if got, err := os.ReadFile(filepath.Join(root, "pkg/new.go")); err != nil || string(got) != "new" {
		t.Fatalf("write reused a superseded nested snapshot: got %q, err %v", got, err)
	}
}

func TestGuidanceContinuationRequiresOffsetFromTheModelRequest(t *testing.T) {
	cfg := guidanceFixture(t)
	putGuidanceFixture(t, cfg.Exec.Root, "AGENTS.md", strings.Repeat("p", guidance.PrefixBytes)+"more"+"last")
	first := guidanceCursorFixture(t, cfg)
	next := first
	next.Offset += 4
	guess := next
	guess.Offset++
	step := func(calls ...llm.ToolCall) string { return budgetSSE("", calls, nil, true) }
	events, _, err := runVerification(t, cfg,
		step(guidanceReadCall(t, "guess", guess, 4), guidanceReadCall(t, "first", first, 4), guidanceReadCall(t, "early-next", next, 4)),
		step(guidanceReadCall(t, "valid-next", next, 4)))
	if err != nil {
		t.Fatal(err)
	}
	results := make(map[string]Event)
	for _, e := range events {
		if e.Kind == EventToolEnd {
			results[e.ToolCallID] = e
		}
	}
	for _, id := range []string{"guess", "early-next"} {
		if e := results[id]; e.ToolErr == nil || !strings.Contains(e.ToolErr.Error(), "advertised") {
			t.Errorf("unpublished offset %s accepted: %+v", id, e)
		}
	}
	for id, suffix := range map[string]string{"first": "more", "valid-next": "last"} {
		if e := results[id]; e.ToolErr != nil || !strings.HasSuffix(e.ToolOutput, "\n"+suffix) {
			t.Errorf("published offset %s returned %+v, want %q", id, e, suffix)
		}
	}
}

func TestGuidanceAnnouncesNestedRemovalAfterRootRefresh(t *testing.T) {
	cfg := guidanceFixture(t)
	root := cfg.Exec.Root
	putGuidanceFixture(t, root, "AGENTS.md", "old-root-rule")
	nested := putGuidanceFixture(t, root, "pkg/AGENTS.md", "nested-rule-that-must-be-cleared")
	cfg.OnEvent = func(e Event) {
		if e.Kind == EventToolEnd && e.ToolCallID == "first" {
			putGuidanceFixture(t, root, "AGENTS.md", "new-root-rule")
			if err := os.Remove(nested); err != nil {
				t.Fatal(err)
			}
		}
	}
	_, requests, err := runVerification(t, cfg,
		guidanceWriteSSE("first", "pkg/new.go", "first"),
		guidanceWriteSSE("stale", "pkg/new.go", "stale"),
		guidanceWriteSSE("updated", "pkg/new.go", "updated"),
	)
	if err != nil || len(requests) != 4 {
		t.Fatalf("requests=%d err=%v", len(requests), err)
	}
	index := strings.LastIndex(requests[2], "[harness project guidance")
	if index < 0 || !strings.Contains(requests[2][index:], "new-root-rule") || strings.Contains(requests[2][index:], "nested-rule-that-must-be-cleared") {
		t.Fatal("previous nested guidance was not superseded for the mutation directory")
	}
	if got, err := os.ReadFile(filepath.Join(root, "pkg/new.go")); err != nil || string(got) != "updated" {
		t.Fatalf("write reused withdrawn nested instructions: got %q, err %v", got, err)
	}
}
