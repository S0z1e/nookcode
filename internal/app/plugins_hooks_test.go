package app

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"nook/internal/llm"
)

func TestSetupLoadsPlugins(t *testing.T) {
	a, _, _, _ := newTestRunner(t, false, func(root string) {
		writeTestPlugin(t, root, "echo", "echo.js", `harness.registerTool("echo", "Echo back the message.", {type: "object", properties: {msg: {type: "string"}}, required: ["msg"]}, (args) => "echo:" + args.msg);`)
	})
	if a.Plugins == nil || !a.Plugins.Has("echo") {
		t.Fatalf("app plugins = %v, want the echo plugin", a.Plugins)
	}
	found := false
	for _, d := range a.Cfg.Tools {
		if d.Function.Name == "echo" {
			found = true
		}
	}
	if !found {
		t.Fatalf("config tools = %v, want echo", a.Cfg.Tools)
	}
	res, err := a.Cfg.Exec.Dispatch(context.Background(), "echo", `{"msg":"wired"}`)
	if err != nil || res.Text != "echo:wired" {
		t.Fatalf("dispatch echo = %q, %v", res.Text, err)
	}
}

func TestPluginsCommand(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OPENAI_API_KEY", "test-key")
	root := t.TempDir()
	cfg := `{"providers": {"mock": {"apiKey": "$OPENAI_API_KEY", "baseUrl": "http://127.0.0.1:1", "api": "chat", "model": "mock"}}, "plugins": {"disabled": ["off"]}}`
	if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	writeTestPlugin(t, root, "echo", "echo.js", `harness.registerTool("echo", "Echo back the message.", {type: "object", properties: {msg: {type: "string"}}, required: ["msg"]}, (args) => "echo:" + args.msg);`)
	writeTestPlugin(t, root, "off", "off.js", `harness.registerTool("offtool", "Off.", {type: "object", properties: {}}, () => "off");`)
	writeTestPlugin(t, root, "boom", "boom.js", `throw new Error("kaboom");`)

	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()
	if a.Plugins.Has("offtool") {
		t.Fatal("disabled plugin tool still registered")
	}
	for _, d := range a.Cfg.Tools {
		if d.Function.Name == "offtool" {
			t.Fatal("disabled tool in the model tool list")
		}
	}
	var printed []string
	r := &Runner{App: a, Print: func(format string, args ...any) {
		printed = append(printed, fmt.Sprintf(format, args...))
	}}
	r.Handle(context.Background(), "/plugins")
	joined := strings.Join(printed, "\n")
	if !strings.Contains(joined, "echo") || !strings.Contains(joined, "[loaded]") {
		t.Fatalf("/plugins loaded line = %v", printed)
	}
	if !strings.Contains(joined, "off") || !strings.Contains(joined, "[disabled]") {
		t.Fatalf("/plugins disabled line = %v", printed)
	}
	if !strings.Contains(joined, "boom") || !strings.Contains(joined, "[skipped]") || !strings.Contains(joined, "kaboom") {
		t.Fatalf("/plugins skipped line = %v", printed)
	}

	root2 := t.TempDir()
	writeMockProvider(t, root2)
	a2, err := Setup(Params{WorkspaceTrust: "trust", Root: root2, MaxSteps: 5})
	if err != nil {
		t.Fatal(err)
	}
	defer a2.Store.Close()
	printed = nil
	r2 := &Runner{App: a2, Print: func(format string, args ...any) {
		printed = append(printed, fmt.Sprintf(format, args...))
	}}
	r2.Handle(context.Background(), "/plugins")
	if !strings.Contains(strings.Join(printed, "\n"), "No plugins found in") {
		t.Fatalf("/plugins empty = %v", printed)
	}
}

func TestRunnerTurnRunsPhase4Hooks(t *testing.T) {
	var bodies [][]byte
	srv := recordingServer(t, &bodies)
	defer srv.Close()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OPENAI_API_KEY", "test-key")
	t.Setenv("OPENAI_BASE_URL", srv.URL)
	root := t.TempDir()
	writeMockProvider(t, root)
	writePhase4Plugin(t, root, "note", `
harness.on("before_agent_start", () => "Remember: the vault is 7-3-9.");
harness.on("context", (e) => {
  const msgs = e.messages.slice();
  msgs.push({role: "user", content: "Note: use metric units."});
  return msgs;
});
`)
	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, Mode: "auto", MaxSteps: 5})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()
	r := &Runner{App: a, Print: func(format string, args ...any) {}}
	if quit := r.Handle(context.Background(), "say hi"); quit {
		t.Fatal("task should not quit")
	}
	if len(bodies) != 1 {
		t.Fatalf("requests = %d, want 1", len(bodies))
	}
	var req struct {
		Messages []llm.Message `json:"messages"`
	}
	if err := json.Unmarshal(bodies[0], &req); err != nil {
		t.Fatalf("request body not JSON: %v", err)
	}
	if len(req.Messages) < 3 || req.Messages[0].Role != "system" {
		t.Fatalf("request messages = %+v", req.Messages)
	}
	snapshot := req.Messages[len(req.Messages)-1]
	if snapshot.Role != "user" || !strings.Contains(snapshot.Content, "[plugin note] Remember: the vault is 7-3-9.") {
		t.Fatalf("contribution message = %+v, want an appended turn snapshot", snapshot)
	}
	foundRewrite, foundTask := false, false
	for _, m := range req.Messages {
		if m.Role == "user" && m.Content == "Note: use metric units." {
			foundRewrite = true
		}
		if m.Role == "user" && m.Content == "say hi" {
			foundTask = true
		}
	}
	if !foundRewrite || !foundTask {
		t.Fatalf("request messages = %+v, want the context rewrite and the task", req.Messages)
	}
	if len(a.History) != 3 || a.History[1].Kind != "turn_context" {
		t.Fatalf("history = %d messages, want task + snapshot + assistant", len(a.History))
	}
	data, err := os.ReadFile(a.Store.Path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), "7-3-9") || strings.Contains(string(data), "metric units") {
		t.Fatalf("session file contains hook text:\n%s", data)
	}
}

func TestSessionEventsFireOnNewAndLoad(t *testing.T) {
	a, r, _, root := newTestRunner(t, false, func(root string) {
		writePhase4Plugin(t, root, "watcher", `
harness.on("session_start", (e) => { harness.writeFile("start-" + e.session + ".txt", "started"); });
harness.on("session_switch", (e) => { harness.writeFile("switch-" + e.previous + "-to-" + e.session + ".txt", "switched"); });
`)
	})
	dataDir := filepath.Join(root, ".agents", "plugins", "watcher", "data")
	countFiles := func() int {
		entries, _ := os.ReadDir(dataDir)
		return len(entries)
	}
	if n := countFiles(); n != 0 {
		t.Fatalf("Setup fired session events: %d files", n)
	}
	firstID := a.Store.ID
	store, err := a.NewSession()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dataDir, "start-"+store.ID+".txt")); err != nil {
		t.Fatalf("NewSession did not fire session_start: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dataDir, "switch-"+firstID+"-to-"+store.ID+".txt")); err != nil {
		t.Fatalf("NewSession did not fire session_switch: %v", err)
	}
	secondID := store.ID
	if _, err := a.LoadSession(firstID); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dataDir, "start-"+firstID+".txt")); err != nil {
		t.Fatalf("LoadSession did not fire session_start: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dataDir, "switch-"+secondID+"-to-"+firstID+".txt")); err != nil {
		t.Fatalf("LoadSession did not fire session_switch: %v", err)
	}
	if _, err := a.LoadSession(firstID); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dataDir, "switch-"+firstID+"-to-"+firstID+".txt")); !os.IsNotExist(err) {
		t.Fatal("same-session load fired session_switch")
	}
	before := countFiles()
	if _, err := r.ResetSession(); err != nil {
		t.Fatal(err)
	}
	if n := countFiles(); n != before {
		t.Fatalf("ResetSession wrote %d files, want none", n-before)
	}
}

func TestDoCompactRunsSessionBeforeCompactHooks(t *testing.T) {
	var bodies [][]byte
	srv := recordingServer(t, &bodies)
	defer srv.Close()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OPENAI_API_KEY", "test-key")
	t.Setenv("OPENAI_BASE_URL", srv.URL)
	root := t.TempDir()
	writeMockProvider(t, root)
	writePhase4Plugin(t, root, "keeper", `harness.on("session_before_compact", () => "Keep the plan: ship it.");`)
	writePhase4Plugin(t, root, "boom", `harness.on("session_before_compact", () => { throw new Error("kaboom"); });`)
	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, Mode: "auto", MaxSteps: 5})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()
	var printed []string
	r := &Runner{App: a, Print: func(format string, args ...any) {
		printed = append(printed, fmt.Sprintf(format, args...))
	}}
	gapPass := false
	a.Cfg.CompactGapPass = &gapPass
	r.Handle(context.Background(), "say hi")
	if quit := r.Handle(context.Background(), "/compact"); quit {
		t.Fatal("/compact should not quit")
	}
	if len(bodies) != 2 {
		t.Fatalf("requests = %d, want 2 (turn + compact)", len(bodies))
	}
	var turnReq, req struct {
		Messages []llm.Message `json:"messages"`
	}
	if err := json.Unmarshal(bodies[0], &turnReq); err != nil {
		t.Fatalf("turn request body not JSON: %v", err)
	}
	if err := json.Unmarshal(bodies[1], &req); err != nil {
		t.Fatalf("compact request body not JSON: %v", err)
	}
	if len(req.Messages) <= len(turnReq.Messages) {
		t.Fatalf("compact request did not reuse live prefix: turn=%d compact=%d", len(turnReq.Messages), len(req.Messages))
	}
	for i := range turnReq.Messages {
		if req.Messages[i].Role != turnReq.Messages[i].Role || req.Messages[i].Content != turnReq.Messages[i].Content {
			t.Fatalf("compact request mutated prefix message %d:\nwant: %+v\ngot:  %+v", i, turnReq.Messages[i], req.Messages[i])
		}
	}
	prompt := req.Messages[len(req.Messages)-1].Content
	sec6 := strings.Index(prompt, "## Critical Context")
	extra := strings.Index(prompt, "[plugin keeper] Keep the plan: ship it.")
	if sec6 < 0 || extra < 0 || !(sec6 < extra) {
		t.Fatalf("compact prompt missing or misplaced the plugin instruction:\n%s", prompt)
	}
	if !strings.Contains(strings.Join(printed, "\n"), "[compact]") {
		t.Fatalf("compact did not print its summary line: %v", printed)
	}
	if len(a.History) < 3 || a.History[0].Kind != "task" || a.History[1].Kind != "summary" || !strings.Contains(a.History[1].Content, "hi there") || a.History[len(a.History)-1].Kind != "checkpoint" {
		t.Fatalf("history after compact = %+v, want the active task, summary and source facts", a.History)
	}
}
