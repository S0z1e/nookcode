package rpc

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"nook/internal/app"
	"nook/internal/config"
	"nook/internal/llm"
	"nook/internal/session"
)

func TestNewSessionMalformedAndUnknown(t *testing.T) {
	d, _, _, ready := startTestDriver(t, "auto", []fakeStep{{kind: "text", text: "hi"}})
	firstSession, _ := ready["session"].(string)
	if firstSession == "" {
		t.Fatal("ready has no session")
	}
	d.sendRaw("not json")
	ev := d.waitFor("error", 5*time.Second)
	if ev["error"] == nil {
		t.Fatalf("malformed line should produce an error event: %v", ev)
	}
	d.send(map[string]any{"id": "b1", "type": "bogus"})
	resp := d.waitFor("error", 5*time.Second)
	if resp["id"] != "b1" {
		t.Fatalf("unknown type response = %v", resp)
	}
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "Say hi"})
	d.waitFor("response", 5*time.Second)
	settled := d.waitFor("agent_settled", 10*time.Second)
	usage, _ := settled["usage"].(map[string]any)
	if usage["total"] != float64(15) {
		t.Fatalf("first session turn usage = %v, want 15 tokens", usage)
	}
	d.send(map[string]any{"id": "n1", "type": "new_session"})
	resp = d.waitFor("response", 5*time.Second)
	data, _ := resp["data"].(map[string]any)
	newSession, _ := data["session"].(string)
	if newSession == "" || newSession == firstSession {
		t.Fatalf("new_session = %v, want a fresh id", data)
	}
	d.send(map[string]any{"id": "s1", "type": "get_state"})
	resp = d.waitFor("response", 5*time.Second)
	data, _ = resp["data"].(map[string]any)
	if data["turns"] != float64(0) || data["messages"] != float64(0) || data["total_tokens"] != float64(0) {
		t.Fatalf("after new_session, get_state = %v, want zero turns, messages and tokens", data)
	}
	runUsage, _ := d.query(t, "u1", "usage", nil)["current_run"].(map[string]any)
	if runUsage["total"] != float64(0) {
		t.Fatalf("after new_session, current_run = %v, want zero tokens", runUsage)
	}
	d.quit(t)
}

func TestNewSessionLifecycleHooks(t *testing.T) {
	d, _, _, ready := startTestDriver(t, "auto", nil, func(root string) {
		writeTestPlugin(t, root, "watcher", `
const events = [];
harness.on("session_start", e => events.push("start " + e.session));
harness.on("session_switch", e => events.push("switch " + e.previous + " to " + e.session));
harness.registerCommand("events", "List session events.", () => events.join("\n"));
`)
	})
	defer d.quit(t)
	first, _ := ready["session"].(string)
	if first == "" {
		t.Fatalf("ready has no session: %v", ready)
	}
	checkEvents := func(stage, want string) {
		t.Helper()
		data := d.query(t, "events-"+stage, "command", map[string]any{"name": "events"})
		if got := data["output"]; got != want {
			t.Fatalf("session events after %s = %q, want %q", stage, got, want)
		}
	}
	checkEvents("startup", "")

	created := d.query(t, "new", "new_session", nil)
	second, _ := created["session"].(string)
	if second == "" || second == first {
		t.Fatalf("new_session = %v, want a different session from %q", created, first)
	}
	want := fmt.Sprintf("start %s\nswitch %s to %s", second, first, second)
	checkEvents("new", want)

	d.query(t, "clear", "clear", nil)
	if got := d.query(t, "state", "get_state", nil)["session"]; got != second {
		t.Fatalf("session after clear = %v, want %s", got, second)
	}
	checkEvents("clear", want)
}

func TestSetModel(t *testing.T) {
	d, a, _, _ := startTestDriver(t, "auto", []fakeStep{{kind: "text", text: "Done."}})

	d.send(map[string]any{"id": "m0", "type": "set_model", "model": "nope"})
	resp := d.waitFor("error", 5*time.Second)
	if resp["id"] != "m0" {
		t.Fatalf("unknown set_model = %v, want an error for m0", resp)
	}
	if a.Model.ID != "mock" {
		t.Fatal("failed set_model moved the model")
	}

	d.send(map[string]any{"id": "m1", "type": "set_model", "model": "mock2"})
	resp = d.waitFor("response", 5*time.Second)
	data, _ := resp["data"].(map[string]any)
	if data["provider"] != "mock" || data["model"] != "mock2" || data["api"] != "responses" {
		t.Fatalf("set_model data = %v", data)
	}
	d.send(map[string]any{"id": "s1", "type": "get_state"})
	resp = d.waitFor("response", 5*time.Second)
	data, _ = resp["data"].(map[string]any)
	if data["model"] != "mock2" || data["api"] != "responses" {
		t.Fatalf("get_state after switch = %v", data)
	}

	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "/model mock"})
	resp = d.waitFor("response", 5*time.Second)
	data, _ = resp["data"].(map[string]any)
	if data["model"] != "mock" || data["api"] != "chat" {
		t.Fatalf("slash /model data = %v", data)
	}

	d.send(map[string]any{"id": "p2", "type": "prompt", "message": "Say hi"})
	d.waitFor("response", 5*time.Second)
	settled := d.waitFor("agent_settled", 10*time.Second)
	if settled["error"] != nil {
		t.Fatalf("turn after switch settled with error: %v", settled["error"])
	}
	d.quit(t)
}

func TestModelSwitchHonorsExplicitProvider(t *testing.T) {
	setup := func(t *testing.T) (*app.App, *app.Runner) {
		t.Helper()
		t.Setenv("OPENAI_MODEL", "")
		t.Setenv("OPENAI_API_MODE", "")
		t.Setenv("OPENAI_BASE_URL", "")
		a, runner, _ := setupTestApp(t, "auto", nil)
		a.Config.Providers["other"] = config.Provider{
			API: "responses", BaseURL: "https://other.example/v1",
			Models: []config.Model{{ID: "other-only"}, {ID: "mock"}},
		}
		return a, runner
	}
	checkUnchanged := func(t *testing.T, a *app.App, client *llm.Client) {
		t.Helper()
		if a.Cfg.Client != client || a.Provider != "mock" || a.Model.ID != "mock" || a.Cfg.Client.Model != "mock" {
			t.Errorf("rejected switch selected %s/%s, original client retained = %t", a.Provider, a.Model.ID, a.Cfg.Client == client)
		}
	}
	const wantError = `unknown model "other-only" for provider "mock"`
	t.Run("RPC", func(t *testing.T) {
		a, runner := setup(t)
		client := a.Cfg.Client
		d := startDriver(t, a, runner)
		d.waitFor("ready", 5*time.Second)
		defer d.quit(t)
		d.send(map[string]any{"id": "bad", "type": "set_model", "provider": "mock", "model": "other-only"})
		reply := waitForReply(d, "bad", 5*time.Second)
		if reply["type"] != "error" || !strings.Contains(fmt.Sprint(reply["error"]), wantError) {
			t.Errorf("set_model reply = %v, want %q", reply, wantError)
		}
		state := d.query(t, "state", "get_state", nil)
		if state["model"] != "mock" || state["api"] != "chat" {
			t.Errorf("get_state after rejection = %v/%v, want mock/chat", state["model"], state["api"])
		}
		checkUnchanged(t, a, client)
	})
	t.Run("REPL", func(t *testing.T) {
		a, runner := setup(t)
		client := a.Cfg.Client
		var printed string
		runner.Print = func(format string, args ...any) { printed = fmt.Sprintf(format, args...) }
		runner.Handle(t.Context(), "/model mock/other-only")
		if !strings.Contains(printed, "[error] "+wantError) {
			t.Errorf("/model printed %q, want %q", printed, wantError)
		}
		checkUnchanged(t, a, client)

		for _, step := range []struct{ arg, provider, model string }{
			{"other-only", "other", "other-only"},
			{"mock", "other", "mock"},
			{"mock/mock", "mock", "mock"},
		} {
			runner.Handle(t.Context(), "/model "+step.arg)
			if a.Provider != step.provider || a.Model.ID != step.model {
				t.Fatalf("/model %s selected %s/%s, want %s/%s", step.arg, a.Provider, a.Model.ID, step.provider, step.model)
			}
		}
	})
}

func TestListRenameResumeSessions(t *testing.T) {
	d, a, _, _ := startTestDriver(t, "auto", []fakeStep{{kind: "text", text: "Done."}})

	other, err := session.Open("second", session.OpenOptions{Workspace: a.Root})
	if err != nil {
		t.Fatal(err)
	}
	if err := other.Append(llm.Message{Role: "user", Content: "task about beta"}); err != nil {
		t.Fatal(err)
	}
	other.Close()
	current := a.Store.ID

	d.send(map[string]any{"id": "l1", "type": "list_sessions"})
	resp := d.waitFor("response", 5*time.Second)
	data, _ := resp["data"].(map[string]any)
	rows, _ := data["sessions"].([]any)
	if len(rows) != 2 {
		t.Fatalf("list_sessions = %v", data)
	}
	seen := map[string]bool{}
	for _, row := range rows {
		m, _ := row.(map[string]any)
		seen[m["id"].(string)] = m["current"].(bool)
	}
	if seen[current] != true || seen["second"] != false {
		t.Fatalf("list_sessions current flags = %v", seen)
	}

	d.send(map[string]any{"id": "r1", "type": "rename_session", "name": "second", "new": "renamed"})
	resp = d.waitFor("response", 5*time.Second)
	data, _ = resp["data"].(map[string]any)
	if data["renamed"] != true || data["to"] != "renamed" {
		t.Fatalf("rename_session data = %v", data)
	}
	d.send(map[string]any{"id": "r2", "type": "resume_session", "session": "renamed"})
	resp = d.waitFor("response", 5*time.Second)
	data, _ = resp["data"].(map[string]any)
	if data["session"] != "renamed" || data["messages"] != float64(1) {
		t.Fatalf("resume_session data = %v", data)
	}
	d.send(map[string]any{"id": "g1", "type": "get_state"})
	resp = d.waitFor("response", 5*time.Second)
	data, _ = resp["data"].(map[string]any)
	if data["session"] != "renamed" {
		t.Fatalf("get_state after resume = %v", data)
	}
	if len(a.History) != 1 || a.History[0].Content != "task about beta" {
		t.Fatalf("history after resume = %v", a.History)
	}

	d.send(map[string]any{"id": "r3", "type": "resume_session", "session": "nope"})
	if resp := d.waitFor("error", 5*time.Second); resp["id"] != "r3" {
		t.Fatalf("unknown resume = %v", resp)
	}
	d.send(map[string]any{"id": "r4", "type": "rename_session", "name": "renamed", "new": current})
	if resp := d.waitFor("error", 5*time.Second); resp["id"] != "r4" {
		t.Fatalf("rename onto existing = %v", resp)
	}

	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "/sessions"})
	resp = d.waitFor("response", 5*time.Second)
	data, _ = resp["data"].(map[string]any)
	rows, _ = data["sessions"].([]any)
	if len(rows) != 2 {
		t.Fatalf("slash /sessions = %v", data)
	}
	d.quit(t)
}

func TestListPlugins(t *testing.T) {
	writePlugins := func(root string) {
		writeTestPlugin(t, root, "echo", `harness.registerTool("echo", "Echo.", {type: "object", properties: {}}, () => "echo");`)
		writeTestPlugin(t, root, "off", `harness.registerTool("offtool", "Off.", {type: "object", properties: {}}, () => "off");`)
		writeTestPlugin(t, root, "boom", `throw new Error("kaboom");`)
		cfg := `{"providers": {"mock": {"apiKey": "$OPENAI_API_KEY", "baseUrl": "http://127.0.0.1:1", "api": "chat", "models": [{"id": "mock", "input": ["text", "image"]}]}}, "plugins": {"disabled": ["off"]}}`
		if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	d, _, _, _ := startTestDriver(t, "auto", []fakeStep{{kind: "text", text: "Done."}}, writePlugins)

	d.send(map[string]any{"id": "p1", "type": "list_plugins"})
	resp := d.waitFor("response", 5*time.Second)
	data, _ := resp["data"].(map[string]any)
	rows, _ := data["plugins"].([]any)
	if len(rows) != 3 {
		t.Fatalf("list_plugins = %v", data)
	}
	byName := map[string]map[string]any{}
	for _, row := range rows {
		m, _ := row.(map[string]any)
		byName[m["name"].(string)] = m
	}
	echo := byName["echo"]
	if echo["state"] != "loaded" || echo["version"] != "0.1.0" || echo["description"] != "echo plugin." {
		t.Fatalf("echo row = %v", echo)
	}
	tools, _ := echo["tools"].([]any)
	if len(tools) != 1 || tools[0] != "echo" {
		t.Fatalf("echo tools = %v", tools)
	}
	if byName["off"]["state"] != "disabled" {
		t.Fatalf("off row = %v", byName["off"])
	}
	boom := byName["boom"]
	if boom["state"] != "skipped" || !strings.Contains(fmt.Sprintf("%v", boom["error"]), "kaboom") {
		t.Fatalf("boom row = %v", boom)
	}

	d.send(map[string]any{"id": "p2", "type": "prompt", "message": "/plugins"})
	resp = d.waitFor("response", 5*time.Second)
	data, _ = resp["data"].(map[string]any)
	rows, _ = data["plugins"].([]any)
	if len(rows) != 3 {
		t.Fatalf("slash /plugins = %v", data)
	}
	d.quit(t)
}

func TestHistoryReturnsTranscript(t *testing.T) {
	d, _, _, ready := startTestDriver(t, "auto", []fakeStep{{kind: "text", text: "forty two"}})
	sessionA := ready["session"].(string)

	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "What is 6 times 7?"})
	d.waitFor("response", 5*time.Second)
	d.waitFor("agent_settled", 5*time.Second)

	data := d.query(t, "h1", "history", nil)
	if data["session"] != sessionA {
		t.Fatalf("history session = %v, want %s", data["session"], sessionA)
	}
	msgs, _ := data["messages"].([]any)
	if len(msgs) < 2 {
		t.Fatalf("history messages = %d, want >= 2", len(msgs))
	}
	first, _ := msgs[0].(map[string]any)
	if first["role"] != "user" || !strings.Contains(fmt.Sprintf("%v", first["content"]), "6 times 7") {
		t.Fatalf("first history message = %v", first)
	}
	last, _ := msgs[len(msgs)-1].(map[string]any)
	if last["role"] != "assistant" || !strings.Contains(fmt.Sprintf("%v", last["content"]), "forty two") {
		t.Fatalf("last history message = %v", last)
	}

	d.send(map[string]any{"id": "n1", "type": "new_session"})
	resp := d.waitFor("response", 5*time.Second)
	sessionB := resp["data"].(map[string]any)["session"].(string)
	d.send(map[string]any{"id": "p2", "type": "prompt", "message": "What is 8 times 9?"})
	d.waitFor("response", 5*time.Second)
	d.waitFor("agent_settled", 5*time.Second)
	d.send(map[string]any{"id": "r1", "type": "resume_session", "session": sessionA})
	d.waitFor("response", 5*time.Second)
	data = d.query(t, "h2", "history", map[string]any{"session": sessionB})
	msgs, _ = data["messages"].([]any)
	if len(msgs) < 2 {
		t.Fatalf("session B history messages = %d, want >= 2", len(msgs))
	}
	first, _ = msgs[0].(map[string]any)
	if first["role"] != "user" || !strings.Contains(fmt.Sprintf("%v", first["content"]), "8 times 9") {
		t.Fatalf("session B first message = %v", first)
	}

	d.send(map[string]any{"id": "h3", "type": "history", "session": "no-such-session"})
	resp = d.waitFor("error", 5*time.Second)
	if resp["id"] != "h3" {
		t.Fatalf("unknown-session history response = %v", resp)
	}
	d.send(map[string]any{"id": "h4", "type": "history", "session": "../x"})
	resp = d.waitFor("error", 5*time.Second)
	if resp["id"] != "h4" {
		t.Fatalf("invalid-id history response = %v", resp)
	}
	d.quit(t)
}

func TestListModels(t *testing.T) {
	d, _, _, _ := startTestDriver(t, "auto", []fakeStep{{kind: "text", text: "hi"}})
	data := d.query(t, "m1", "list_models", nil)
	provs, _ := data["providers"].([]any)
	if len(provs) != 1 {
		t.Fatalf("providers = %v", data)
	}
	prov, _ := provs[0].(map[string]any)
	if prov["name"] != "mock" || prov["api"] != "chat" {
		t.Fatalf("provider = %v", prov)
	}
	models, _ := prov["models"].([]any)
	if len(models) != 2 {
		t.Fatalf("models = %v", prov)
	}
	byID := map[string]map[string]any{}
	for _, m := range models {
		mm, _ := m.(map[string]any)
		byID[mm["id"].(string)] = mm
	}
	mock := byID["mock"]
	if mock["api"] != "chat" || mock["context_window"] != float64(128000) || mock["max_tokens"] != float64(16384) {
		t.Fatalf("mock model = %v", mock)
	}
	input, _ := mock["input"].([]any)
	if len(input) != 2 || input[0] != "text" || input[1] != "image" {
		t.Fatalf("mock input = %v", input)
	}
	mock2 := byID["mock2"]
	if mock2["api"] != "responses" || mock2["context_window"] != float64(128000) || mock2["max_tokens"] != float64(16384) {
		t.Fatalf("mock2 model = %v", mock2)
	}
	input, _ = mock2["input"].([]any)
	if len(input) != 1 || input[0] != "text" {
		t.Fatalf("mock2 input = %v", input)
	}
	d.quit(t)
}

func TestListSkills(t *testing.T) {
	addSkill := func(root string) {
		dir := filepath.Join(root, ".agents", "skills", "demo")
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "SKILL.md"), []byte("---\nname: demo\ndescription: A demo skill.\n---\n# Demo\nBody here.\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	d, _, _, _ := startTestDriver(t, "auto", []fakeStep{{kind: "text", text: "hi"}}, addSkill)
	data := d.query(t, "s1", "list_skills", nil)
	rows, _ := data["skills"].([]any)
	if len(rows) != 1 {
		t.Fatalf("skills = %v", data)
	}
	row, _ := rows[0].(map[string]any)
	if row["name"] != "demo" || row["description"] != "A demo skill." {
		t.Fatalf("skill row = %v", row)
	}
	d.quit(t)
}

func TestGetStateHasWindow(t *testing.T) {
	d, _, _, _ := startTestDriver(t, "auto", []fakeStep{{kind: "text", text: "hi"}})
	data := d.query(t, "g1", "get_state", nil)
	if data["context_window"] != float64(128000) {
		t.Fatalf("context_window = %v, want 128000", data["context_window"])
	}
	if data["max_tokens"] != float64(16384) {
		t.Fatalf("max_tokens = %v, want 16384", data["max_tokens"])
	}
	d.quit(t)
}

func TestSetToolModeAndDeleteSession(t *testing.T) {
	d, a, _, _ := startTestDriver(t, "auto", []fakeStep{{kind: "text", text: "Done."}})

	other, err := session.Open("second", session.OpenOptions{Workspace: a.Root})
	if err != nil {
		t.Fatal(err)
	}
	if err := other.Append(llm.Message{Role: "user", Content: "task about beta"}); err != nil {
		t.Fatal(err)
	}
	other.Close()
	current := a.Store.ID

	d.send(map[string]any{"id": "m0", "type": "set_tool_mode", "mode": "bogus"})
	if resp := d.waitFor("error", 5*time.Second); resp["id"] != "m0" {
		t.Fatalf("bogus set_tool_mode = %v, want an error for m0", resp)
	}
	d.send(map[string]any{"id": "m0b", "type": "set_tool_mode"})
	if resp := d.waitFor("error", 5*time.Second); resp["id"] != "m0b" {
		t.Fatalf("missing-mode set_tool_mode = %v, want an error for m0b", resp)
	}
	if got := toolModeOf(t, d); got != "default" {
		t.Fatalf("tool_mode after bad switches = %q, want default", got)
	}

	d.send(map[string]any{"id": "m1", "type": "set_tool_mode", "mode": "plan"})
	resp := d.waitFor("response", 5*time.Second)
	data, _ := resp["data"].(map[string]any)
	if data["tool_mode"] != "plan" {
		t.Fatalf("set_tool_mode data = %v", data)
	}
	if got := toolModeOf(t, d); got != "plan" {
		t.Fatalf("tool_mode after switch = %q, want plan", got)
	}
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "hello"})
	d.waitFor("response", 5*time.Second)
	settled := d.waitFor("agent_settled", 10*time.Second)
	if settled["error"] != nil {
		t.Fatalf("turn in plan mode settled with error: %v", settled["error"])
	}
	if settled["tool_mode"] != "plan" {
		t.Fatalf("agent_settled tool_mode = %v, want plan", settled["tool_mode"])
	}
	d.send(map[string]any{"id": "m2", "type": "set_tool_mode", "mode": "default"})
	resp = d.waitFor("response", 5*time.Second)
	data, _ = resp["data"].(map[string]any)
	if data["tool_mode"] != "default" {
		t.Fatalf("set_tool_mode back = %v", data)
	}

	d.send(map[string]any{"id": "d1", "type": "delete_session", "session": "second"})
	resp = d.waitFor("response", 5*time.Second)
	data, _ = resp["data"].(map[string]any)
	if data["deleted"] != true || data["session"] != "second" {
		t.Fatalf("delete_session data = %v", data)
	}
	d.send(map[string]any{"id": "l1", "type": "list_sessions"})
	resp = d.waitFor("response", 5*time.Second)
	data, _ = resp["data"].(map[string]any)
	rows, _ := data["sessions"].([]any)
	if len(rows) != 1 {
		t.Fatalf("list_sessions after delete = %v", data)
	}
	d.send(map[string]any{"id": "d2", "type": "delete_session", "session": "second"})
	if resp := d.waitFor("error", 5*time.Second); resp["id"] != "d2" {
		t.Fatalf("deleting an unknown session = %v, want an error for d2", resp)
	}
	d.send(map[string]any{"id": "d3", "type": "delete_session", "session": current})
	if resp := d.waitFor("error", 5*time.Second); resp["id"] != "d3" {
		t.Fatalf("deleting the current session = %v, want an error for d3", resp)
	}
	d.send(map[string]any{"id": "d4", "type": "delete_session"})
	if resp := d.waitFor("error", 5*time.Second); resp["id"] != "d4" {
		t.Fatalf("deleting with no id = %v, want an error for d4", resp)
	}
	d.quit(t)
}
