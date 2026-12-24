package app

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
	"unicode/utf8"

	"nook/internal/agent"
	"nook/internal/config"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

func intPtr(v int) *int    { return &v }
func boolPtr(v bool) *bool { return &v }

func TestPropertyOptionPrecedenceMatrix(t *testing.T) {
	// 1. resolveBoolSetting: strict flag > env > file > default(false).
	boolEnvs := []struct {
		set  bool
		val  string
		want *bool
	}{
		{false, "", nil},
		{true, "", nil},
		{true, "1", boolPtr(true)},
		{true, "true", boolPtr(true)},
		{true, " TRUE ", boolPtr(true)},
		{true, "0", boolPtr(false)},
		{true, "false", boolPtr(false)},
		{true, " FALSE ", boolPtr(false)},
		{true, "maybe", nil},
		{true, "1abc", nil},
	}
	fileBools := []*bool{nil, boolPtr(false), boolPtr(true)}
	for _, flagVal := range []bool{false, true} {
		for _, env := range boolEnvs {
			for _, cfgVal := range fileBools {
				if env.set {
					t.Setenv("NOOK_TEST_BOOL", env.val)
				} else {
					_ = os.Unsetenv("NOOK_TEST_BOOL")
				}
				got := resolveBoolSetting(flagVal, "NOOK_TEST_BOOL", cfgVal)
				want := false
				if flagVal {
					want = true
				} else if env.want != nil {
					want = *env.want
				} else if cfgVal != nil {
					want = *cfgVal
				}
				if got != want {
					t.Fatalf("resolveBoolSetting(flag=%v, envSet=%v env=%q, cfg=%v) = %v, want %v",
						flagVal, env.set, env.val, cfgVal, got, want)
				}
			}
		}
	}

	// 2. resolveMaxTokens & resolveContextLimit: strict precedence, reject trailing garbage, maxTokens < contextLimit.
	rng := rand.New(rand.NewPCG(42, 99))
	envSamples := []string{"", "0", "-5", "10abc", "abc", " 4096 ", "8192", "9999999"}
	for i := 0; i < 200; i++ {
		flagCtx := []int{0, -1, 5000, 64000}[rng.IntN(4)]
		envCtx := envSamples[rng.IntN(len(envSamples))]
		envMax := envSamples[rng.IntN(len(envSamples))]
		var mdlCtx, fileCtx, mdlMax, fileMax *int
		if rng.IntN(2) == 1 {
			mdlCtx = intPtr([]int{2000, 32000, 100000}[rng.IntN(3)])
		}
		if rng.IntN(2) == 1 {
			fileCtx = intPtr([]int{4000, 64000, 128000}[rng.IntN(3)])
		}
		if rng.IntN(2) == 1 {
			mdlMax = intPtr([]int{512, 4096, 16384}[rng.IntN(3)])
		}
		if rng.IntN(2) == 1 {
			fileMax = intPtr([]int{1024, 8192, 32768}[rng.IntN(3)])
		}
		t.Setenv("OPENAI_CONTEXT_LIMIT", envCtx)
		t.Setenv("ANTHROPIC_MAX_TOKENS", envMax)
		mdl := config.Model{ContextWindow: mdlCtx, MaxTokens: mdlMax}
		cfg := &config.File{ContextLimit: fileCtx, AnthropicMaxTokens: fileMax}

		gotCtx := resolveContextLimit(flagCtx, mdl, cfg)
		wantCtx := config.DefaultContextWindow
		if flagCtx > 0 {
			wantCtx = flagCtx
		} else if n, ok := parsePositiveEnvInt("OPENAI_CONTEXT_LIMIT"); ok {
			wantCtx = n
		} else if mdlCtx != nil {
			wantCtx = *mdlCtx
		} else if fileCtx != nil {
			wantCtx = *fileCtx
		}
		if gotCtx != wantCtx {
			t.Fatalf("iter %d: resolveContextLimit = %d, want %d (flag=%d env=%q mdl=%v file=%v)",
				i, gotCtx, wantCtx, flagCtx, envCtx, mdlCtx, fileCtx)
		}

		gotMax := resolveMaxTokens(mdl, cfg, gotCtx)
		wantRaw := config.DefaultMaxTokens
		if n, ok := parsePositiveEnvInt("ANTHROPIC_MAX_TOKENS"); ok {
			wantRaw = n
		} else if mdlMax != nil {
			wantRaw = *mdlMax
		} else if fileMax != nil {
			wantRaw = *fileMax
		}
		wantMax := agent.ClampOutputLimit(wantRaw, gotCtx)
		if gotMax != wantMax {
			t.Fatalf("iter %d: resolveMaxTokens = %d, want %d (env=%q mdl=%v file=%v ctx=%d)",
				i, gotMax, wantMax, envMax, mdlMax, fileMax, gotCtx)
		}
		if gotCtx > 1 && gotMax >= gotCtx {
			t.Fatalf("iter %d: maxTokens %d must be strictly < contextLimit %d", i, gotMax, gotCtx)
		}
	}

	// 3. resolveSecondsSetting: rejects trailing garbage ("10abc") and overflow.
	t.Setenv("NOOK_TEST_SECS", "10abc")
	if d := resolveSecondsSetting(-1, true, "NOOK_TEST_SECS", intPtr(45), 120*time.Second, 0); d != 45*time.Second {
		t.Fatalf("10abc should fall through to config 45s, got %v", d)
	}
	t.Setenv("NOOK_TEST_SECS", fmt.Sprintf("%d", math.MaxInt))
	if d := resolveSecondsSetting(-1, true, "NOOK_TEST_SECS", intPtr(30), 120*time.Second, 0); d != 30*time.Second {
		t.Fatalf("overflow env should fall through to config 30s, got %v", d)
	}
	t.Setenv("NOOK_TEST_SECS", "0")
	if d := resolveSecondsSetting(-1, true, "NOOK_TEST_SECS", intPtr(30), 120*time.Second, 0); d != 0 {
		t.Fatalf("env 0 should disable (0s), got %v", d)
	}
	t.Setenv("NOOK_TEST_SECS", "0")
	if d := resolveSecondsSetting(0, false, "NOOK_TEST_SECS", intPtr(30), 120*time.Second, -1); d != -1 {
		t.Fatalf("env 0 with flagZeroDisables=false should return disableVal -1, got %v", d)
	}
}

func TestPropertySessionLifecycleAndFaultIsolation(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("KEY_A", "key-a")
	t.Setenv("KEY_B", "key-b")
	root := t.TempDir()
	propCfg := `{
		"defaultProvider": "prov-a",
		"defaultModel": "a1",
		"providers": {
			"prov-a": {
				"baseUrl": "http://127.0.0.1:11/v1", "api": "chat", "apiKey": "$KEY_A",
				"models": [
					{"id": "a1", "contextWindow": 128000, "maxTokens": 4096, "input": ["text"]},
					{"id": "a2", "api": "anthropic-messages", "contextWindow": 128000, "maxTokens": 4096, "input": ["text", "image"]}
				]
			},
			"prov-b": {
				"baseUrl": "http://127.0.0.1:12/v1", "api": "openai-responses", "apiKey": "$KEY_B",
				"models": [{"id": "b1", "contextWindow": 128000, "maxTokens": 4096}]
			}
		}
	}`
	if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(propCfg), 0o600); err != nil {
		t.Fatal(err)
	}
	writeTestPNG(t, root, "pic.png")

	chatSSE := "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n" +
		"data: {\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":10,\"total_tokens\":60}}\n\n" +
		"data: [DONE]\n\n"
	anthSSE := "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"role\":\"assistant\",\"usage\":{\"input_tokens\":50,\"output_tokens\":0}}}\n\n" +
		"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n" +
		"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n" +
		"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":10}}\n\n" +
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
	rt := roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.Body != nil {
			_, _ = io.Copy(io.Discard, req.Body)
			_ = req.Body.Close()
		}
		body := chatSSE
		if strings.HasSuffix(req.URL.Path, "/messages") {
			body = anthSSE
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
			Body:       io.NopCloser(strings.NewReader(body)),
			Request:    req,
		}, nil
	})

	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, Mode: "auto", MaxSteps: 2})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	a.Cfg.MaxLLMAttempts = 1
	a.Cfg.Client.HTTP = &http.Client{Transport: rt}
	r := &Runner{App: a, Print: func(string, ...any) {}}
	ctx := context.Background()

	var knownSessions []string
	knownSessions = append(knownSessions, a.Store.ID)

	assertInvariants := func(step int, op string) {
		t.Helper()
		if a.Store != nil && a.Cfg.Client != nil && a.Cfg.Client.PromptCacheKey != a.Store.ID {
			t.Fatalf("step %d (%s): PromptCacheKey=%q != Store.ID=%q", step, op, a.Cfg.Client.PromptCacheKey, a.Store.ID)
		}
	}

	rng := rand.New(rand.NewPCG(7, 13))
	for step := 0; step < 40; step++ {
		switch rng.IntN(8) {
		case 0: // normal turn
			r.Handle(ctx, fmt.Sprintf("task-%d", step))
			if r.historyLoadErr == nil && r.LastErr != nil {
				t.Fatalf("step %d: normal turn failed unexpectedly: %v", step, r.LastErr)
			}
			assertInvariants(step, "turn")
		case 1: // inject historyLoadErr and verify Rollback/doCompact refuse to overwrite disk
			r.historyLoadErr = fmt.Errorf("injected reload error")
			beforeDisk, _ := os.ReadFile(a.Store.Path)
			// Corrupt store file temporarily so prepareInput cannot recover it.
			f, err := os.OpenFile(a.Store.Path, os.O_APPEND|os.O_WRONLY, 0o600)
			if err != nil {
				t.Fatal(err)
			}
			_, _ = f.WriteString("{corrupt\n")
			_ = f.Close()
			if _, _, err := r.Rollback(1); err == nil {
				t.Fatalf("step %d: Rollback succeeded despite unrecoverable historyLoadErr", step)
			}
			r.doCompact(ctx)
			if r.LastErr == nil {
				t.Fatalf("step %d: doCompact succeeded despite unrecoverable historyLoadErr", step)
			}
			// Restore clean disk file and recover via NewSession/ClearHistory.
			if err := os.WriteFile(a.Store.Path, beforeDisk, 0o600); err != nil {
				t.Fatal(err)
			}
			if rng.IntN(2) == 0 {
				id, err := r.NewSession()
				if err != nil {
					t.Fatal(err)
				}
				knownSessions = append(knownSessions, id)
			} else {
				if err := r.ClearHistory(); err != nil {
					t.Fatal(err)
				}
			}
			if r.historyLoadErr != nil {
				t.Fatalf("step %d: historyLoadErr was not cleared after reset/clear", step)
			}
			assertInvariants(step, "fault-recovery")
		case 2: // ClearHistory zeroes LastPromptTokens & clears todos
			a.Cfg.LastPromptTokens = 9999
			_, _ = a.Cfg.Exec.TodoWrite(tools.TodoWriteArgs{Todos: []tools.TodoItem{{ID: "1", Content: "x", Status: "pending"}}})
			if err := r.ClearHistory(); err != nil {
				t.Fatal(err)
			}
			if a.Cfg.LastPromptTokens != 0 || len(a.History) != 0 || len(a.Cfg.Exec.ListTodos()) != 0 || r.historyLoadErr != nil {
				t.Fatalf("step %d: ClearHistory violated invariants: tokens=%d hist=%d todos=%d err=%v",
					step, a.Cfg.LastPromptTokens, len(a.History), len(a.Cfg.Exec.ListTodos()), r.historyLoadErr)
			}
			assertInvariants(step, "clear")
		case 3: // Rollback zeroes LastPromptTokens
			r.Handle(ctx, "rollback-me")
			a.Cfg.LastPromptTokens = 8888
			if _, _, err := r.Rollback(1); err != nil {
				t.Fatalf("step %d: Rollback failed: %v", step, err)
			}
			if a.Cfg.LastPromptTokens != 0 {
				t.Fatalf("step %d: Rollback did not zero LastPromptTokens (%d)", step, a.Cfg.LastPromptTokens)
			}
			assertInvariants(step, "rollback")
		case 4: // NewSession
			id, err := r.NewSession()
			if err != nil {
				t.Fatal(err)
			}
			knownSessions = append(knownSessions, id)
			assertInvariants(step, "new-session")
		case 5: // ResumeSession
			target := knownSessions[rng.IntN(len(knownSessions))]
			r.historyLoadErr = fmt.Errorf("stale from old session")
			if _, err := r.ResumeSession(target); err != nil {
				t.Fatal(err)
			}
			if r.historyLoadErr != nil {
				t.Fatalf("step %d: ResumeSession did not clear historyLoadErr", step)
			}
			assertInvariants(step, "resume")
		case 6: // SwitchModel with pending image to text-only model must fail closed
			if _, _, _, err := a.SwitchModel("prov-a", "a2"); err != nil {
				t.Fatal(err)
			}
			a.Cfg.Client.HTTP = &http.Client{Transport: rt}
			if _, err := a.AttachImage("pic.png"); err != nil {
				t.Fatal(err)
			}
			if _, _, _, err := a.SwitchModel("prov-a", "a1"); err == nil {
				t.Fatalf("step %d: SwitchModel to text-only model succeeded with PendingImages", step)
			}
			if a.Model.ID != "a2" || len(a.PendingImages) != 1 {
				t.Fatalf("step %d: failed SwitchModel mutated state: model=%s pending=%d", step, a.Model.ID, len(a.PendingImages))
			}
			a.PendingImages = nil
			assertInvariants(step, "switch-model")
		case 7: // runOnce with closed store fails atomically without clearing attachments or incrementing Turns
			turnsBefore := r.Turns
			if _, _, _, err := a.SwitchModel("prov-a", "a2"); err != nil {
				t.Fatal(err)
			}
			a.Cfg.Client.HTTP = &http.Client{Transport: rt}
			if _, err := a.AttachImage("pic.png"); err != nil {
				t.Fatal(err)
			}
			oldStore := a.Store
			_ = oldStore.Close()
			r.runOnce(ctx, "should fail append")
			if r.LastErr == nil {
				t.Fatalf("step %d: runOnce on closed store should fail", step)
			}
			if r.Turns != turnsBefore || len(a.PendingImages) != 1 {
				t.Fatalf("step %d: failed runOnce mutated Turns (%d->%d) or PendingImages (%d)",
					step, turnsBefore, r.Turns, len(a.PendingImages))
			}
			a.PendingImages = nil
			id, err := r.NewSession()
			if err != nil {
				t.Fatal(err)
			}
			knownSessions = append(knownSessions, id)
			assertInvariants(step, "append-fault")
		}
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

func TestSetupContextErrorCleansUpStoreLSPAndMCP(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OPENAI_API_KEY", "test-key")
	root := t.TempDir()
	// Configure a fast stub MCP server that completes initialize + tools/list
	// and writes its PID so we can assert SetupContext kills it on failure.
	pidFile := filepath.Join(root, "mcp.pid")
	mcpScript := filepath.Join(root, "mcp.sh")
	script := fmt.Sprintf(`#!/bin/sh
echo $$ > %q
while IFS= read -r line; do
  case "$line" in
    *'"initialize"'*)
      echo '{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2024-11-05","capabilities":{},"serverInfo":{"name":"stub","version":"1"}}}'
      ;;
    *'"tools/list"'*)
      echo '{"jsonrpc":"2.0","id":2,"result":{"tools":[]}}'
      ;;
  esac
done
`, pidFile)
	if err := os.WriteFile(mcpScript, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := fmt.Sprintf(`{
		"providers": {"mock": {"apiKey": "$OPENAI_API_KEY", "baseUrl": "http://127.0.0.1:1", "api": "chat", "models": [{"id": "mock", "input": ["text", "image"]}]}},
		"mcpServers": {"stub": {"command": %q}}
	}`, mcpScript)
	if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o600); err != nil {
		t.Fatal(err)
	}
	// Fail late in SetupContext via missing -image path; defer must close MCP, LSP, and Store.
	_, err := SetupContext(context.Background(), Params{
		WorkspaceTrust: "trust",
		Root:           root,
		SessionID:      "cleanup-sess",
		Images:         []string{"does-not-exist.png"},
	})
	if err == nil || !strings.Contains(err.Error(), "-image") {
		t.Fatalf("SetupContext err = %v, want -image failure", err)
	}
	// Verify MCP child process started AND was terminated by SetupContext's cleanup defer.
	rawPID, err := os.ReadFile(pidFile)
	if err != nil {
		t.Fatalf("expected MCP server to have started and written pid file: %v", err)
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(rawPID)))
	if err != nil || pid <= 0 {
		t.Fatalf("invalid MCP pid %q: %v", string(rawPID), err)
	}
	if err := syscall.Kill(pid, 0); err == nil {
		t.Fatalf("MCP subprocess pid=%d leaked after SetupContext failure", pid)
	}
	// The session writer lock must have been released, so reopening the same ID succeeds immediately.
	s, err := session.Open("cleanup-sess", session.OpenOptions{Workspace: root})
	if err != nil {
		t.Fatalf("session writer lock leaked after SetupContext failure: %v", err)
	}
	_ = s.Close()
}

func TestNilStoreGuardsAndUTF8JobsTruncation(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	root := t.TempDir()
	exec := &tools.Executor{Root: root}
	var printed []string
	a := &App{
		Root: root,
		Cfg:  &agent.Config{Exec: exec, Mode: "auto"},
	}
	r := &Runner{
		App:   a,
		Print: func(format string, args ...any) { printed = append(printed, fmt.Sprintf(format, args...)) },
	}
	// None of these may panic when Store == nil.
	r.Handle(context.Background(), "/export")
	r.Handle(context.Background(), "/clear")
	r.Handle(context.Background(), "/sessions")
	r.Handle(context.Background(), "hello task")
	if _, _, err := r.Rollback(1); err == nil {
		t.Fatal("Rollback with nil Store should fail")
	}
	if _, err := r.LoadSkill("missing"); err == nil {
		t.Fatal("LoadSkill with nil Store should fail")
	}
	r.historyLoadErr = fmt.Errorf("boom")
	if err := r.prepareInput(); err == nil {
		t.Fatal("prepareInput with nil Store and historyLoadErr should fail")
	}

	// UTF-8 multibyte command >80 bytes in printJobs must produce valid UTF-8.
	longCmd := "echo " + strings.Repeat("中文命令测试", 20)
	job, err := exec.BashBackground(context.Background(), tools.BashArgs{Command: longCmd})
	if err != nil {
		t.Fatal(err)
	}
	<-job.Done()
	printed = nil
	r.printJobs()
	if len(printed) == 0 {
		t.Fatal("printJobs produced no output")
	}
	for _, line := range printed {
		if !utf8.ValidString(line) {
			t.Fatalf("printJobs produced invalid UTF-8: %q", line)
		}
		if !strings.Contains(line, "…") {
			t.Fatalf("printJobs did not truncate >80-byte command: %q", line)
		}
	}
}

func TestSlashCommandRegistryParityAndContracts(t *testing.T) {
	specs := BuiltinSlashCommands()
	if len(specs) < 20 {
		t.Fatalf("BuiltinSlashCommands count = %d, want >= 20", len(specs))
	}
	cases := []struct {
		line       string
		wantOK     bool
		wantName   string
		wantSub    string
		wantArg    string
		wantRPC    string
		wantKind   SlashCommandKind
		wantErrSub string
	}{
		{"/help", true, "/help", "", "", "help", SlashReadOnly, ""},
		{"/help extra", false, "", "", "", "", 0, ""},
		{"/status", true, "/status", "", "", "status", SlashReadOnly, ""},
		{"/export", true, "/export", "", "", "export", SlashControl, ""},
		{"/export out.md", true, "/export", "", "out.md", "export", SlashControl, ""},
		{"/model", true, "/model", "", "", "list_models", SlashReadOnly, ""},
		{"/model prov/m1", true, "/model", "", "prov/m1", "set_model", SlashControl, ""},
		{"/image", true, "/image", "", "", "list_pending_images", SlashControl, ""},
		{"/image a.png", true, "/image", "", "a.png", "attach_image", SlashControl, ""},
		{"/attach", true, "/attach", "", "", "list_pending_files", SlashControl, ""},
		{"/attach a.txt", true, "/attach", "", "a.txt", "attach_file", SlashControl, ""},
		{"/sessions", true, "/sessions", "", "", "list_sessions", SlashReadOnly, ""},
		{"/sessions search", true, "/sessions", "search", "", "search_sessions", SlashReadOnly, "Usage:"},
		{"/sessions search needle", true, "/sessions", "search", "needle", "search_sessions", SlashReadOnly, ""},
		{"/sessions unknown", false, "", "", "", "", 0, ""},
		{"/permissions", true, "/permissions", "", "", "get_state", SlashReadOnly, ""},
		{"/permissions auto", true, "/permissions", "", "auto", "set_approval_mode", SlashImmediate, ""},
		{"/jobs", true, "/jobs", "", "", "jobs", SlashReadOnly, ""},
		{"/jobs stop", true, "/jobs", "stop", "", "stop_job", SlashControl, "Usage:"},
		{"/jobs kill bg-1", true, "/jobs", "stop", "bg-1", "stop_job", SlashControl, ""},
		{"/resume", true, "/resume", "", "", "resume_session", SlashControl, "Usage:"},
		{"/resume s1", true, "/resume", "", "s1", "resume_session", SlashControl, ""},
		{"/rename one", true, "/rename", "", "one", "rename_session", SlashControl, "Usage:"},
		{"/rename a b", true, "/rename", "", "a b", "rename_session", SlashControl, ""},
		{"/trash", true, "/trash", "", "", "list_trash", SlashReadOnly, ""},
		{"/trash list", true, "/trash", "list", "", "list_trash", SlashReadOnly, ""},
		{"/trash restore", true, "/trash", "restore", "", "restore_trash", SlashControl, "Usage:"},
		{"/trash restore abc123", true, "/trash", "restore", "abc123", "restore_trash", SlashControl, ""},
		{"/trash purge", true, "/trash", "purge", "", "purge_trash", SlashControl, "Usage:"},
		{"/trash purge abc123", true, "/trash", "purge", "abc123", "purge_trash", SlashControl, ""},
		{"/trash purge-expired", true, "/trash", "purge-expired", "", "purge_expired_trash", SlashControl, ""},
		{"/trash unknown", false, "", "", "", "", 0, ""},
		{"/rollback", true, "/rollback", "", "", "rollback", SlashControl, ""},
		{"/rollback 2", true, "/rollback", "", "2", "rollback", SlashControl, ""},
		{"/rollback 0", true, "/rollback", "", "0", "rollback", SlashControl, "Usage:"},
		{"/todos", true, "/todo", "", "", "todos", SlashReadOnly, ""},
		{"/exit", true, "/quit", "", "", "quit", SlashControl, ""},
		{"/skill:greeter", true, "/skill", "", "greeter", "skill", SlashControl, ""},
		{"/unknown", false, "", "", "", "", 0, ""},
		{"plain prompt", false, "", "", "", "", 0, ""},
	}
	for _, tc := range cases {
		got, ok := ParseSlashCommand(tc.line)
		if ok != tc.wantOK {
			t.Errorf("ParseSlashCommand(%q) ok=%v, want %v (got=%+v)", tc.line, ok, tc.wantOK, got)
			continue
		}
		if !ok {
			continue
		}
		if got.Name != tc.wantName || got.Subcommand != tc.wantSub || got.Arg != tc.wantArg || got.RPCType != tc.wantRPC || got.Kind != tc.wantKind {
			t.Errorf("ParseSlashCommand(%q) = %+v, want name=%q sub=%q arg=%q rpc=%q kind=%v",
				tc.line, got, tc.wantName, tc.wantSub, tc.wantArg, tc.wantRPC, tc.wantKind)
		}
		if tc.wantErrSub != "" && !strings.Contains(got.UsageErr, tc.wantErrSub) {
			t.Errorf("ParseSlashCommand(%q) UsageErr=%q, want substring %q", tc.line, got.UsageErr, tc.wantErrSub)
		}
		if tc.wantErrSub == "" && got.UsageErr != "" {
			t.Errorf("ParseSlashCommand(%q) unexpected UsageErr=%q", tc.line, got.UsageErr)
		}
	}

	// Verify ListResolvedModels JSON schema & O(P+M) dedup of flat model.
	cw := 100000
	cfg := &config.File{Providers: map[string]config.Provider{
		"p": {
			API:   "anthropic-messages",
			Model: "flat",
			Models: []config.Model{
				{ID: "m1", Name: "M1", ContextWindow: &cw},
			},
		},
	}}
	provs := ListResolvedModels(cfg)
	if len(provs) != 1 || provs[0].API != "anthropic" || len(provs[0].Models) != 2 {
		t.Fatalf("ListResolvedModels = %+v", provs)
	}
	raw, err := json.Marshal(provs)
	if err != nil || !strings.Contains(string(raw), `"context_window":100000`) {
		t.Fatalf("ListResolvedModels json = %s, err=%v", raw, err)
	}

	// Verify Runner.StopJob honors context and persists job delivery.
	t.Setenv("HOME", t.TempDir())
	root := t.TempDir()
	store, err := session.Open("stop-job-test", session.OpenOptions{Workspace: root})
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	exec := &tools.Executor{Root: root}
	exec.SwitchSession(store.ID)
	job, err := exec.BashBackground(context.Background(), tools.BashArgs{Command: "sleep 30"})
	if err != nil {
		t.Fatal(err)
	}
	r := &Runner{
		App:   &App{Root: root, Store: store, Cfg: &agent.Config{Exec: exec}},
		Print: func(string, ...any) {},
	}
	res, err := r.StopJob(context.Background(), job.ID)
	if err != nil || res.Text == "" {
		t.Fatalf("StopJob = %+v, err=%v", res, err)
	}
}

func TestIncrementalHistorySyncFallbackAndImageCache(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	root := t.TempDir()
	store, err := session.Open("inc-sync", session.OpenOptions{Workspace: root})
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	if err := store.Append(llm.Message{Role: "user", Kind: "task", Content: "hi"}); err != nil {
		t.Fatal(err)
	}
	preInfo, err := os.Stat(store.Path)
	if err != nil {
		t.Fatal(err)
	}

	// 1. Ordinary assistant message takes incremental fast path.
	if err := store.Append(llm.Message{Role: "assistant", Content: "hello"}); err != nil {
		t.Fatal(err)
	}
	tail, ok := readIncrementalTail(store.Path, preInfo)
	if !ok || len(tail) != 1 || tail[0].Content != "hello" {
		t.Fatalf("ordinary tail = %+v ok=%v, want 1 message ok=true", tail, ok)
	}

	// 2. Unclosed tool call MUST fall back (ok == false).
	pre2, _ := os.Stat(store.Path)
	if err := store.Append(llm.Message{
		Role:      "assistant",
		ToolCalls: []llm.ToolCall{{ID: "c1", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: "{}"}}},
	}); err != nil {
		t.Fatal(err)
	}
	if _, ok := readIncrementalTail(store.Path, pre2); ok {
		t.Fatal("unclosed tool call should fall back to session.Load")
	}

	// 3. Special marker (__clear__) MUST fall back (ok == false).
	pre3, _ := os.Stat(store.Path)
	if err := store.Clear(); err != nil {
		t.Fatal(err)
	}
	if _, ok := readIncrementalTail(store.Path, pre3); ok {
		t.Fatal("__clear__ marker should fall back to session.Load")
	}

	// 4. Hydrated image cache serves repeat hydration from memory.
	a := &App{}
	msgs := []llm.Message{{Role: "user", Images: []llm.Image{{Path: "p.png", Digest: "abc", Data: "ZGF0YQ==", Bytes: 4}}}}
	a.hydrateImages(msgs)
	msgs2 := []llm.Message{{Role: "user", Images: []llm.Image{{Path: "p.png", Digest: "abc"}}}}
	a.hydrateImages(msgs2)
	if msgs2[0].Images[0].Data != "ZGF0YQ==" || msgs2[0].Images[0].Bytes != 4 {
		t.Fatalf("image cache did not hydrate: %+v", msgs2[0].Images[0])
	}
}
