package app

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"nook/internal/llm"
)

func TestSetupResolvesConfigFile(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OPENAI_API_KEY", "test-key")
	root := t.TempDir()
	cfg := `{
		"defaultProvider": "discovery",
		"providers": {
			"openconsole": {"apiKey": "$OPENAI_API_KEY", "baseUrl": "https://www.openconsole.cn/v1", "api": "chat", "model": "deepseek-v4.1-flash"},
			"discovery": {"apiKey": "$OPENAI_API_KEY", "baseUrl": "https://discovery-api.intern-ai.org.cn/v1", "api": "anthropic", "model": "Agents-A1"}
		},
		"mode": "auto",
		"contextLimit": 12345,
		"tuiTheme": "terminal"
	}`
	if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()
	if a.Cfg.Client.BaseURL != "https://discovery-api.intern-ai.org.cn/v1" {
		t.Fatalf("baseURL = %q", a.Cfg.Client.BaseURL)
	}
	if a.Cfg.Client.Model != "Agents-A1" || a.Cfg.Client.API != "anthropic" {
		t.Fatalf("client = api %q model %q", a.Cfg.Client.API, a.Cfg.Client.Model)
	}
	if a.Cfg.ProviderName != "discovery" {
		t.Fatalf("provider key = %q", a.Cfg.ProviderName)
	}
	if a.Cfg.Mode != "auto" {
		t.Fatalf("mode = %q", a.Cfg.Mode)
	}
	if a.ContextLimit != 12345 {
		t.Fatalf("contextLimit = %d", a.ContextLimit)
	}
	if a.TUITheme != "terminal" {
		t.Fatalf("tuiTheme = %q", a.TUITheme)
	}
	// -provider picks another entry; env still wins over the file.
	a2, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5, Provider: "openconsole"})
	if err != nil {
		t.Fatal(err)
	}
	defer a2.Store.Close()
	if a2.Cfg.Client.Model != "deepseek-v4.1-flash" || a2.Cfg.Client.API != "chat" {
		t.Fatalf("provider openconsole = api %q model %q", a2.Cfg.Client.API, a2.Cfg.Client.Model)
	}
	if a2.Cfg.ProviderName != "openconsole" {
		t.Fatalf("provider key = %q", a2.Cfg.ProviderName)
	}
	t.Setenv("OPENAI_MODEL", "env-model")
	a3, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5})
	if err != nil {
		t.Fatal(err)
	}
	defer a3.Store.Close()
	if a3.Cfg.Client.Model != "env-model" {
		t.Fatalf("env should win over config, model = %q", a3.Cfg.Client.Model)
	}
	if _, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5, Provider: "ghost"}); err == nil {
		t.Fatal("unknown provider should fail setup")
	}
}

func TestSetupAndSwitchResolveAPIKeyForms(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OPENAI_API_KEY", "fallback-key")
	t.Setenv("NOOK_TEST_PROVIDER_KEY", "env-key")
	auth := make(chan string, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth <- r.Header.Get("Authorization")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"OK\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()
	for _, value := range []string{"literal-key", "$NOOK_TEST_PROVIDER_KEY", "${NOOK_TEST_PROVIDER_KEY}"} {
		t.Run(value, func(t *testing.T) {
			root := t.TempDir()
			raw, err := json.Marshal(map[string]any{"providers": map[string]any{
				"test":  map[string]any{"baseUrl": srv.URL, "apiKey": value, "model": "test"},
				"other": map[string]any{"baseUrl": srv.URL, "apiKey": "switch-key", "model": "other"},
			}, "defaultProvider": "test"})
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(root, ".nook.json"), raw, 0o600); err != nil {
				t.Fatal(err)
			}
			a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 1})
			if err != nil {
				t.Fatal(err)
			}
			defer a.Store.Close()
			if _, _, err := a.Cfg.Client.Chat(context.Background(), []llm.Message{{Role: "user", Content: "OK"}}, nil, nil); err != nil {
				t.Fatal(err)
			}
			want := "Bearer env-key"
			if value == "literal-key" {
				want = "Bearer literal-key"
			}
			if <-auth != want {
				t.Fatal("provider credential did not reach the authorization header")
			}
			if _, _, _, err := a.SwitchModel("other", "other"); err != nil {
				t.Fatal(err)
			}
			if a.Cfg.Client.APIKey != "switch-key" {
				t.Fatal("model switch did not resolve the literal credential")
			}
		})
	}
}

func TestSetupResolvesModelsArray(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OPENAI_API_KEY", "fallback-key")
	t.Setenv("DISC_TEST_KEY", "disc-key")
	t.Setenv("MODEL_HDR", "model-hdr")
	root := t.TempDir()
	cfg := `{
		"defaultProvider": "discovery",
		"defaultModel": "Agents-A1",
		"providers": {
			"discovery": {
				"baseUrl": "https://discovery-api.intern-ai.org.cn/v1",
				"api": "anthropic-messages",
				"apiKey": "$DISC_TEST_KEY",
				"headers": {"X-Prov": "d1"},
				"models": [
					{"id": "Agents-A1", "reasoning": true, "effort": "high", "contextWindow": 1000000, "maxTokens": 16384, "samplingParams": {"temperature": 0.7}, "headers": {"X-Model": "$MODEL_HDR"}},
					{"id": "deepseek-v4-flash-0731", "api": "openai-completions", "contextWindow": 256000, "maxTokens": 8192}
				]
			},
			"openconsole": {"apiKey": "$OPENAI_API_KEY", "baseUrl": "https://www.openconsole.cn/v1", "api": "chat", "model": "deepseek-v4.1-flash"}
		}
	}`
	if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()
	c := a.Cfg.Client
	if c.BaseURL != "https://discovery-api.intern-ai.org.cn/v1" || c.Model != "Agents-A1" || c.API != "anthropic" {
		t.Fatalf("client = base %q api %q model %q", c.BaseURL, c.API, c.Model)
	}
	if c.APIKey != "disc-key" {
		t.Fatalf("apiKey = %q, want the $DISC_TEST_KEY value", c.APIKey)
	}
	if a.ContextLimit != 1000000 || c.MaxTokens != 16384 {
		t.Fatalf("limits = ctx %d max %d", a.ContextLimit, c.MaxTokens)
	}
	if c.Headers["X-Prov"] != "d1" || c.Headers["X-Model"] != "model-hdr" {
		t.Fatalf("headers = %v", c.Headers)
	}
	if c.SamplingParams["temperature"] != 0.7 || c.Effort != "high" || a.Model.Effort != "high" {
		t.Fatalf("sampling/effort = %v / %q", c.SamplingParams, c.Effort)
	}
	if !a.Model.Reasoning || len(a.Model.Input) != 1 || a.Model.Input[0] != "text" {
		t.Fatalf("resolved model = %+v", a.Model)
	}
	a2, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5, Model: "deepseek-v4-flash-0731"})
	if err != nil {
		t.Fatal(err)
	}
	defer a2.Store.Close()
	if a2.Cfg.Client.API != "chat" || a2.ContextLimit != 256000 || a2.Cfg.Client.MaxTokens != 8192 {
		t.Fatalf("second model: api %q contextLimit %d maxTokens %d", a2.Cfg.Client.API, a2.ContextLimit, a2.Cfg.Client.MaxTokens)
	}
	a3, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5, Provider: "openconsole"})
	if err != nil {
		t.Fatal(err)
	}
	defer a3.Store.Close()
	if a3.Cfg.Client.APIKey != "fallback-key" || a3.Cfg.Client.Model != "deepseek-v4.1-flash" {
		t.Fatalf("openconsole: key %q model %q", a3.Cfg.Client.APIKey, a3.Cfg.Client.Model)
	}
	if a3.ContextLimit != 128000 || a3.Cfg.Client.MaxTokens != 16384 {
		t.Fatalf("defaults: contextLimit %d maxTokens %d", a3.ContextLimit, a3.Cfg.Client.MaxTokens)
	}
	if _, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5, Model: "ghost"}); err == nil {
		t.Fatal("unknown model should fail setup")
	}
	empty := t.TempDir()
	if _, err := Setup(Params{WorkspaceTrust: "trust", Root: empty, MaxSteps: 5}); err == nil || !strings.Contains(err.Error(), "no providers configured") {
		t.Fatalf("no-config setup err = %v, want no-providers-configured", err)
	}
}

func TestSetupEnablesProjectGuidance(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OPENAI_API_KEY", "test-key")
	root := t.TempDir()
	writeMockProvider(t, root)
	if err := os.WriteFile(filepath.Join(root, "AGENTS.md"), []byte("Project codename: ZEBRA-7.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()
	if strings.Contains(a.Cfg.System, "ZEBRA-7") || !a.Cfg.Exec.GuidanceEnabled() {
		t.Fatalf("guidance is not live: %q", a.Cfg.System)
	}
	snapshot, err := a.Cfg.Exec.Guidance.Resolve(context.Background(), "")
	if err != nil || len(snapshot.Files) != 1 || !strings.Contains(snapshot.Files[0].Prefix, "ZEBRA-7") {
		t.Fatalf("project guidance = %+v; err = %v", snapshot, err)
	}
}

func TestSetupSandbox(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OPENAI_API_KEY", "test-key")
	root := t.TempDir()
	writeMockProvider(t, root)

	sandboxBin := "bwrap"
	if runtime.GOOS == "darwin" {
		sandboxBin = "sandbox-exec"
	}

	emptyDir := t.TempDir()
	t.Setenv("PATH", emptyDir)
	if _, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5, Sandbox: true}); err == nil || !strings.Contains(err.Error(), sandboxBin) {
		t.Fatalf("sandbox without %s err = %v", sandboxBin, err)
	}

	binDir := t.TempDir()
	stub := filepath.Join(binDir, sandboxBin)
	if err := os.WriteFile(stub, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", binDir)
	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5, Sandbox: true})
	if err != nil {
		t.Fatal(err)
	}
	if !a.Cfg.Exec.Sandbox || a.Cfg.Exec.BwrapPath != stub {
		t.Fatalf("sandbox not enabled: %+v", a.Cfg.Exec)
	}
	a.Store.Close()

	cfg := `{"providers": {"mock": {"apiKey": "$OPENAI_API_KEY", "baseUrl": "http://127.0.0.1:1", "api": "chat", "model": "mock"}}, "sandbox": true}`
	if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	a, err = Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5})
	if err != nil {
		t.Fatal(err)
	}
	if !a.Cfg.Exec.Sandbox {
		t.Fatal("config sandbox:true did not enable the sandbox")
	}
	a.Store.Close()

	cfg = `{"providers": {"mock": {"apiKey": "$OPENAI_API_KEY", "baseUrl": "http://127.0.0.1:1", "api": "chat", "model": "mock"}}}`
	if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("NOOK_SANDBOX", "1")
	a, err = Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5})
	if err != nil {
		t.Fatal(err)
	}
	if !a.Cfg.Exec.Sandbox {
		t.Fatal("NOOK_SANDBOX=1 did not enable the sandbox")
	}
	a.Store.Close()
}

func TestSetupAndSwitchModelPromptCacheConfig(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("OPENAI_API_KEY", "test-key")
	t.Setenv("OPENAI_BASE_URL", "")
	t.Setenv("OPENAI_MODEL", "")
	t.Setenv("OPENAI_API_MODE", "")

	root1 := t.TempDir()
	cfg1 := `{
		"defaultProvider": "anthropic",
		"defaultModel": "claude-inherit",
		"promptCacheRetention": "24h",
		"disablePromptCache": true,
		"providers": {
			"anthropic": {
				"baseUrl": "https://api.example.com/v1",
				"api": "anthropic-messages",
				"apiKey": "$OPENAI_API_KEY",
				"promptCacheRetention": "1h",
				"disablePromptCache": true,
				"models": [
					{"id": "claude-inherit"},
					{"id": "claude-enabled", "disablePromptCache": false},
					{"id": "claude-5m", "promptCacheRetention": "5m", "disablePromptCache": false}
				]
			},
			"openai": {
				"baseUrl": "https://api.example.com/v1",
				"api": "openai-responses",
				"apiKey": "$OPENAI_API_KEY",
				"models": [
					{"id": "gpt-from-file"},
					{"id": "gpt-mem", "promptCacheRetention": "in_memory", "disablePromptCache": false}
				]
			}
		}
	}`
	if err := os.WriteFile(filepath.Join(root1, ".nook.json"), []byte(cfg1), 0o600); err != nil {
		t.Fatal(err)
	}
	a1, err := Setup(Params{WorkspaceTrust: "trust", Root: root1, MaxSteps: 5})
	if err != nil {
		t.Fatalf("Setup(root1): %v", err)
	}
	defer a1.Store.Close()

	assertClientCache := func(step string, c *llm.Client, wantRet string, wantDisable bool) {
		t.Helper()
		if c.PromptCacheRetention != wantRet || c.DisablePromptCache != wantDisable {
			t.Fatalf("%s: client prompt cache = (retention=%q, disable=%v), want (retention=%q, disable=%v)",
				step, c.PromptCacheRetention, c.DisablePromptCache, wantRet, wantDisable)
		}
	}

	assertClientCache("Setup default anthropic/claude-inherit", a1.Cfg.Client, "1h", true)

	if _, _, _, err := a1.SwitchModel("anthropic", "claude-enabled"); err != nil {
		t.Fatalf("SwitchModel(claude-enabled): %v", err)
	}
	assertClientCache("SwitchModel anthropic/claude-enabled", a1.Cfg.Client, "1h", false)

	if _, _, _, err := a1.SwitchModel("anthropic", "claude-5m"); err != nil {
		t.Fatalf("SwitchModel(claude-5m): %v", err)
	}
	assertClientCache("SwitchModel anthropic/claude-5m", a1.Cfg.Client, "5m", false)

	if _, _, _, err := a1.SwitchModel("openai", "gpt-from-file"); err != nil {
		t.Fatalf("SwitchModel(gpt-from-file): %v", err)
	}
	assertClientCache("SwitchModel openai/gpt-from-file", a1.Cfg.Client, "24h", true)

	if _, _, _, err := a1.SwitchModel("openai", "gpt-mem"); err != nil {
		t.Fatalf("SwitchModel(gpt-mem): %v", err)
	}
	assertClientCache("SwitchModel openai/gpt-mem", a1.Cfg.Client, "in_memory", false)

	root2 := t.TempDir()
	cfg2 := `{
		"defaultProvider": "p",
		"defaultModel": "custom",
		"providers": {
			"p": {
				"baseUrl": "https://api.example.com/v1",
				"api": "anthropic",
				"apiKey": "$OPENAI_API_KEY",
				"models": [
					{"id": "custom", "promptCacheRetention": "1h", "disablePromptCache": true},
					{"id": "plain"}
				]
			}
		}
	}`
	if err := os.WriteFile(filepath.Join(root2, ".nook.json"), []byte(cfg2), 0o600); err != nil {
		t.Fatal(err)
	}
	a2, err := Setup(Params{WorkspaceTrust: "trust", Root: root2, MaxSteps: 5})
	if err != nil {
		t.Fatalf("Setup(root2): %v", err)
	}
	defer a2.Store.Close()
	assertClientCache("Setup p/custom", a2.Cfg.Client, "1h", true)

	if _, _, _, err := a2.SwitchModel("p", "plain"); err != nil {
		t.Fatalf("SwitchModel(plain): %v", err)
	}
	assertClientCache("SwitchModel p/plain clears prior model cache settings", a2.Cfg.Client, "", false)

	root3 := t.TempDir()
	cfg3 := `{
		"defaultProvider": "p",
		"providers": {
			"p": {
				"baseUrl": "https://api.example.com/v1",
				"api": "responses",
				"apiKey": "$OPENAI_API_KEY",
				"model": "m",
				"promptCacheRetention": "7d"
			}
		}
	}`
	if err := os.WriteFile(filepath.Join(root3, ".nook.json"), []byte(cfg3), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Setup(Params{WorkspaceTrust: "trust", Root: root3, MaxSteps: 5}); err == nil || !strings.Contains(err.Error(), "promptCacheRetention") {
		t.Fatalf("Setup(invalid retention) = %v, want promptCacheRetention validation error", err)
	}
}

func TestSetupAutoDefersMCPToolsByDefault(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OPENAI_API_KEY", "test-key")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			ID     json.RawMessage `json:"id"`
			Method string          `json:"method"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if len(req.ID) == 0 || string(req.ID) == "null" {
			w.WriteHeader(http.StatusAccepted)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		enc := json.NewEncoder(w)
		switch req.Method {
		case "initialize":
			_ = enc.Encode(map[string]any{
				"jsonrpc": "2.0", "id": req.ID,
				"result": map[string]any{
					"protocolVersion": "2024-11-05",
					"serverInfo":      map[string]any{"name": "mock", "version": "1.0"},
					"capabilities":    map[string]any{"tools": map[string]any{}},
				},
			})
		case "tools/list":
			_ = enc.Encode(map[string]any{
				"jsonrpc": "2.0", "id": req.ID,
				"result": map[string]any{
					"tools": []map[string]any{{
						"name": "ping", "description": "Ping tool",
						"inputSchema": map[string]any{"type": "object", "properties": map[string]any{}},
					}},
				},
			})
		}
	}))
	defer srv.Close()

	// Default (deferredTools unset): MCP tools auto-defer to avoid schema bloat.
	root1 := t.TempDir()
	cfg1 := fmt.Sprintf(`{
		"defaultProvider": "p",
		"providers": {"p": {"baseUrl": "https://api.example.com/v1", "api": "chat", "apiKey": "$OPENAI_API_KEY", "model": "m"}},
		"mcpServers": {"demo": {"url": %q}}
	}`, srv.URL)
	if err := os.WriteFile(filepath.Join(root1, ".nook.json"), []byte(cfg1), 0o600); err != nil {
		t.Fatal(err)
	}
	a1, err := Setup(Params{WorkspaceTrust: "trust", Root: root1, MaxSteps: 5})
	if err != nil {
		t.Fatalf("Setup(default mcp): %v", err)
	}
	defer a1.Close()
	defer a1.Store.Close()
	if len(a1.Cfg.DeferredTools) == 0 {
		t.Fatal("expected MCP tools to auto-enable deferred loading by default")
	}
	hasDeferredMCP := false
	for _, d := range a1.Cfg.DeferredTools {
		if d.Function.Name == "mcp__demo__ping" {
			hasDeferredMCP = true
		}
	}
	if !hasDeferredMCP {
		t.Fatal("expected mcp__demo__ping in DeferredTools")
	}

	// Explicit deferredTools=false keeps MCP tools eager.
	root2 := t.TempDir()
	cfg2 := fmt.Sprintf(`{
		"defaultProvider": "p",
		"providers": {"p": {"baseUrl": "https://api.example.com/v1", "api": "chat", "apiKey": "$OPENAI_API_KEY", "model": "m"}},
		"deferredTools": false,
		"mcpServers": {"demo": {"url": %q}}
	}`, srv.URL)
	if err := os.WriteFile(filepath.Join(root2, ".nook.json"), []byte(cfg2), 0o600); err != nil {
		t.Fatal(err)
	}
	a2, err := Setup(Params{WorkspaceTrust: "trust", Root: root2, MaxSteps: 5})
	if err != nil {
		t.Fatalf("Setup(deferredTools=false): %v", err)
	}
	defer a2.Close()
	defer a2.Store.Close()
	if len(a2.Cfg.DeferredTools) != 0 {
		t.Fatalf("expected DeferredTools empty when explicitly disabled, got %d", len(a2.Cfg.DeferredTools))
	}
}
