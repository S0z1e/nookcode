package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"nook/internal/approvalmode"
	"nook/internal/config"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

const (
	anthropicFinding = `data: {"type":"message_start","message":{"usage":{"input_tokens":20,"cache_creation_input_tokens":0,"cache_read_input_tokens":0}}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"finding"}}

data: {"type":"content_block_stop","index":0}

data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}

data: {"type":"message_stop"}

`
	invParentModelJSON     = `{"id":"reasoner","maxTokens":100,"input":["text"],"cost":{"input":1,"output":10,"cacheRead":1,"cacheWrite":1}}`
	invChildModelJSON      = `{"id":"reader-small","maxTokens":40,"input":["text"],"cost":{"input":2,"output":4,"cacheRead":2,"cacheWrite":2}}`
	invModelsPairJSON      = invParentModelJSON + "," + invChildModelJSON
	invParentZeroCacheJSON = `{"id":"reasoner","maxTokens":100,"input":["text"],"cost":{"input":1,"output":10,"cacheRead":0,"cacheWrite":0}}`
	invChildZeroCacheJSON  = `{"id":"reader-small","maxTokens":40,"input":["text"],"cost":{"input":2,"output":4,"cacheRead":0,"cacheWrite":0}}`
	invZeroCachePairJSON   = invParentZeroCacheJSON + "," + invChildZeroCacheJSON
)

func clearPriceEnv(t *testing.T) {
	t.Helper()
	for _, key := range []string{
		"OPENAI_BASE_URL", "OPENAI_CONTEXT_LIMIT", "ANTHROPIC_MAX_TOKENS", "OPENAI_API_KEY",
		"OPENAI_PRICE_INPUT_PER_MTOK", "OPENAI_PRICE_OUTPUT_PER_MTOK", "OPENAI_PRICE_CACHED_PER_MTOK",
		"OPENAI_PRICE_CACHE_WRITE_PER_MTOK", "OPENAI_PRICE_PEAK_INPUT_PER_MTOK", "OPENAI_PRICE_PEAK_OUTPUT_PER_MTOK",
		"OPENAI_PRICE_PEAK_CACHED_PER_MTOK", "OPENAI_PRICE_SOURCE",
	} {
		t.Setenv(key, "")
	}
}

func installInvestigationConfig(t *testing.T, root, global, project string) {
	t.Helper()
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(home, ".nook")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(global), 0o600); err != nil {
		t.Fatal(err)
	}
	if project != "" {
		if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(project), 0o600); err != nil {
			t.Fatal(err)
		}
	}
}

func providerJSON(base, investigation, models string) string {
	extra := ""
	if investigation != "" {
		extra = fmt.Sprintf(`,"investigationModel":%q`, investigation)
	}
	return fmt.Sprintf(`{"baseUrl":%q,"api":"chat","apiKey":"test-key"%s,"models":[%s]}`, base, extra, models)
}

func globalConfig(active, other string) string {
	if other == "" {
		other = `{"baseUrl":"https://other.example/v1","api":"chat","apiKey":"other-key","models":[{"id":"reader-small"}]}`
	}
	return fmt.Sprintf(`{"defaultProvider":"active","providers":{"active":%s,"other":%s}}`, active, other)
}

type scriptedRequest struct {
	ctx                     context.Context
	path, body, model, auth string
}

func scriptedServer(t *testing.T, reply func(i int, req scriptedRequest) (int, string)) (*httptest.Server, *[]scriptedRequest) {
	t.Helper()
	var mu sync.Mutex
	calls := []scriptedRequest{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		data, err := io.ReadAll(r.Body)
		if err != nil {
			t.Error(err)
			return
		}
		var payload struct {
			Model string `json:"model"`
		}
		_ = json.Unmarshal(data, &payload)
		req := scriptedRequest{ctx: r.Context(), path: r.URL.Path, body: string(data), model: payload.Model, auth: r.Header.Get("Authorization")}
		mu.Lock()
		i := len(calls)
		calls = append(calls, req)
		mu.Unlock()
		status, body := reply(i, req)
		if status == 0 {
			status = http.StatusOK
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(status)
		fmt.Fprint(w, body)
	}))
	t.Cleanup(srv.Close)
	return srv, &calls
}

func prepareParent(t *testing.T, base string) *Config {
	t.Helper()
	c := subtaskConfig(t)
	clearPriceEnv(t)
	c.ProviderName = "active"
	c.Exec.ImageInput = true
	c.Client = &llm.Client{API: "chat", APIKey: "parent-key", Provider: "active", Model: "reasoner", BaseURL: base, MaxTokens: 100}
	return c
}

func prepareGitApproveForMeParent(t *testing.T, base, branch string) *Config {
	t.Helper()
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}
	c := &Config{Exec: &tools.Executor{Root: t.TempDir()}, Tools: ToolDefs(), Mode: approvalmode.ApproveForMe}
	if out, err := exec.Command("git", "-C", c.Exec.Root, "init", "-b", branch).CombinedOutput(); err != nil {
		t.Fatalf("git init: %v (%s)", err, out)
	}
	openSubtaskTestSession(t, c)
	clearPriceEnv(t)
	c.ProviderName = "active"
	c.Exec.ImageInput = true
	c.Client = &llm.Client{API: "chat", APIKey: "parent-key", Provider: "active", Model: "reasoner", BaseURL: base, MaxTokens: 100}
	return c
}

func savedBackgroundSubtask(t *testing.T, c *Config) session.SubtaskResult {
	t.Helper()
	history, err := c.Session.Load()
	if err != nil {
		t.Fatal(err)
	}
	var receipt session.SubtaskResult
	var n int
	for _, m := range history {
		if m.Kind != session.SubtaskResultKind {
			continue
		}
		if err := json.Unmarshal([]byte(m.Content), &receipt); err != nil {
			t.Fatal(err)
		}
		n++
	}
	if n != 1 {
		t.Fatalf("receipts=%d %+v", n, receipt)
	}
	return receipt
}

func assertReceiptSurvivesReopen(t *testing.T, c *Config, want session.SubtaskResult, calls *[]scriptedRequest) {
	t.Helper()
	before := len(*calls)
	if err := c.Session.Close(); err != nil {
		t.Fatal(err)
	}
	reopened, err := session.Open(c.Session.ID, session.OpenOptions{Existing: true, Workspace: c.Exec.Root})
	if err != nil {
		t.Fatal(err)
	}
	defer reopened.Close()
	history, err := reopened.Load()
	if err != nil {
		t.Fatal(err)
	}
	if restored := subtaskReceipt(t, history); restored.Text() != want.Text() || len(*calls) != before {
		t.Fatalf("reopen dispatched or changed the receipt: %+v calls=%d", restored, len(*calls))
	}
}

func TestDelegateSchemaHasNoModelArgument(t *testing.T) {
	var schema string
	for _, def := range ToolDefs() {
		if def.Function.Name == tools.DelegateTool {
			schema = string(def.Function.Parameters)
		}
	}
	if schema == "" || strings.Contains(schema, `"model"`) || !strings.Contains(schema, `"additionalProperties":false`) {
		t.Fatalf("delegate schema = %s", schema)
	}
	c := &Config{Tools: ToolDefs()}
	if err := c.validateArgs(tools.DelegateTool, `{"task":"trace","context":"","model":"reader-small"}`); err == nil {
		t.Fatal("accepted a model argument")
	}
}

func TestInvestigationModelRoutesSelectedChild(t *testing.T) {
	const childModel = `{"id":"reader-small","api":"anthropic-messages","maxTokens":40,"contextWindow":4096,"input":["text"],"cost":{"input":2,"output":4,"cacheRead":0,"cacheWrite":1}}`
	const parentModel = `{"id":"reasoner","maxTokens":100,"contextWindow":8000,"input":["text","image"],"cost":{"input":1,"output":10,"cacheRead":0,"cacheWrite":0}}`
	srv, calls := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("delegate", tools.DelegateTool, `{"task":"find the fixture","context":"cli flag"}`)
		case 1:
			if req.model != "reader-small" || !strings.Contains(req.path, "/messages") || !strings.Contains(req.body, `"max_tokens":40`) {
				t.Errorf("child request path=%s model=%s", req.path, req.model)
			}
			if strings.Contains(req.body, `"name":"delegate"`) || strings.Contains(req.body, `"name":"bash"`) || !strings.Contains(req.body, `"name":"read"`) {
				t.Errorf("child tools = %s", req.body)
			}
			return 200, anthropicFinding
		default:
			if req.model != "reasoner" || !strings.Contains(req.path, "/chat/completions") || !strings.Contains(req.body, `"max_tokens":100`) || !strings.Contains(req.body, "finding") {
				t.Errorf("parent follow-up model=%s path=%s", req.model, req.path)
			}
			return 200, textSSE("parent done")
		}
	})
	c := prepareParent(t, srv.URL)
	parentClient := c.Client
	installInvestigationConfig(t, c.Exec.Root, globalConfig(providerJSON(srv.URL, "reader-small", parentModel+","+childModel), ""), "")
	choice, err := c.resolveInvestigation()
	if err != nil || choice.inherit || choice.client.Model != "reader-small" || choice.client.API != "anthropic" || choice.client.MaxTokens != 40 ||
		choice.contextLimit != 4096 || choice.imageInput || choice.client == parentClient {
		t.Fatalf("choice=%+v client=%+v err=%v", choice, choice.client, err)
	}
	if parentClient.Model != "reasoner" || parentClient.API != "chat" || parentClient.MaxTokens != 100 || parentClient.BaseURL != srv.URL {
		t.Fatalf("parent client changed: %+v", parentClient)
	}
	text, _, err := c.Run(t.Context(), []llm.Message{{Role: "user", Content: "Delegate tracing where the CLI parses -max-steps"}})
	if err != nil || text != "parent done" || len(*calls) != 3 || (*calls)[0].model != "reasoner" || (*calls)[1].model != "reader-small" || (*calls)[2].model != "reasoner" {
		t.Fatalf("text=%q calls=%d err=%v", text, len(*calls), err)
	}
	if c.Client != parentClient || c.Exec.ImageInput != true {
		t.Fatal("parent client or image support changed")
	}
	if r := savedSubtask(t, c); r.Status != "completed" || !strings.Contains(r.Result, "finding") {
		t.Fatalf("receipt %+v", r)
	}
}

func TestInvestigationModelInheritsParentAndOriginalSchema(t *testing.T) {
	const models = `{"id":"reasoner","maxTokens":100,"input":["text"]},{"id":"reader-small","maxTokens":40,"input":["text"]}`
	srv, calls := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, delegateSSE()
		case 1:
			if req.model != "reasoner" || !strings.Contains(req.body, "read-only investigation") || strings.Contains(req.body, `"name":"delegate"`) || !strings.Contains(req.body, `"name":"read"`) {
				t.Errorf("inherited child model=%s", req.model)
			}
			return 200, textSSE("finding")
		default:
			return 200, textSSE("parent done")
		}
	})
	c := prepareParent(t, srv.URL)
	installInvestigationConfig(t, c.Exec.Root, globalConfig(providerJSON(srv.URL, "", models), ""), "")
	text, _, err := c.Run(t.Context(), []llm.Message{{Role: "user", Content: "investigate"}})
	if err != nil || text != "parent done" || len(*calls) != 3 {
		t.Fatalf("text=%q calls=%d err=%v", text, len(*calls), err)
	}
	for _, call := range *calls {
		if call.model != "reasoner" {
			t.Fatalf("request used %s", call.model)
		}
	}
}

func TestInvestigationModelStaysOnParentProvider(t *testing.T) {
	const betaChild = `{"id":"beta-reader","maxTokens":40,"input":["text"],"cost":{"input":3,"output":4,"cacheRead":3,"cacheWrite":3}}`
	srv, calls := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		if strings.Contains(req.body, "read-only investigation") {
			if req.model != "reader-small" || req.auth != "Bearer alpha-key" {
				t.Errorf("child model=%s auth=%s", req.model, req.auth)
			}
			return 200, textSSE("finding")
		}
		if i == 0 {
			return 200, delegateSSE()
		}
		return 200, textSSE("parent done")
	})
	c := prepareParent(t, srv.URL)
	c.ProviderName = "alpha"
	c.Client.Provider = "alpha"
	cfg := fmt.Sprintf(`{"defaultProvider":"beta","providers":{"alpha":%s,"beta":%s}}`,
		fmt.Sprintf(`{"baseUrl":%q,"api":"chat","apiKey":"alpha-key","investigationModel":"reader-small","models":[%s]}`, srv.URL, invModelsPairJSON),
		fmt.Sprintf(`{"baseUrl":%q,"api":"chat","apiKey":"beta-key","investigationModel":"beta-reader","models":[%s,%s]}`, srv.URL, invParentModelJSON, betaChild))
	installInvestigationConfig(t, c.Exec.Root, cfg, "")
	text, _, err := c.Run(t.Context(), []llm.Message{{Role: "user", Content: "investigate"}})
	if err != nil || text != "parent done" || len(*calls) != 3 {
		t.Fatalf("text=%q calls=%d err=%v", text, len(*calls), err)
	}
	if (*calls)[0].auth != "Bearer parent-key" || (*calls)[0].model != "reasoner" || (*calls)[1].model != "reader-small" || (*calls)[2].model != "reasoner" {
		t.Fatalf("requests=%+v", *calls)
	}
	for _, call := range *calls {
		if call.model == "beta-reader" || call.auth == "Bearer beta-key" {
			t.Fatalf("crossed onto the new default: %+v", call)
		}
	}
}

func TestInvestigationModelLeavesBackgroundOnParent(t *testing.T) {
	for _, tc := range []struct {
		name, models, investigation string
	}{
		{name: "configured model", models: invModelsPairJSON, investigation: "reader-small"},
		{name: "unknown model", models: invParentModelJSON, investigation: "missing-model"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv, calls := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
				if strings.Contains(req.body, "read-only investigation") {
					return 200, textSSE("finding")
				}
				if strings.Contains(req.body, reasonModelUnavailable) || strings.Contains(req.body, "finding") {
					return 200, textSSE("parent done")
				}
				if strings.Contains(req.body, `"role":"tool"`) {
					return 200, textSSE("waiting")
				}
				return 200, toolCallSSE("delegate", tools.DelegateTool, `{"task":"find the fixture","context":"","background":true}`)
			})
			c := prepareParent(t, srv.URL)
			installInvestigationConfig(t, c.Exec.Root, globalConfig(providerJSON(srv.URL, tc.investigation, tc.models), ""), "")
			text, _, err := c.Run(t.Context(), []llm.Message{{Role: "user", Content: "investigate"}})
			if err != nil || text != "parent done" {
				t.Fatalf("text=%q calls=%d err=%v", text, len(*calls), err)
			}
			var child int
			for _, call := range *calls {
				if call.model == "reader-small" || call.model == "missing-model" {
					t.Fatalf("background contacted %s", call.model)
				}
				if strings.Contains(call.body, "read-only investigation") {
					child++
					if call.model != "reasoner" {
						t.Fatalf("background model = %s", call.model)
					}
				}
			}
			if child != 1 {
				t.Fatalf("child requests=%d calls=%d", child, len(*calls))
			}
			if receipt := savedBackgroundSubtask(t, c); receipt.Status != "completed" || !strings.Contains(receipt.Result, "finding") {
				t.Fatalf("receipt %+v", receipt)
			}
		})
	}
}

func TestInvestigationModelShorthandKeepsParent(t *testing.T) {
	srv, calls := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		if strings.Contains(req.body, "read-only investigation") {
			if req.model != "reasoner" || req.auth != "Bearer parent-key" {
				t.Errorf("shorthand child model=%s auth=%s", req.model, req.auth)
			}
			return 200, textSSE("finding")
		}
		if i == 0 {
			return 200, delegateSSE()
		}
		return 200, textSSE("parent done")
	})
	c := prepareParent(t, srv.URL)
	c.ProviderName = ""
	cfg := fmt.Sprintf(`{"defaultProvider":"beta","providers":{"beta":{"baseUrl":%q,"api":"chat","apiKey":"beta-key","investigationModel":"reader-small","models":[%s]}}}`, srv.URL, invModelsPairJSON)
	installInvestigationConfig(t, c.Exec.Root, cfg, "")
	text, _, err := c.Run(t.Context(), []llm.Message{{Role: "user", Content: "investigate"}})
	if err != nil || text != "parent done" || len(*calls) != 3 || (*calls)[1].model != "reasoner" {
		t.Fatalf("text=%q calls=%d err=%v", text, len(*calls), err)
	}
	for _, call := range *calls {
		if call.model == "reader-small" || call.auth == "Bearer beta-key" {
			t.Fatalf("shorthand followed a later provider: %+v", call)
		}
	}
}

func TestInvestigationLimitsTreatDeclarationAsCeiling(t *testing.T) {
	declaredMax, declaredWindow := 311, 2048
	mdl := config.Model{MaxTokens: &declaredMax, ContextWindow: &declaredWindow}
	cfgMax, cfgWindow := 4096, 8192
	cfg := &config.File{AnthropicMaxTokens: &cfgMax, ContextLimit: &cfgWindow}
	t.Setenv("ANTHROPIC_MAX_TOKENS", "")
	t.Setenv("OPENAI_CONTEXT_LIMIT", "")
	if outputLimit(mdl, cfg) != 311 || contextLimit(mdl, cfg) != 2048 {
		t.Fatalf("config raised the declaration: output=%d context=%d", outputLimit(mdl, cfg), contextLimit(mdl, cfg))
	}
	t.Setenv("ANTHROPIC_MAX_TOKENS", "4096")
	t.Setenv("OPENAI_CONTEXT_LIMIT", "8192")
	if outputLimit(mdl, cfg) != 311 || contextLimit(mdl, cfg) != 2048 {
		t.Fatalf("env raised the declaration: output=%d context=%d", outputLimit(mdl, cfg), contextLimit(mdl, cfg))
	}
	t.Setenv("ANTHROPIC_MAX_TOKENS", "100")
	t.Setenv("OPENAI_CONTEXT_LIMIT", "512")
	if outputLimit(mdl, cfg) != 100 || contextLimit(mdl, cfg) != 512 {
		t.Fatalf("lower request was discarded: output=%d context=%d", outputLimit(mdl, cfg), contextLimit(mdl, cfg))
	}
	t.Setenv("ANTHROPIC_MAX_TOKENS", "4096")
	t.Setenv("OPENAI_CONTEXT_LIMIT", "8192")
	if outputLimit(config.Model{}, cfg) != 4096 || contextLimit(config.Model{}, cfg) != 8192 {
		t.Fatalf("undeclared model ignored env: output=%d context=%d", outputLimit(config.Model{}, cfg), contextLimit(config.Model{}, cfg))
	}
	for _, raw := range []string{"0", "nope"} {
		t.Setenv("OPENAI_CONTEXT_LIMIT", raw)
		if contextLimit(config.Model{}, cfg) != 8192 {
			t.Fatalf("OPENAI_CONTEXT_LIMIT=%q skipped config: %d", raw, contextLimit(config.Model{}, cfg))
		}
		if contextLimit(mdl, cfg) != 2048 {
			t.Fatalf("OPENAI_CONTEXT_LIMIT=%q raised the declaration: %d", raw, contextLimit(mdl, cfg))
		}
	}
}

func TestInvestigationModelRequestHonorsDeclaredOutputCeiling(t *testing.T) {
	const models = invParentModelJSON + `,{"id":"reader-small","maxTokens":311,"contextWindow":2048,"input":["text"],"cost":{"input":2,"output":4,"cacheRead":2,"cacheWrite":2}}`
	srv, calls := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		if strings.Contains(req.body, "read-only investigation") {
			if !strings.Contains(req.body, `"max_tokens":311`) || strings.Contains(req.body, `"max_tokens":4096`) {
				t.Errorf("child output limit = %s", req.body)
			}
			return 200, textSSE("finding")
		}
		if strings.Contains(req.body, "finding") {
			return 200, textSSE("parent done")
		}
		return 200, delegateSSE()
	})
	c := prepareParent(t, srv.URL)
	t.Setenv("ANTHROPIC_MAX_TOKENS", "4096")
	t.Setenv("OPENAI_CONTEXT_LIMIT", "8192")
	installInvestigationConfig(t, c.Exec.Root, globalConfig(providerJSON(srv.URL, "reader-small", models), ""), "")
	text, _, err := c.Run(t.Context(), []llm.Message{{Role: "user", Content: "investigate"}})
	if err != nil || text != "parent done" || len(*calls) != 3 {
		t.Fatalf("text=%q calls=%d err=%v", text, len(*calls), err)
	}
}
