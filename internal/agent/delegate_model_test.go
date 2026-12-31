package agent

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"nook/internal/llm"
	"nook/internal/tools"
)

const delegateModels = `{"id":"reasoner","maxTokens":100,"input":["text"]},{"id":"reader-small","maxTokens":40,"input":["text"]},{"id":"reader-large","maxTokens":60,"input":["text"]}`

func TestDelegateModelPrecedence(t *testing.T) {
	c := prepareParent(t, "https://parent.example/v1")
	installInvestigationConfig(t, c.Exec.Root, globalConfig(providerJSON("https://parent.example/v1", "reader-small", delegateModels), ""), "")
	for requested, want := range map[string]string{"": "reader-small", "reader-large": "reader-large", "inherit": ""} {
		choice, err := c.resolveInvestigation(requested)
		if err != nil || choice.reason != "" {
			t.Fatalf("%q: choice=%+v err=%v", requested, choice, err)
		}
		got := ""
		if !choice.inherit {
			got = choice.client.Model
		}
		if got != want {
			t.Errorf("%q: model = %q, want %q", requested, got, want)
		}
	}
	// Another provider's model is not eligible.
	choice, err := c.resolveInvestigation("other-only")
	if err != nil || choice.reason != reasonModelUnavailable || !strings.Contains(choice.detail, "reader-large") {
		t.Fatalf("choice=%+v err=%v", choice, err)
	}
	c.ProviderName = ""
	if choice, err = c.resolveInvestigation("reader-large"); err != nil || choice.reason != reasonModelUnavailable {
		t.Fatalf("without a provider: choice=%+v err=%v", choice, err)
	}
}

func TestDelegateRunsRequestedModelAndCountsItsUsage(t *testing.T) {
	var ref string
	srv, calls := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		tokens := 1000
		switch i {
		case 0:
			return 200, toolCallSSE("d1", tools.DelegateTool, `{"task":"explore","context":"","model":"reader-small"}`)
		case 1:
			return 200, budgetSSE("[done] found", nil, &tokens, true)
		case 2:
			// Resume the same history on another model.
			args, _ := json.Marshal(map[string]any{"task": "review", "context": "", "model": "reader-large", "resume": ref})
			return 200, toolCallSSE("d2", tools.DelegateTool, string(args))
		case 3:
			return 200, budgetSSE("[done] reviewed", nil, &tokens, true)
		default:
			return 200, textSSE("parent done")
		}
	})
	defer srv.Close()
	c := prepareParent(t, srv.URL)
	installInvestigationConfig(t, c.Exec.Root, globalConfig(providerJSON(srv.URL, "", delegateModels), ""), "")
	c.OnEvent = func(e Event) {
		if e.Kind == EventSubtaskDone && ref == "" {
			ref = e.ToolOutputFile
		}
	}
	text, usage, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "go"}})
	if err != nil || text != "parent done" {
		t.Fatalf("text=%q err=%v", text, err)
	}
	var models []string
	for _, call := range *calls {
		models = append(models, call.model)
	}
	if got := strings.Join(models, ","); got != "reasoner,reader-small,reasoner,reader-large,reasoner" {
		t.Fatalf("models = %s", got)
	}
	if !strings.Contains((*calls)[3].body, "[done] found") {
		t.Fatal("resumed child did not receive the earlier history")
	}
	if usage.TotalTokens < 2000 {
		t.Fatalf("usage = %+v, want the two child calls counted", usage)
	}
}

func TestDelegateIneligibleModelFailsWithoutRequest(t *testing.T) {
	srv, calls := scriptedServer(t, func(i int, _ scriptedRequest) (int, string) {
		if i == 0 {
			return 200, toolCallSSE("d1", tools.DelegateTool, `{"task":"explore","context":"","model":"nope"}`)
		}
		return 200, textSSE("parent done")
	})
	defer srv.Close()
	c := prepareParent(t, srv.URL)
	installInvestigationConfig(t, c.Exec.Root, globalConfig(providerJSON(srv.URL, "", delegateModels), ""), "")
	if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "go"}}); err != nil {
		t.Fatal(err)
	}
	if len(*calls) != 2 {
		t.Fatalf("provider requests = %d, want only the parent's two", len(*calls))
	}
	if r := savedSubtask(t, c); r.Status != "failed" || r.Reason != reasonModelUnavailable {
		t.Fatalf("receipt %+v", r)
	}
}
