package agent

import (
	"context"
	"net/http"
	"strings"
	"testing"

	"nook/internal/approvalmode"
	"nook/internal/llm"
	"nook/internal/plugins"
	"nook/internal/tools"
)

func TestBackgroundLimitConfig(t *testing.T) {
	if got := (&Config{}).backgroundLimit(); got != 2 {
		t.Fatalf("default backgroundLimit = %d, want 2", got)
	}
	if got := (&Config{MaxBackgroundSubtasks: 7}).backgroundLimit(); got != 7 {
		t.Fatalf("configured backgroundLimit = %d, want 7", got)
	}
}

func TestSubtaskMaxDepthToolVisibilityAndProfileBounds(t *testing.T) {
	c := subtaskConfig(t)
	c.Tools = ToolDefs()
	c.Client = testChildClient()

	for _, tc := range []struct {
		maxDepth       int
		wantChildDel   bool
		wantGrandChild bool
	}{
		{0, false, false}, // default 1
		{1, false, false},
		{2, true, false},
		{3, true, true},
	} {
		c.SubtaskMaxDepth = tc.maxDepth
		c.SubtaskDepth = 0
		spec, err := c.investigationSpec(c.Session, llm.ToolInvocation{}, nil, approvalIntent{}, nil, delegateProfileExplore, plugins.InvestigationHooks{}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if got := toolOffered(spec.Tools, tools.DelegateTool); got != tc.wantChildDel {
			t.Fatalf("maxDepth=%d child delegate tool = %v, want %v", tc.maxDepth, got, tc.wantChildDel)
		}

		// Simulate the child worker's Config and its own subtask spec.
		child := &Config{
			Client:          c.Client,
			Exec:            c.Exec,
			Session:         c.Session,
			Tools:           spec.Tools,
			SubtaskDepth:    spec.SubtaskDepth,
			SubtaskMaxDepth: spec.SubtaskMaxDepth,
			SubtaskWritable: spec.Writable,
			ContextLimit:    spec.ContextLimit,
		}
		gSpec, err := child.investigationSpec(c.Session, llm.ToolInvocation{}, nil, approvalIntent{}, nil, delegateProfileExplore, plugins.InvestigationHooks{}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if got := toolOffered(gSpec.Tools, tools.DelegateTool); got != tc.wantGrandChild {
			t.Fatalf("maxDepth=%d grandchild delegate tool = %v, want %v", tc.maxDepth, got, tc.wantGrandChild)
		}
	}

	// Profile whitelists stay non-writable even with delegate enabled.
	for _, profile := range []string{delegateProfileExplore, delegateProfileReviewer} {
		defs, _, _ := subtaskToolsAndPrompt(profile, false, ToolDefs(), true, true)
		if !toolOffered(defs, tools.DelegateTool) {
			t.Fatalf("profile %s: expected delegate tool", profile)
		}
		for _, forbidden := range []string{"write", "edit", "apply_patch", "bash"} {
			if toolOffered(defs, forbidden) {
				t.Fatalf("read-only profile %s gained %s", profile, forbidden)
			}
		}
	}
}

func testChildClient() *llm.Client {
	return &llm.Client{API: "chat", APIKey: "k", Model: "m", BaseURL: "http://127.0.0.1:1", MaxTokens: 64}
}

func TestDelegateDepthAndReadOnlyGuards(t *testing.T) {
	c := subtaskConfig(t)
	c.Tools = ToolDefs()
	c.SubtaskMaxDepth = 1
	c.SubtaskDepth = 1 // child of a depth-1 limit: remaining depth 0
	if _, _, _, _, err := c.delegate(context.Background(), llm.ToolInvocation{}, `{"task":"x","context":"y"}`, approvalIntent{}, nil); err == nil || !strings.Contains(err.Error(), "subtask") {
		t.Fatalf("expected depth-exhausted error, got %v", err)
	}

	c.SubtaskMaxDepth = 3
	c.SubtaskWritable = false
	if _, _, _, _, err := c.delegate(context.Background(), llm.ToolInvocation{}, `{"task":"x","context":"y","writable":true}`, approvalIntent{}, nil); err == nil || !strings.Contains(err.Error(), "read-only") {
		t.Fatalf("expected read-only subtask writable denial, got %v", err)
	}
}

func TestNestedDelegateDepthTwoEndToEnd(t *testing.T) {
	dir := t.TempDir()
	c := &Config{Exec: &tools.Executor{Root: dir}, Tools: ToolDefs(), Mode: approvalmode.Auto, SubtaskMaxDepth: 2}
	openSubtaskTestSession(t, c)

	var bodies []string
	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		bodies = append(bodies, req.body)
		switch i {
		case 0:
			return 200, toolCallSSE("del-child", tools.DelegateTool, `{"task":"delegate inner work","context":"","profile":"explore"}`)
		case 1:
			// Child spawns a grandchild.
			return 200, toolCallSSE("del-grand", tools.DelegateTool, `{"task":"inner work","context":"","profile":"explore"}`)
		case 2:
			// Grandchild replies directly.
			return 200, textSSE("grandchild answer")
		case 3:
			// Child answers root after receiving grandchild report.
			return 200, textSSE("child summary with grandchild answer")
		case 4:
			return 200, textSSE("root final answer")
		default:
			t.Errorf("unexpected LLM request %d: %s", i, req.body)
			return 500, "{}"
		}
	})
	defer srv.Close()
	rt := &countingRoundTripper{next: http.DefaultTransport}
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128, HTTP: &http.Client{Transport: rt}}

	ans, usage, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "start"}})
	if err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if ans != "root final answer" {
		t.Fatalf("answer = %q, want root final answer", ans)
	}
	if len(bodies) != 5 {
		t.Fatalf("expected 5 LLM requests, got %d", len(bodies))
	}
	if hits := rt.hits.Load(); hits != 5 {
		t.Fatalf("root custom transport saw %d requests, want 5 (grandchild must relay through the supervisor, not dial directly)", hits)
	}
	if usage.PromptTokens != 80 || usage.CompletionTokens != 19 || usage.TotalTokens != 99 {
		t.Fatalf("aggregated usage = %+v, want prompt=80 completion=19 total=99 with no double counting", usage)
	}
	if !strings.Contains(bodies[1], `"name":"delegate"`) {
		t.Fatalf("child request should offer delegate tool: %s", bodies[1])
	}
	if strings.Contains(bodies[2], `"name":"delegate"`) {
		t.Fatalf("grandchild at max depth must NOT offer delegate tool: %s", bodies[2])
	}
	if strings.Contains(bodies[2], `"name":"write"`) || strings.Contains(bodies[2], `"name":"bash"`) {
		t.Fatalf("explore grandchild must stay read-only: %s", bodies[2])
	}
	if !strings.Contains(bodies[3], "grandchild answer") {
		t.Fatalf("child did not receive grandchild result: %s", bodies[3])
	}
	if !strings.Contains(bodies[4], "child summary") {
		t.Fatalf("root did not receive child result: %s", bodies[4])
	}
}
