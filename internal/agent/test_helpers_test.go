package agent

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"

	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

func budgetConfig(t *testing.T, _ any) *Config {
	t.Helper()
	return &Config{Exec: &tools.Executor{Root: t.TempDir()}, Tools: ToolDefs(), Mode: "auto"}
}

func delegateSSE() string {
	return toolCallSSE("delegate", tools.DelegateTool, `{"task":"find the fixture","context":""}`)
}

func savedSubtask(t *testing.T, c *Config) session.SubtaskResult {
	t.Helper()
	history, err := c.Session.Load()
	if err != nil {
		t.Fatal(err)
	}
	return subtaskReceipt(t, history)
}

type testRoundTripper func(*http.Request) (*http.Response, error)

func (f testRoundTripper) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func newInt(n int) *int { return &n }

func newBool(b bool) *bool { return &b }

func budgetCall(id, name, args string) llm.ToolCall {
	var tc llm.ToolCall
	tc.ID, tc.Type, tc.Function.Name, tc.Function.Arguments = id, "function", name, args
	return tc
}

func budgetSSE(text string, calls []llm.ToolCall, tokens *int, done bool) string {
	delta := map[string]any{"content": text}
	if len(calls) > 0 {
		var wire []map[string]any
		for i, tc := range calls {
			wire = append(wire, map[string]any{"index": i, "id": tc.ID, "type": "function", "function": map[string]any{"name": tc.Function.Name, "arguments": tc.Function.Arguments}})
		}
		delta["tool_calls"] = wire
	}
	b, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": delta}}})
	out := "data: " + string(b) + "\n\n"
	if tokens != nil {
		out += fmt.Sprintf("data: {\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":0,\"total_tokens\":%d}}\n\n", *tokens, *tokens)
	}
	if done {
		out += "data: [DONE]\n\n"
	}
	return out
}

func fakeBudgetClient(transport testRoundTripper) *llm.Client {
	return &llm.Client{BaseURL: "https://example.invalid", APIKey: "fake", Model: "fake", API: "chat", HTTP: &http.Client{Transport: transport}}
}

func budgetResponse(body string) *http.Response {
	return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body))}
}
