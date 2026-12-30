package agent

import (
	"context"
	"encoding/json"
	"strings"
	"sync"
	"testing"

	"nook/internal/approvalmode"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

func TestDelegateResumeCarriesPriorHistory(t *testing.T) {
	dir := t.TempDir()
	c := &Config{Exec: &tools.Executor{Root: dir}, Tools: ToolDefs(), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)

	var firstTranscript string
	var secondChildBody string
	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("del-1", tools.DelegateTool, `{"task":"initial lookup","context":"ctx-1"}`)
		case 1:
			return 200, textSSE("Found symbol Foo in foo.go.")
		case 2:
			var parsed struct {
				Messages []llm.Message `json:"messages"`
			}
			_ = json.Unmarshal([]byte(req.body), &parsed)
			for _, m := range parsed.Messages {
				if m.Role == "tool" && m.ToolCallID == "del-1" {
					var res session.SubtaskResult
					if err := json.Unmarshal([]byte(m.Content), &res); err == nil {
						firstTranscript = res.Transcript
					}
				}
			}
			if firstTranscript == "" {
				t.Fatalf("missing first transcript in parent request: %s", req.body)
			}
			args, _ := json.Marshal(map[string]any{
				"task":    "follow up on Foo",
				"context": "",
				"resume":  firstTranscript,
			})
			return 200, toolCallSSE("del-2", tools.DelegateTool, string(args))
		case 3:
			secondChildBody = req.body
			return 200, textSSE("Foo is only called from main.go.")
		case 4:
			return 200, textSSE("All done.")
		default:
			t.Fatalf("unexpected request %d", i)
			return 500, ""
		}
	})
	defer srv.Close()
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128}

	ans, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "investigate Foo"}})
	if err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if ans != "All done." {
		t.Fatalf("unexpected answer: %q", ans)
	}
	for _, want := range []string{"initial lookup", "Found symbol Foo in foo.go.", "follow up on Foo", "[resume] The conversation before this task", "are not assignments to you"} {
		if !strings.Contains(secondChildBody, want) {
			t.Fatalf("resumed child request missing %q:\n%s", want, secondChildBody)
		}
	}
}

func TestDelegateResumeRejectsInvalidRef(t *testing.T) {
	dir := t.TempDir()
	c := &Config{Exec: &tools.Executor{Root: dir}, Tools: ToolDefs(), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: "http://127.0.0.1:0", MaxTokens: 64}

	_, _, _, _, err := c.delegate(context.Background(), llm.ToolInvocation{ID: "inv-bad", ToolCallID: "bad", ToolName: tools.DelegateTool}, `{"task":"follow up","context":"","resume":"../escape.jsonl"}`, approvalIntent{}, nil)
	if err == nil {
		t.Fatal("expected error for invalid resume reference")
	}
}

func TestDelegateResumeRejectsRunningSubtask(t *testing.T) {
	dir := t.TempDir()
	c := &Config{Exec: &tools.Executor{Root: dir}, Tools: ToolDefs(), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)

	release := make(chan struct{})
	releaseOnce := sync.OnceFunc(func() { close(release) })
	var rejection string
	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch {
		case strings.Contains(req.body, "read-only investigation"):
			if strings.Contains(req.body, "follow up") {
				releaseOnce() // a resumed copy started: the bug under test
				return 200, textSSE("copy")
			}
			<-release
			return 200, textSSE("finding")
		case strings.Contains(req.body, "finding"):
			return 200, textSSE("parent done")
		case strings.Contains(req.body, "still running"):
			rejection = req.body
			releaseOnce()
			return 200, textSSE("waiting")
		case strings.Contains(req.body, `"tool_call_id":"bg-1"`):
			var transcript string
			for _, m := range decodeSubtaskRequest(t, req.body).Messages {
				var res session.SubtaskResult
				if m.Role == "tool" && json.Unmarshal([]byte(m.Content), &res) == nil {
					transcript = res.Transcript
				}
			}
			args, _ := json.Marshal(map[string]any{"task": "follow up", "context": "", "resume": transcript})
			return 200, toolCallSSE("del-2", tools.DelegateTool, string(args))
		default:
			return 200, toolCallSSE("bg-1", tools.DelegateTool, `{"task":"look around","context":"","background":true}`)
		}
	})
	defer srv.Close()
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128}

	if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "investigate"}}); err != nil {
		t.Fatalf("Run: %v", err)
	}
	if rejection == "" {
		t.Fatal("resume of a running subtask was not rejected")
	}
}

// Inputs are validated before a worktree is created: outside a git repository
// the resume error is reported, not the worktree error.
func TestWritableDelegateValidatesResumeBeforeWorktree(t *testing.T) {
	dir := t.TempDir()
	c := &Config{Exec: &tools.Executor{Root: dir}, Tools: ToolDefs(), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)
	var result string
	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		if i == 0 {
			return 200, toolCallSSE("del-1", tools.DelegateTool, `{"task":"edit","context":"","writable":true,"resume":"subtask-missing"}`)
		}
		result = req.body
		return 200, textSSE("done")
	})
	defer srv.Close()
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128}
	if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "delegate"}}); err != nil {
		t.Fatalf("Run: %v", err)
	}
	if !strings.Contains(result, "resume subtask") || strings.Contains(result, "git repository") {
		t.Fatalf("resume was not validated before the worktree: %s", result)
	}
}
