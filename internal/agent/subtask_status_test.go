package agent

import (
	"context"
	"encoding/json"
	"testing"

	"nook/internal/approvalmode"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

func TestUnfinishedReport(t *testing.T) {
	for text, want := range map[string]bool{
		"[done] all good":                 false,
		"no status line":                  false,
		"":                                false,
		"[partial] half":                  true,
		"[blocked] no access":             true,
		"\n\n**[Blocked]** no access":     true,
		"[done]\nearlier I was [blocked]": false,
	} {
		if got := unfinishedReport(text); got != want {
			t.Errorf("unfinishedReport(%q) = %t, want %t", text, got, want)
		}
	}
}

func TestDelegateStatusLineDecidesTaskCompletion(t *testing.T) {
	for _, writable := range []bool{false, true} {
		for answer, want := range map[string]string{
			"[done] ok":      session.TeamTaskCompleted,
			"plain answer":   session.TeamTaskCompleted,
			"[partial] half": session.TeamTaskPending,
			"[blocked] why":  session.TeamTaskPending,
		} {
			t.Run(answer, func(t *testing.T) {
				dir := t.TempDir()
				if writable {
					dir = initTestGitRepo(t)
				}
				c := &Config{Exec: &tools.Executor{Root: dir}, Tools: append(ToolDefs(), tools.TeamToolDefs()...), Mode: approvalmode.Auto}
				openSubtaskTestSession(t, c)
				task, err := c.Session.CreateTeamTask("work", nil)
				if err != nil {
					t.Fatal(err)
				}
				args, _ := json.Marshal(map[string]any{"task": "work", "context": "", "writable": writable, "task_id": task.ID})
				srv, _ := scriptedServer(t, func(i int, _ scriptedRequest) (int, string) {
					switch i {
					case 0:
						return 200, toolCallSSE("del-1", tools.DelegateTool, string(args))
					case 1:
						return 200, textSSE(answer)
					default:
						return 200, textSSE("Done.")
					}
				})
				defer srv.Close()
				c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128}
				if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "go"}}); err != nil {
					t.Fatal(err)
				}
				got, _, err := c.Session.GetTeamTask(task.ID)
				if err != nil || got.Status != want {
					t.Fatalf("writable=%t status = %q, want %q (err=%v)", writable, got.Status, want, err)
				}
			})
		}
	}
}
