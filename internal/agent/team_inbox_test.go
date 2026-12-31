package agent

import (
	"context"
	"encoding/json"
	"strings"
	"sync"
	"testing"

	"nook/internal/approvalmode"
	"nook/internal/llm"
	"nook/internal/tools"
)

const leadMail = "[mailbox from backend"

func teamLeadConfig(t *testing.T) *Config {
	t.Helper()
	c := &Config{Exec: &tools.Executor{Root: t.TempDir()}, Tools: append(ToolDefs(), tools.TeamToolDefs()...), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)
	return c
}

// The child stays blocked until the lead's model has seen its message, so the
// message must reach the lead while the child is still running.
func TestMemberMessageReachesLeadWhileChildRuns(t *testing.T) {
	for name, background := range map[string]bool{"foreground": false, "background": true} {
		t.Run(name, func(t *testing.T) {
			c := teamLeadConfig(t)
			seen := make(chan struct{})
			var once sync.Once
			var mu sync.Mutex
			childSteps, leadSteps := 0, 0
			args, _ := json.Marshal(map[string]any{"task": "check api", "context": "", "member": "backend", "background": background})
			srv, _ := scriptedServer(t, func(_ int, req scriptedRequest) (int, string) {
				if strings.Contains(req.body, "You started fresh") {
					mu.Lock()
					childSteps++
					n := childSteps
					mu.Unlock()
					if n == 1 {
						return 200, toolCallSSE("send", tools.TeamSendTool, `{"to":"lead","body":"need the schema"}`)
					}
					select {
					case <-seen:
					case <-req.ctx.Done():
					}
					return 200, textSSE("[done] finished")
				}
				mu.Lock()
				leadSteps++
				n := leadSteps
				mu.Unlock()
				if n == 1 {
					return 200, toolCallSSE("del", tools.DelegateTool, string(args))
				}
				if strings.Contains(req.body, leadMail) {
					once.Do(func() { close(seen) })
				}
				return 200, textSSE("noted")
			})
			defer srv.Close()
			c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128}
			if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "go"}}); err != nil {
				t.Fatal(err)
			}
			select {
			case <-seen:
			default:
				t.Fatal("lead never saw the member's message")
			}
			history, err := c.Session.Load()
			if err != nil {
				t.Fatal(err)
			}
			count := 0
			for _, m := range history {
				if m.Kind == agentMessageKind && strings.Contains(m.Content, "need the schema") {
					count++
				}
			}
			if count != 1 {
				t.Fatalf("saved messages = %d, want 1", count)
			}
		})
	}
}

func TestMessageArrivingWithFinalAnswerContinuesTurn(t *testing.T) {
	c := teamLeadConfig(t)
	srv, calls := scriptedServer(t, func(i int, _ scriptedRequest) (int, string) {
		if i == 0 {
			c.inbox.push("backend", "late finding")
		}
		return 200, textSSE("answer")
	})
	defer srv.Close()
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128}
	if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "go"}}); err != nil {
		t.Fatal(err)
	}
	if len(*calls) != 2 || !strings.Contains((*calls)[1].body, "late finding") {
		t.Fatalf("requests = %d, want a second one carrying the message", len(*calls))
	}
}

func TestTeamMessagesBoundedCompactedAndReset(t *testing.T) {
	c := teamLeadConfig(t)
	for range maxInboxMessages + 3 {
		c.inbox.push("backend", "status")
	}
	got := c.inbox.take()
	if len(got) != maxInboxMessages+1 || !strings.Contains(got[0], "3 older team messages") {
		t.Fatalf("take() = %d messages, first %q", len(got), got[0])
	}
	lines, _ := ledgerLines([]llm.Message{{Role: "user", Kind: agentMessageKind, Content: "schema changed"}}, 0)
	if len(lines) != 1 || !strings.Contains(lines[0], "schema changed") {
		t.Fatalf("ledger lines = %v", lines)
	}
	c.inbox.push("backend", "stale")
	c.ResetSessionState()
	if c.inbox.has() {
		t.Fatal("session reset kept team messages")
	}
}
