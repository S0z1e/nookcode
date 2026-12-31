package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"nook/internal/llm"
	"nook/internal/tools"
)

func TestSessionEffortDoesNotOverrideCompactionEffort(t *testing.T) {
	for _, tc := range []struct {
		name    string
		history []llm.Message
	}{
		{
			name: "fork",
			history: []llm.Message{
				{Role: "system", Content: "system prompt"},
				{Role: "user", Content: "task"},
				{Role: "assistant", Content: "worked on task"},
			},
		},
		{
			name: "flat",
			history: []llm.Message{
				{Role: "user", Content: "task"},
				{Role: "assistant", Content: "worked on task"},
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			type capturedReq struct {
				MaxTokens       int    `json:"max_tokens"`
				ReasoningEffort string `json:"reasoning_effort"`
			}
			var (
				mu     sync.Mutex
				bodies []capturedReq
			)
			replies := []string{
				"draft without summary tags",
				"<summary>structured summary</summary>",
				"normal turn reply",
			}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var req capturedReq
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
					t.Errorf("decode request: %v", err)
				}
				mu.Lock()
				idx := len(bodies)
				bodies = append(bodies, req)
				mu.Unlock()

				w.Header().Set("Content-Type", "text/event-stream")
				if idx >= len(replies) {
					t.Errorf("unexpected extra LLM request #%d", idx+1)
					fmt.Fprint(w, forkCompactTextSSE("chat", "extra", 10, 5))
					return
				}
				fmt.Fprint(w, forkCompactTextSSE("chat", replies[idx], 100, 50))
			}))
			defer srv.Close()

			cfg := &Config{
				Client:       &llm.Client{BaseURL: srv.URL, APIKey: "test", Model: "mock", API: "chat", MaxTokens: 4096, Effort: "medium"},
				Exec:         &tools.Executor{Root: t.TempDir()},
				Tools:        ToolDefs(),
				System:       "system prompt",
				Mode:         "auto",
				MaxSteps:     3,
				ContextLimit: 200000,
			}
			cfg.SetSessionEffort("high")

			summary, _, err := cfg.Summarize(context.Background(), tc.history, nil)
			if err != nil {
				t.Fatalf("Summarize failed: %v", err)
			}
			if summary != "structured summary" {
				t.Fatalf("summary = %q, want %q", summary, "structured summary")
			}

			if _, _, err := cfg.Run(context.Background(), []llm.Message{{Role: "user", Content: "continue"}}); err != nil {
				t.Fatalf("Run after compact failed: %v", err)
			}

			mu.Lock()
			got := append([]capturedReq(nil), bodies...)
			mu.Unlock()
			if len(got) != 3 {
				t.Fatalf("captured %d requests, want 3 (compact draft + tag retry + normal turn): %+v", len(got), got)
			}
			for i := 0; i < 2; i++ {
				if got[i].ReasoningEffort != "low" {
					t.Errorf("compact request %d reasoning_effort = %q, want %q despite session effort high", i+1, got[i].ReasoningEffort, "low")
				}
				if got[i].MaxTokens != summaryDesiredMaxTokens {
					t.Errorf("compact request %d max_tokens = %d, want summary budget %d", i+1, got[i].MaxTokens, summaryDesiredMaxTokens)
				}
			}
			if got[2].ReasoningEffort != "high" {
				t.Errorf("normal turn reasoning_effort = %q, want session override %q", got[2].ReasoningEffort, "high")
			}
			if sessionEffort := cfg.SessionEffort(); sessionEffort != "high" {
				t.Errorf("SessionEffort() after compact = %q, want %q", sessionEffort, "high")
			}
		})
	}
}
