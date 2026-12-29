package agent

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"nook/internal/checkpoint"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

func TestBoundedRetryViewIsRequestOnlyAndPreservesLiveHistory(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	store, err := session.New("retry-view-request-only")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	activeTask := checkpoint.Text{Source: "task-1", Content: "checkpoint active task details"}
	cpMsg, err := checkpointMessage(checkpoint.State{
		Version:     checkpoint.Version,
		ActiveTask:  &activeTask,
		Constraints: []checkpoint.Text{activeTask},
	})
	if err != nil {
		t.Fatal(err)
	}
	const ruleSentinel = "HARD-RULE-SENTINEL-991"
	const toolSentinel = "TOOL-OUTPUT-SENTINEL-7788"
	toolContent := toolSentinel + " " + strings.Repeat("data-line-0123456789\n", 400)
	history := []llm.Message{
		cpMsg,
		{Role: "user", Kind: "task", Content: "必须记住代号 " + ruleSentinel + "。"},
		{Role: "user", Kind: userHardRulesKind, Content: "<user-hard-rules>\n- 必须记住代号 " + ruleSentinel + "\n</user-hard-rules>"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{budgetCall("c1", "read", `{"path":"big.txt"}`)}},
		{Role: "tool", ToolCallID: "c1", Content: toolContent},
	}

	var mu sync.Mutex
	var bodies []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		n := len(bodies)
		bodies = append(bodies, string(b))
		mu.Unlock()
		if n%2 == 0 {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			fmt.Fprint(w, `{"error":{"code":"context_length_exceeded","message":"context length exceeded"}}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, textSSE("ok-after-retry"))
	}))
	defer srv.Close()

	gap := false
	c := &Config{
		Client:         &llm.Client{API: "chat", BaseURL: srv.URL, APIKey: "k", Model: "m", MaxTokens: 20000},
		Exec:           &tools.Executor{Root: t.TempDir()},
		Tools:          ToolDefs(),
		System:         "You are a coding agent.",
		Session:        store,
		ContextLimit:   10000, // contextBudget() = -10000: all budget preflight checks fail with errCompactionBudget.
		CompactGapPass: &gap,
		CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
			return "summary body that must not be committed", llm.Usage{}, nil
		},
	}

	var total llm.Usage
	_, reqSent, msgsAfterStep, compacted, err := c.streamTurnStep(context.Background(), history, c.promptView(history), nil, &total)
	if err != nil || !compacted {
		t.Fatalf("streamTurnStep = compacted=%v err=%v, want budget fallback retry success", compacted, err)
	}

	// Returned history (which callers assign to t.msgs) must be the original
	// untruncated history, not boundedRetryView.
	if len(msgsAfterStep) != len(history) {
		t.Fatalf("msgsAfterStep len = %d, want %d (untruncated history)", len(msgsAfterStep), len(history))
	}
	for i := range history {
		if msgsAfterStep[i].Kind != history[i].Kind || msgsAfterStep[i].Content != history[i].Content ||
			msgsAfterStep[i].ToolCallID != history[i].ToolCallID || len(msgsAfterStep[i].ToolCalls) != len(history[i].ToolCalls) {
			t.Fatalf("msgsAfterStep[%d] was mutated: got kind=%q len(content)=%d, want kind=%q len(content)=%d",
				i, msgsAfterStep[i].Kind, len(msgsAfterStep[i].Content), history[i].Kind, len(history[i].Content))
		}
	}
	// The request actually sent on the retry used the bounded view without tool output.
	if strings.Contains(fmt.Sprint(reqSent), toolSentinel) {
		t.Fatal("retry request did not use the bounded request-only view")
	}

	mu.Lock()
	gotBodies := append([]string(nil), bodies...)
	mu.Unlock()
	if len(gotBodies) != 2 {
		t.Fatalf("first turn model calls = %d, want 2", len(gotBodies))
	}
	if !strings.Contains(gotBodies[0], toolSentinel) || !strings.Contains(gotBodies[0], ruleSentinel) {
		t.Fatal("initial request missing full history content")
	}
	if strings.Contains(gotBodies[1], toolSentinel) {
		t.Fatal("retry request should use bounded view without tool output")
	}

	// Simulate the next step/turn using msgsAfterStep (as loop.go assigns t.msgs).
	_, _, nextAfter, _, err := c.streamTurnStep(context.Background(), msgsAfterStep, c.promptView(msgsAfterStep), nil, &total)
	if err != nil {
		t.Fatalf("next streamTurnStep failed: %v", err)
	}
	mu.Lock()
	gotBodies = append([]string(nil), bodies...)
	mu.Unlock()
	if len(gotBodies) != 4 {
		t.Fatalf("total model calls = %d, want 4", len(gotBodies))
	}
	if !strings.Contains(gotBodies[2], toolSentinel) || !strings.Contains(gotBodies[2], ruleSentinel) {
		t.Fatal("subsequent model request lost tool output or rules block (transcript was replaced by truncated view)")
	}
	if len(nextAfter) != len(history) || nextAfter[4].Content != toolContent {
		t.Fatal("next msgsAfterStep lost full tool output")
	}

	// Failed budget compactions must not commit any summary/checkpoint to session.
	saved, err := store.Load()
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range saved {
		if m.Kind == "checkpoint" || m.Kind == "summary" {
			t.Fatalf("failed budget compaction committed %q to session transcript", m.Kind)
		}
	}
}

func TestBoundedRetryViewEmitsNoOrphanedToolCalls(t *testing.T) {
	history := []llm.Message{
		{Role: "user", Kind: "task", Content: "do work"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{budgetCall("x1", "read", `{"path":"a"}`)}},
		{Role: "tool", ToolCallID: "x1", Content: "output"},
		{Role: "assistant", Content: "plain narration"},
	}
	view := boundedRetryView(history, 4096)
	for _, m := range view {
		if len(m.ToolCalls) > 0 || m.Role == "tool" {
			t.Fatalf("boundedRetryView kept tool call/result message: %+v", m)
		}
	}
}
