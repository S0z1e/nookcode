package agent

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"nook/internal/llm"
)

// Transient failures in successive steps share one turn attempt budget:
// each step alone would retry 4 times, but the turn cap stops the second
// step part-way instead of granting a fresh per-step budget.
func TestTurnAttemptBudgetSharedAcrossSteps(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusServiceUnavailable)
		fmt.Fprint(w, "service unavailable")
	}))
	defer srv.Close()
	c := &Config{
		Client:         &llm.Client{API: "chat", BaseURL: srv.URL, APIKey: "k", Model: "m", MaxTokens: 64},
		MaxLLMAttempts: 4,
		Sleep:          func(context.Context, time.Duration) bool { return true },
	}
	ctx := withTurnRetryBudget(context.Background(), 6)
	msgs := []llm.Message{{Role: "user", Content: "hi"}}

	attempts, _, err := c.streamStep(ctx, "LLM call", 0, msgs, nil, nil, nil, nil, nil)
	if err == nil || attempts != 4 || calls.Load() != 4 {
		t.Fatalf("first step attempts=%d calls=%d err=%v, want 4/4/error", attempts, calls.Load(), err)
	}
	// Only 2 of the turn's 6 attempts remain, so the second step stops
	// at the turn cap rather than retrying its full per-step budget.
	attempts, _, err = c.streamStep(ctx, "LLM call", 0, msgs, nil, nil, nil, nil, nil)
	if err == nil || !strings.Contains(err.Error(), "turn LLM attempt budget exceeded") {
		t.Fatalf("second step err = %v, want turn LLM attempt budget exceeded", err)
	}
	if attempts != 2 || calls.Load() != 6 {
		t.Fatalf("second step attempts=%d calls=%d, want 2/6 (turn cap)", attempts, calls.Load())
	}
	// A further step must not call the provider at all.
	attempts, _, err = c.streamStep(ctx, "LLM call", 0, msgs, nil, nil, nil, nil, nil)
	if err == nil || attempts != 0 || calls.Load() != 6 {
		t.Fatalf("exhausted step attempts=%d calls=%d err=%v, want 0/6/error", attempts, calls.Load(), err)
	}
}

// Cumulative retry sleep is capped per turn, not just per step: steps
// that each stay under the 3m per-step cap still stop at 10m total.
// Here the budget is shrunk via a hand-built budget to keep the test
// arithmetic small (delays are recorded, never really slept).
func TestTurnRetryWaitBudgetSharedAcrossSteps(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Header().Set("Retry-After", "60")
		w.WriteHeader(http.StatusTooManyRequests)
		fmt.Fprint(w, `{"error":{"message":"slow down"}}`)
	}))
	defer srv.Close()
	var slept time.Duration
	c := &Config{
		Client:         &llm.Client{API: "chat", BaseURL: srv.URL, APIKey: "k", Model: "m", MaxTokens: 64},
		MaxLLMAttempts: 4,
		Sleep: func(_ context.Context, d time.Duration) bool {
			slept += d
			return true
		},
	}
	// 150s of turn wait: two 60s sleeps fit, the third would exceed it
	// even though it is a new step with a fresh per-step wait budget.
	budget := &turnRetryBudget{maxAttempts: 100, maxWait: 150 * time.Second}
	ctx := context.WithValue(context.Background(), turnRetryBudgetKey{}, budget)
	msgs := []llm.Message{{Role: "user", Content: "hi"}}

	// Step 1: attempt, sleep 60s, attempt, sleep 60s, attempt, then the
	// next retry's 60s would exceed the turn wait cap.
	attempts, _, err := c.streamStep(ctx, "LLM call", 3, msgs, nil, nil, nil, nil, nil)
	if err == nil || attempts != 3 {
		t.Fatalf("first step attempts=%d err=%v, want 3/error", attempts, err)
	}
	if slept != 120*time.Second {
		t.Fatalf("slept %s, want 2m", slept)
	}
	attempts, _, err = c.streamStep(ctx, "LLM call", 0, msgs, nil, nil, nil, nil, nil)
	if err == nil || !strings.Contains(err.Error(), "turn retry wait budget exceeded") {
		t.Fatalf("second step err = %v, want turn retry wait budget exceeded", err)
	}
	if attempts != 1 || slept != 120*time.Second {
		t.Fatalf("second step attempts=%d slept=%s, want 1/2m (no further sleep)", attempts, slept)
	}
}

// A normal multi-step turn — one successful attempt per step for the
// full default step cap, plus compaction/grace-style extra calls —
// stays well inside the turn budget.
func TestTurnBudgetDoesNotBreakNormalSteps(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()
	c := &Config{
		Client: &llm.Client{API: "chat", BaseURL: srv.URL, APIKey: "k", Model: "m", MaxTokens: 64},
		Sleep:  func(context.Context, time.Duration) bool { return true },
	}
	ctx := withTurnRetryBudget(context.Background(), c.turnAttemptCap())
	msgs := []llm.Message{{Role: "user", Content: "hi"}}
	for step := 0; step < DefaultMaxSteps+5; step++ {
		attempts, _, err := c.streamStep(ctx, "LLM call", 0, msgs, nil, nil, func(llm.Message, llm.Usage) {}, nil, nil)
		if err != nil || attempts != 1 {
			t.Fatalf("step %d attempts=%d err=%v, want 1/nil", step, attempts, err)
		}
	}
	if calls.Load() != DefaultMaxSteps+5 {
		t.Fatalf("calls=%d, want %d", calls.Load(), DefaultMaxSteps+5)
	}
}

func TestTurnAttemptCapFormula(t *testing.T) {
	if got := (&Config{}).turnAttemptCap(); got != DefaultMaxSteps+turnRetryAttemptAllowance {
		t.Fatalf("default turnAttemptCap = %d, want %d", got, DefaultMaxSteps+turnRetryAttemptAllowance)
	}
	if got := (&Config{MaxSteps: 10}).turnAttemptCap(); got != 10+turnRetryAttemptAllowance {
		t.Fatalf("MaxSteps=10 turnAttemptCap = %d, want %d", got, 10+turnRetryAttemptAllowance)
	}
	// Unlimited steps opt out of the turn budget entirely.
	if got := (&Config{MaxSteps: -1}).turnAttemptCap(); got != 0 {
		t.Fatalf("unlimited turnAttemptCap = %d, want 0", got)
	}
	if ctx := withTurnRetryBudget(context.Background(), 0); turnRetryBudgetFrom(ctx) != nil {
		t.Fatal("withTurnRetryBudget(0) installed a budget, want none")
	}
}
