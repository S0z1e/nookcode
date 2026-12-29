package agent

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"nook/internal/llm"
	"nook/internal/tools"
)

func TestRetryDelayUsesMaxAndCaps60s(t *testing.T) {
	for _, tc := range []struct {
		attempt    int
		retryAfter time.Duration
		want       time.Duration
	}{
		{1, 0, 2 * time.Second},
		{2, 0, 4 * time.Second},
		{3, 0, 8 * time.Second},
		{10, 0, 16 * time.Second},
		{1, time.Second, 2 * time.Second}, // short Retry-After never shortens backoff
		{3, 5 * time.Second, 8 * time.Second},
		{1, 30 * time.Second, 30 * time.Second},
		{1, 120 * time.Second, 60 * time.Second},
	} {
		if got := retryDelay(tc.attempt, tc.retryAfter); got != tc.want {
			t.Errorf("retryDelay(%d, %v) = %v, want %v", tc.attempt, tc.retryAfter, got, tc.want)
		}
	}
}

func TestStreamStepDoesNotRetryQuotaOrRefusedConnection(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Header().Set("Retry-After", "30")
		w.WriteHeader(http.StatusTooManyRequests)
		fmt.Fprint(w, `{"error":{"code":"insufficient_quota","message":"quota exhausted"}}`)
	}))
	defer srv.Close()

	c := &Config{Client: &llm.Client{API: "chat", BaseURL: srv.URL, APIKey: "k", Model: "m", MaxTokens: 64}, MaxLLMAttempts: 4}
	attempts, _, err := c.streamStep(context.Background(), "LLM call", 4, []llm.Message{{Role: "user", Content: "hi"}}, nil, nil, nil, nil, nil)
	if err == nil || attempts != 1 || calls.Load() != 1 {
		t.Fatalf("quota 429 retried: attempts=%d httpCalls=%d err=%v", attempts, calls.Load(), err)
	}

	// Unreachable local port (ECONNREFUSED) also stops after 1 attempt with no sleep.
	cRefused := &Config{Client: &llm.Client{API: "chat", BaseURL: "http://127.0.0.1:1/v1", APIKey: "k", Model: "m", MaxTokens: 64}, MaxLLMAttempts: 4}
	start := time.Now()
	attempts, _, err = cRefused.streamStep(context.Background(), "LLM call", 4, []llm.Message{{Role: "user", Content: "hi"}}, nil, nil, nil, nil, nil)
	if err == nil || attempts != 1 || time.Since(start) > 3*time.Second {
		t.Fatalf("ECONNREFUSED retried: attempts=%d elapsed=%v err=%v", attempts, time.Since(start), err)
	}
}

func TestEmptyReplyRecoversBeforeRetryBudget(t *testing.T) {
	var calls atomic.Int32
	var notices atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := calls.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		if n <= 2 {
			fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
			return
		}
		fmt.Fprint(w, textSSE("recovered final answer"))
	}))
	defer srv.Close()
	c := &Config{Client: &llm.Client{BaseURL: srv.URL, APIKey: "fake", Model: "test"}, Exec: &tools.Executor{Root: t.TempDir()}, MaxSteps: 10,
		OnEvent: func(e Event) {
			if e.Kind == EventNotice {
				notices.Add(1)
			}
		}}
	text, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "task"}})
	if err != nil || text != "recovered final answer" || calls.Load() != 3 || notices.Load() != 2 {
		t.Fatalf("text=%q err=%v calls=%d notices=%d", text, err, calls.Load(), notices.Load())
	}
}

func TestMaxLLMAttemptsConfigCapsLLMRetries(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer srv.Close()
	c := &Config{Client: &llm.Client{BaseURL: srv.URL, APIKey: "fake", Model: "test"}, MaxLLMAttempts: 1}
	attempts, _, err := c.streamStep(context.Background(), "LLM call", 0, []llm.Message{{Role: "user", Content: "hi"}}, nil, nil, nil, nil, nil)
	if err == nil || attempts != 1 || calls.Load() != 1 {
		t.Fatalf("MaxLLMAttempts=1 still retried: attempts=%d calls=%d err=%v", attempts, calls.Load(), err)
	}
}
