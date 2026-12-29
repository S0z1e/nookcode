package agent

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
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
		{5, time.Second, 16 * time.Second}, // backoff is capped at 16s before comparing with Retry-After
		{6, time.Second, 16 * time.Second},
		{5, 20 * time.Second, 20 * time.Second},
		{5, 120 * time.Second, 60 * time.Second},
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

	slept := 0
	sleep := func(context.Context, time.Duration) bool { slept++; return true }
	c := &Config{Client: &llm.Client{API: "chat", BaseURL: srv.URL, APIKey: "k", Model: "m", MaxTokens: 64}, MaxLLMAttempts: 4, Sleep: sleep}
	attempts, _, err := c.streamStep(context.Background(), "LLM call", 4, []llm.Message{{Role: "user", Content: "hi"}}, nil, nil, nil, nil, nil)
	if err == nil || attempts != 1 || calls.Load() != 1 {
		t.Fatalf("quota 429 retried: attempts=%d httpCalls=%d err=%v", attempts, calls.Load(), err)
	}
	if slept != 0 {
		t.Fatalf("quota 429 slept %d times, want 0", slept)
	}

	// Unreachable local port (ECONNREFUSED) also stops after 1 attempt with no sleep.
	slept = 0
	cRefused := &Config{Client: &llm.Client{API: "chat", BaseURL: "http://127.0.0.1:1/v1", APIKey: "k", Model: "m", MaxTokens: 64}, MaxLLMAttempts: 4, Sleep: sleep}
	attempts, _, err = cRefused.streamStep(context.Background(), "LLM call", 4, []llm.Message{{Role: "user", Content: "hi"}}, nil, nil, nil, nil, nil)
	if err == nil || attempts != 1 || slept != 0 {
		t.Fatalf("ECONNREFUSED retried: attempts=%d slept=%d err=%v", attempts, slept, err)
	}
}

func TestStreamStepRetries503BodyWithConnectionRefused(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			fmt.Fprint(w, `upstream connect error or disconnect/reset before headers. reset reason: Connection refused`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, textSSE("recovered"))
	}))
	defer srv.Close()
	var delays []time.Duration
	c := &Config{
		Client:         &llm.Client{API: "chat", BaseURL: srv.URL, APIKey: "k", Model: "m", MaxTokens: 64},
		MaxLLMAttempts: 4,
		Sleep: func(_ context.Context, d time.Duration) bool {
			delays = append(delays, d)
			return true
		},
	}
	attempts, _, err := c.streamStep(context.Background(), "LLM call", 4, []llm.Message{{Role: "user", Content: "hi"}}, nil, nil, nil, nil, nil)
	if err != nil || attempts != 2 || calls.Load() != 2 {
		t.Fatalf("503 with refusal body: attempts=%d calls=%d err=%v, want 2 attempts", attempts, calls.Load(), err)
	}
	if len(delays) != 1 || delays[0] != 2*time.Second {
		t.Fatalf("sleep delays = %v, want [2s]", delays)
	}
}

func TestStreamStepBoundsDNSNotFoundRetries(t *testing.T) {
	dnsErr := &net.DNSError{Err: "no such host", Name: "api.example.invalid", IsNotFound: true}
	var calls atomic.Int32
	var delays []time.Duration
	c := &Config{
		Client: fakeBudgetClient(testRoundTripper(func(*http.Request) (*http.Response, error) {
			calls.Add(1)
			return nil, dnsErr
		})),
		MaxLLMAttempts: 20,
		Sleep: func(_ context.Context, d time.Duration) bool {
			delays = append(delays, d)
			return true
		},
	}
	attempts, _, err := c.streamStep(context.Background(), "LLM call", 0, []llm.Message{{Role: "user", Content: "hi"}}, nil, nil, nil, nil, nil)
	if err == nil || attempts != dnsNotFoundMaxAttempts || calls.Load() != int32(dnsNotFoundMaxAttempts) {
		t.Fatalf("DNS not-found attempts=%d calls=%d err=%v, want %d attempts", attempts, calls.Load(), err, dnsNotFoundMaxAttempts)
	}
	if want := []time.Duration{2 * time.Second, 4 * time.Second, 8 * time.Second}; !slices.Equal(delays, want) {
		t.Fatalf("DNS not-found delays = %v, want %v", delays, want)
	}

	// A smaller configured budget still wins over the DNS cap.
	calls.Store(0)
	delays = nil
	c.MaxLLMAttempts = 2
	attempts, _, err = c.streamStep(context.Background(), "LLM call", 0, []llm.Message{{Role: "user", Content: "hi"}}, nil, nil, nil, nil, nil)
	if err == nil || attempts != 2 || calls.Load() != 2 {
		t.Fatalf("DNS not-found with MaxLLMAttempts=2: attempts=%d calls=%d err=%v, want 2 attempts", attempts, calls.Load(), err)
	}
	if want := []time.Duration{2 * time.Second}; !slices.Equal(delays, want) {
		t.Fatalf("DNS not-found delays with MaxLLMAttempts=2 = %v, want %v", delays, want)
	}
}

func TestStreamStepRecoversFromBriefDNSOutage(t *testing.T) {
	dnsErr := &net.DNSError{Err: "no such host", Name: "api.example.invalid", IsNotFound: true}
	var calls atomic.Int32
	var delays []time.Duration
	c := &Config{
		Client: fakeBudgetClient(testRoundTripper(func(*http.Request) (*http.Response, error) {
			if calls.Add(1) == 1 {
				return nil, dnsErr
			}
			return budgetResponse(textSSE("recovered")), nil
		})),
		MaxLLMAttempts: 4,
		Sleep: func(_ context.Context, d time.Duration) bool {
			delays = append(delays, d)
			return true
		},
	}
	attempts, _, err := c.streamStep(context.Background(), "LLM call", 0, []llm.Message{{Role: "user", Content: "hi"}}, nil, nil, nil, nil, nil)
	if err != nil || attempts != 2 || calls.Load() != 2 {
		t.Fatalf("brief DNS outage: attempts=%d calls=%d err=%v, want recovery on attempt 2", attempts, calls.Load(), err)
	}
	if want := []time.Duration{2 * time.Second}; !slices.Equal(delays, want) {
		t.Fatalf("brief DNS outage delays = %v, want %v", delays, want)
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
	var delays []time.Duration
	c := &Config{Client: &llm.Client{BaseURL: srv.URL, APIKey: "fake", Model: "test"}, Exec: &tools.Executor{Root: t.TempDir()}, MaxSteps: 10,
		Sleep: func(_ context.Context, d time.Duration) bool {
			delays = append(delays, d)
			return true
		},
		OnEvent: func(e Event) {
			if e.Kind == EventNotice {
				notices.Add(1)
			}
		}}
	text, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "task"}})
	if err != nil || text != "recovered final answer" || calls.Load() != 3 || notices.Load() != 2 {
		t.Fatalf("text=%q err=%v calls=%d notices=%d", text, err, calls.Load(), notices.Load())
	}
	if len(delays) != 2 || delays[0] != 500*time.Millisecond || delays[1] != 500*time.Millisecond {
		t.Fatalf("empty-reply delays = %v, want [500ms 500ms]", delays)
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
