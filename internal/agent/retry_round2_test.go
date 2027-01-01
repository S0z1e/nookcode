package agent

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"nook/internal/llm"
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
		{100, 0, 16 * time.Second}, // shift must not overflow for huge programmatic budgets
		{0, 0, 2 * time.Second},
	} {
		if got := retryDelay(tc.attempt, tc.retryAfter); got != tc.want {
			t.Errorf("retryDelay(%d, %v) = %v, want %v", tc.attempt, tc.retryAfter, got, tc.want)
		}
	}
}

func TestStreamStepDoesNotRetryQuotaAndRetriesRefusedOnce(t *testing.T) {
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

	// Connection refused (ECONNREFUSED) gets exactly one retry (a
	// provider restart / proxy auto-start race), then fails. Injected
	// transport error instead of dialing a real port, which can flake
	// in sandboxes (EPERM/EACCES, or the port being bound).
	slept = 0
	var refusedCalls atomic.Int32
	refusedErr := &net.OpError{Op: "dial", Net: "tcp", Err: &os.SyscallError{Syscall: "connect", Err: syscall.ECONNREFUSED}}
	cRefused := &Config{
		Client: fakeBudgetClient(testRoundTripper(func(*http.Request) (*http.Response, error) {
			refusedCalls.Add(1)
			return nil, refusedErr
		})),
		MaxLLMAttempts: 4,
		Sleep:          sleep,
	}
	attempts, _, err = cRefused.streamStep(context.Background(), "LLM call", 4, []llm.Message{{Role: "user", Content: "hi"}}, nil, nil, nil, nil, nil)
	if err == nil || attempts != connectionRefusedMaxAttempts || refusedCalls.Load() != int32(connectionRefusedMaxAttempts) || slept != 1 {
		t.Fatalf("ECONNREFUSED: attempts=%d calls=%d slept=%d err=%v, want %d attempts and 1 sleep", attempts, refusedCalls.Load(), slept, err, connectionRefusedMaxAttempts)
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

func TestStreamStepMixedErrorClassesDoNotResurrectBudget(t *testing.T) {
	refusedErr := &net.OpError{Op: "dial", Net: "tcp", Err: &os.SyscallError{Syscall: "connect", Err: syscall.ECONNREFUSED}}
	dnsErr := &net.DNSError{Err: "no such host", Name: "api.example.invalid", IsNotFound: true}
	seq := []error{refusedErr, dnsErr}
	var calls atomic.Int32
	c := &Config{
		Client: fakeBudgetClient(testRoundTripper(func(*http.Request) (*http.Response, error) {
			n := int(calls.Add(1))
			if n <= len(seq) {
				return nil, seq[n-1]
			}
			// A later ordinary 503 must not resurrect the full budget.
			resp := budgetResponse("service unavailable")
			resp.StatusCode = http.StatusServiceUnavailable
			resp.Status = "503 Service Unavailable"
			return resp, nil
		})),
		MaxLLMAttempts: 20,
		Sleep:          func(context.Context, time.Duration) bool { return true },
	}
	attempts, _, err := c.streamStep(context.Background(), "LLM call", 0, []llm.Message{{Role: "user", Content: "hi"}}, nil, nil, nil, nil, nil)
	if err == nil || attempts != connectionRefusedMaxAttempts || calls.Load() != int32(connectionRefusedMaxAttempts) {
		t.Fatalf("refused->DNS->503: attempts=%d calls=%d err=%v, want bounded at %d", attempts, calls.Load(), err, connectionRefusedMaxAttempts)
	}

	// DNS first caps the step at 4 even when later failures are ordinary 503s.
	calls.Store(0)
	c.Client = fakeBudgetClient(testRoundTripper(func(*http.Request) (*http.Response, error) {
		if calls.Add(1) == 1 {
			return nil, dnsErr
		}
		resp := budgetResponse("service unavailable")
		resp.StatusCode = http.StatusServiceUnavailable
		resp.Status = "503 Service Unavailable"
		return resp, nil
	}))
	attempts, _, err = c.streamStep(context.Background(), "LLM call", 0, []llm.Message{{Role: "user", Content: "hi"}}, nil, nil, nil, nil, nil)
	if err == nil || attempts != dnsNotFoundMaxAttempts || calls.Load() != int32(dnsNotFoundMaxAttempts) {
		t.Fatalf("DNS->503: attempts=%d calls=%d err=%v, want bounded at %d", attempts, calls.Load(), err, dnsNotFoundMaxAttempts)
	}
}

func TestStreamStepRetryWaitBudget(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Header().Set("Retry-After", "3600")
		w.WriteHeader(http.StatusTooManyRequests)
		fmt.Fprint(w, `{"error":{"message":"slow down"}}`)
	}))
	defer srv.Close()
	var delays []time.Duration
	c := &Config{
		Client:         &llm.Client{API: "chat", BaseURL: srv.URL, APIKey: "k", Model: "m", MaxTokens: 64},
		MaxLLMAttempts: 20,
		Sleep: func(_ context.Context, d time.Duration) bool {
			delays = append(delays, d)
			return true
		},
	}
	attempts, _, err := c.streamStep(context.Background(), "LLM call", 0, []llm.Message{{Role: "user", Content: "hi"}}, nil, nil, nil, nil, nil)
	// 60s-capped delays: three sleeps fill the 3m budget, the fourth
	// attempt's retry would exceed it and fails instead of sleeping on.
	if err == nil || !strings.Contains(err.Error(), "retry wait budget exceeded") {
		t.Fatalf("err = %v, want retry wait budget exceeded", err)
	}
	if attempts != 4 || calls.Load() != 4 {
		t.Fatalf("attempts=%d calls=%d, want 4", attempts, calls.Load())
	}
	if want := []time.Duration{time.Minute, time.Minute, time.Minute}; !slices.Equal(delays, want) {
		t.Fatalf("delays = %v, want %v", delays, want)
	}
}

func TestStreamStepCancelDuringSleepReturnsContextError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
		fmt.Fprint(w, "service unavailable")
	}))
	defer srv.Close()
	ctx, cancel := context.WithCancel(context.Background())
	c := &Config{
		Client:         &llm.Client{API: "chat", BaseURL: srv.URL, APIKey: "k", Model: "m", MaxTokens: 64},
		MaxLLMAttempts: 4,
		Sleep: func(context.Context, time.Duration) bool {
			cancel()
			return false
		},
	}
	_, _, err := c.streamStep(ctx, "LLM call", 0, []llm.Message{{Role: "user", Content: "hi"}}, nil, nil, nil, nil, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
}

func TestMaxLLMAttemptsClampsProgrammaticValue(t *testing.T) {
	if got := (&Config{MaxLLMAttempts: 100000}).maxLLMAttempts(); got != 20 {
		t.Fatalf("maxLLMAttempts(100000) = %d, want clamp 20", got)
	}
	if got := (&Config{}).maxLLMAttempts(); got != 4 {
		t.Fatalf("maxLLMAttempts(0) = %d, want default 4", got)
	}
}

func TestStreamStepBoundsTemporaryDNSRetries(t *testing.T) {
	dnsErr := &net.DNSError{Err: "server misbehaving", Name: "api.example.invalid", IsTemporary: true}
	var calls atomic.Int32
	c := &Config{
		Client: fakeBudgetClient(testRoundTripper(func(*http.Request) (*http.Response, error) {
			calls.Add(1)
			return nil, dnsErr
		})),
		MaxLLMAttempts: 20,
		Sleep:          func(_ context.Context, d time.Duration) bool { return true },
	}
	attempts, _, err := c.streamStep(context.Background(), "LLM call", 0, []llm.Message{{Role: "user", Content: "hi"}}, nil, nil, nil, nil, nil)
	if err == nil || attempts != dnsNotFoundMaxAttempts || calls.Load() != int32(dnsNotFoundMaxAttempts) {
		t.Fatalf("temporary DNS attempts=%d calls=%d err=%v, want bounded at %d", attempts, calls.Load(), err, dnsNotFoundMaxAttempts)
	}
}
