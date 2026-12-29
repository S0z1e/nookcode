package agent

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"nook/internal/llm"
	"nook/internal/tools"
	"strings"
	"testing"
	"time"
)

func TestEmptyAndRefusalAreExplicitFailures(t *testing.T) {
	for _, tc := range []struct {
		name  string
		delta string
		want  string
		empty *int
		calls int
	}{
		{"empty default 3 retries", `{}`, "empty answer", nil, 4},
		{"empty explicit 0 no retry", `{}`, "empty answer", newInt(0), 1},
		{"refusal never retries", `{"refusal":"cannot help"}`, "refused", nil, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls++
				fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":%s,\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n", tc.delta)
			}))
			cfg := &Config{Client: &llm.Client{BaseURL: srv.URL, APIKey: "fake", Model: "test"}, Exec: &tools.Executor{Root: t.TempDir()}, MaxSteps: 10, EmptyReplyRetries: tc.empty}
			var delays []time.Duration
			cfg.Sleep = func(_ context.Context, d time.Duration) bool {
				delays = append(delays, d)
				return true
			}
			_, _, err := cfg.Run(context.Background(), []llm.Message{{Role: "user", Content: "task"}})
			srv.Close()
			if err == nil || !strings.Contains(err.Error(), tc.want) || calls != tc.calls || cfg.LastTerminalReason != TerminalError {
				t.Fatalf("err=%v calls=%d wantCalls=%d reason=%s", err, calls, tc.calls, cfg.LastTerminalReason)
			}
			if len(delays) != tc.calls-1 {
				t.Fatalf("sleep delays = %v, want %d waits", delays, tc.calls-1)
			}
			for _, d := range delays {
				if d != 500*time.Millisecond {
					t.Fatalf("sleep delay = %v, want 500ms", d)
				}
			}
		})
	}
}

func TestEmptyReplyRetryHonoursStepCap(t *testing.T) {
	for _, tc := range []struct {
		name    string
		maxStep int
		calls   int
		waits   int
	}{
		{"hard cap reached after first empty reply", 1, 1, 0},
		{"retry allowed then hard cap", 2, 2, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls++
				fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
			}))
			defer srv.Close()
			var delays []time.Duration
			cfg := &Config{
				Client:   &llm.Client{BaseURL: srv.URL, APIKey: "fake", Model: "test"},
				Exec:     &tools.Executor{Root: t.TempDir()},
				MaxSteps: tc.maxStep,
				Sleep: func(_ context.Context, d time.Duration) bool {
					delays = append(delays, d)
					return true
				},
			}
			_, _, err := cfg.Run(context.Background(), []llm.Message{{Role: "user", Content: "task"}})
			if err == nil || !strings.Contains(err.Error(), "empty answer") {
				t.Fatalf("err = %v, want empty answer failure", err)
			}
			if strings.Contains(strings.ToLower(err.Error()), "step") || cfg.LastTerminalReason != TerminalError {
				t.Fatalf("empty reply at hard cap reported as %q/%s, want TerminalError empty answer", err, cfg.LastTerminalReason)
			}
			if calls != tc.calls || len(delays) != tc.waits {
				t.Fatalf("calls=%d waits=%d, want calls=%d waits=%d", calls, len(delays), tc.calls, tc.waits)
			}
		})
	}
}
