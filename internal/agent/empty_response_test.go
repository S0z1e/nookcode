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
			_, _, err := cfg.Run(context.Background(), []llm.Message{{Role: "user", Content: "task"}})
			srv.Close()
			if err == nil || !strings.Contains(err.Error(), tc.want) || calls != tc.calls || cfg.LastTerminalReason != TerminalError {
				t.Fatalf("err=%v calls=%d wantCalls=%d reason=%s", err, calls, tc.calls, cfg.LastTerminalReason)
			}
		})
	}
}
