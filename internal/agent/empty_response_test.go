package agent

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"nook/internal/approvalmode"
	"nook/internal/checkpoint"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
	"strings"
	"sync/atomic"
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
			var calls atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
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
			if int(calls.Load()) != tc.calls || len(delays) != tc.waits {
				t.Fatalf("calls=%d waits=%d, want calls=%d waits=%d", calls.Load(), len(delays), tc.calls, tc.waits)
			}
		})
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

// The synthetic empty-reply re-prompt is transient: visible to the model on
// the retry request, but never written to the session transcript, so an
// abort during the retry pause leaves nothing dangling to replay on resume.
func TestEmptyReplyRetryInstructionNotPersisted(t *testing.T) {
	for _, tc := range []struct {
		name  string
		abort bool
	}{
		{"abort during retry pause", true},
		{"successful retry", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("HOME", t.TempDir())
			t.Setenv("USERPROFILE", t.TempDir())
			store, err := session.New("empty-reply-transient")
			if err != nil {
				t.Fatal(err)
			}
			defer store.Close()
			task := llm.Message{Role: "user", Kind: "task", Content: "task"}
			if err := store.Append(task); err != nil {
				t.Fatal(err)
			}
			var calls atomic.Int32
			var retryBody atomic.Value
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, _ := io.ReadAll(r.Body)
				if calls.Add(1) == 1 {
					fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
					return
				}
				retryBody.Store(string(body))
				fmt.Fprint(w, textSSE("recovered final answer"))
			}))
			defer srv.Close()
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			cfg := &Config{
				Client:  &llm.Client{BaseURL: srv.URL, APIKey: "fake", Model: "test"},
				Exec:    &tools.Executor{Root: t.TempDir()},
				Session: store, MaxSteps: 10,
				Sleep: func(context.Context, time.Duration) bool {
					if tc.abort {
						cancel()
						return false
					}
					return true
				},
			}
			text, _, err := cfg.Run(ctx, []llm.Message{task})
			if tc.abort {
				if err == nil || cfg.LastTerminalReason != TerminalAbort || calls.Load() != 1 {
					t.Fatalf("err=%v reason=%s calls=%d, want abort after 1 call", err, cfg.LastTerminalReason, calls.Load())
				}
			} else {
				if err != nil || text != "recovered final answer" || calls.Load() != 2 {
					t.Fatalf("text=%q err=%v calls=%d", text, err, calls.Load())
				}
				if body, _ := retryBody.Load().(string); !strings.Contains(body, "Your previous response was empty") {
					t.Fatalf("retry request missing synthetic instruction: %s", body)
				}
			}
			saved, err := session.Load(store.ID)
			if err != nil {
				t.Fatal(err)
			}
			for _, m := range saved {
				if m.Kind == emptyReplyRetryKind {
					t.Fatalf("synthetic retry instruction persisted: %+v in %v", m, saved)
				}
			}
		})
	}
}

// A synthetic re-prompt persisted by an older build must not be replayed
// ahead of a newer user turn; only a trailing one (the live retry) is sent.
func TestPromptViewDropsStaleEmptyReplyRetry(t *testing.T) {
	cfg := &Config{}
	synthetic := llm.Message{Role: "user", Kind: emptyReplyRetryKind, Content: "continue"}
	dangling := cfg.promptView([]llm.Message{
		{Role: "user", Kind: "task", Content: "old task"},
		{Role: "assistant", Content: ""},
		synthetic,
		{Role: "user", Kind: "task", Content: "new task"},
	})
	for _, m := range dangling {
		if m.Kind == emptyReplyRetryKind {
			t.Fatalf("dangling synthetic instruction replayed: %v", dangling)
		}
	}
	live := cfg.promptView([]llm.Message{
		{Role: "user", Kind: "task", Content: "task"},
		{Role: "assistant", Content: ""},
		synthetic,
	})
	if len(live) == 0 || live[len(live)-1].Kind != emptyReplyRetryKind {
		t.Fatalf("trailing synthetic instruction dropped: %v", live)
	}
}

// Prune compaction commits the repaired live history as the session marker;
// a trailing synthetic re-prompt in that history must be stripped from the
// durable copy while staying in memory for the retry request.
func TestPruneCompactionDoesNotPersistEmptyReplyRetry(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USERPROFILE", t.TempDir())
	store, err := session.New("empty-reply-prune")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	exitZero := 0
	persisted := []llm.Message{
		{Role: "user", Kind: "task", Content: "monitor background builds"},
		{
			Role:    "user",
			Kind:    "job",
			Content: "Background job bg-1 finished (exit 0).\n" + strings.Repeat("build log line\n", 3000),
			Observation: &llm.ToolObservation{
				Tool:       "bash",
				OutputFile: "/tmp/session/bash-output/bg-1.log",
				Jobs: []checkpoint.Job{{
					ID: "bg-1", Started: time.Now().UTC(), Command: "make", OutputFile: "/tmp/session/bash-output/bg-1.log",
					Status: checkpoint.Done, ExitCode: &exitZero, Delivered: true,
				}},
			},
		},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "last", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{}`}}}},
		{Role: "tool", ToolCallID: "last", Content: "latest output"},
		{Role: "assistant", Content: ""},
	}
	for _, m := range persisted {
		if err := store.Append(m); err != nil {
			t.Fatal(err)
		}
	}
	synthetic := llm.Message{Role: "user", Kind: emptyReplyRetryKind, Content: "Your previous response was empty. Please continue the task and give your answer or call the next tool now."}
	msgs := append(append([]llm.Message(nil), persisted...), synthetic)
	cfg := &Config{Session: store, ContextLimit: 20000}
	if !cfg.needsCompact(msgs) {
		t.Fatal("fixture did not reach compaction budget")
	}
	out, _, err := cfg.compactInLoop(context.Background(), msgs, nil)
	if err != nil {
		t.Fatalf("compactInLoop failed: %v", err)
	}
	if cfg.LastCompactStats == nil || cfg.LastCompactStats.Mode != "prune" {
		t.Fatalf("expected prune compaction, got %+v", cfg.LastCompactStats)
	}
	if len(out) == 0 || out[len(out)-1].Kind != emptyReplyRetryKind {
		t.Fatalf("in-memory history lost the synthetic re-prompt: %v", out)
	}
	saved, err := session.Load(store.ID)
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range saved {
		if m.Kind == emptyReplyRetryKind {
			t.Fatalf("synthetic retry instruction persisted in compact marker: %+v in %v", m, saved)
		}
	}
}

// Retried empty replies stay in history, but the Chat wire must not carry
// consecutive empty assistant turns to strict OpenAI-compatible endpoints.
func TestEmptyReplyRetryWireHasNoEmptyAssistantTurns(t *testing.T) {
	var bodies []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		bodies = append(bodies, string(body))
		if len(bodies) < 3 {
			fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
			return
		}
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"done\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()
	cfg := &Config{Client: &llm.Client{BaseURL: srv.URL, APIKey: "fake", Model: "test"}, Exec: &tools.Executor{Root: t.TempDir()}, MaxSteps: 10}
	cfg.Sleep = func(context.Context, time.Duration) bool { return true }
	answer, _, err := cfg.Run(context.Background(), []llm.Message{{Role: "user", Content: "task"}})
	if err != nil || answer != "done" || len(bodies) != 3 {
		t.Fatalf("answer=%q err=%v calls=%d", answer, err, len(bodies))
	}
	for i, body := range bodies {
		if strings.Contains(body, `"role":"assistant","content":""`) {
			t.Fatalf("request %d carries an empty assistant turn: %s", i+1, body)
		}
	}
	if !strings.Contains(bodies[2], "Your previous response was empty") {
		t.Fatalf("retry request lost the re-prompt: %s", bodies[2])
	}
}

// Alternating empty replies with cheap successful tool calls resets the
// consecutive counter each cycle; the per-turn total cap (3x the bound)
// must still terminate the turn instead of burning calls indefinitely.
func TestEmptyReplyAlternatingToolProgressTerminates(t *testing.T) {
	var calls atomic.Int32
	var notices atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := calls.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		if n%2 == 1 {
			// Zero-width only: must count as empty, not as an answer.
			fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"\\u200b\\ufeff\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
			return
		}
		args := fmt.Sprintf(`{"path":"out%d.txt","content":"v%d"}`, n, n)
		fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c%d\",\"type\":\"function\",\"function\":{\"name\":\"write\",\"arguments\":%q}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n", n, args)
	}))
	defer srv.Close()
	root := t.TempDir()
	c := &Config{Client: &llm.Client{BaseURL: srv.URL, APIKey: "fake", Model: "test"}, Exec: &tools.Executor{Root: root}, MaxSteps: 100, Mode: approvalmode.FullAccess, Tools: ToolDefs(),
		Sleep: func(_ context.Context, d time.Duration) bool { return true },
		OnEvent: func(e Event) {
			if e.Kind == EventNotice {
				notices.Add(1)
			}
		}}
	_, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "task"}})
	if err == nil || !strings.Contains(err.Error(), "empty answer") {
		t.Fatalf("err = %v, want empty answer failure after total cap", err)
	}
	// Default bound 3, total cap 9 retries; each retry is followed by a
	// todo_write call, plus the final empty reply that fails.
	if notices.Load() != 9 {
		t.Fatalf("notices = %d, want 9 (total cap 3x default bound)", notices.Load())
	}
	if calls.Load() > 25 {
		t.Fatalf("calls = %d, want bounded by total cap", calls.Load())
	}
}

// The consecutive counter resets only after a tool batch executes a tool
// successfully: a denied/skipped batch between empty replies must not
// grant another retry, a successful batch must.
func TestEmptyReplyCounterResetOnlyOnSuccessfulToolBatch(t *testing.T) {
	for _, tc := range []struct {
		name       string
		toolName   string
		toolArgs   string
		wantErr    bool
		wantCalls  int
		wantNotice int
	}{
		{"denied batch does not reset", "no_such_tool", `{}`, true, 3, 1},
		{"successful batch resets", "write", `{"path":"out.txt","content":"v"}`, false, 4, 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			var notices atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				n := calls.Add(1)
				w.Header().Set("Content-Type", "text/event-stream")
				switch n {
				case 2:
					fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c2\",\"type\":\"function\",\"function\":{\"name\":%q,\"arguments\":%q}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n", tc.toolName, tc.toolArgs)
				case 4:
					fmt.Fprint(w, textSSE("final answer"))
				default: // 1 and 3: empty replies
					fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
				}
			}))
			defer srv.Close()
			one := 1
			c := &Config{Client: &llm.Client{BaseURL: srv.URL, APIKey: "fake", Model: "test"}, Exec: &tools.Executor{Root: t.TempDir()},
				MaxSteps: 10, Mode: approvalmode.FullAccess, Tools: ToolDefs(), EmptyReplyRetries: &one,
				Sleep: func(_ context.Context, d time.Duration) bool { return true },
				OnEvent: func(e Event) {
					if e.Kind == EventNotice {
						notices.Add(1)
					}
				}}
			_, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "task"}})
			if tc.wantErr && (err == nil || !strings.Contains(err.Error(), "empty answer")) {
				t.Fatalf("err = %v, want empty answer failure (denied batch must not reset)", err)
			}
			if !tc.wantErr && err != nil {
				t.Fatalf("err = %v, want success after successful batch reset", err)
			}
			if int(calls.Load()) != tc.wantCalls || int(notices.Load()) != tc.wantNotice {
				t.Fatalf("calls=%d notices=%d, want %d/%d", calls.Load(), notices.Load(), tc.wantCalls, tc.wantNotice)
			}
		})
	}
}

func TestEmptyReplyProgrammaticConfigClamps(t *testing.T) {
	neg, big := -1, 99
	if got := (&Config{EmptyReplyRetries: &neg}).effectiveEmptyReplyRetries(); got != 0 {
		t.Fatalf("negative EmptyReplyRetries = %d, want 0 (disabled)", got)
	}
	if got := (&Config{EmptyReplyRetries: &big}).effectiveEmptyReplyRetries(); got != 5 {
		t.Fatalf("large EmptyReplyRetries = %d, want clamp 5", got)
	}
	if got := (&Config{}).effectiveEmptyReplyRetries(); got != 3 {
		t.Fatalf("nil EmptyReplyRetries = %d, want default 3", got)
	}
	if got := (&Config{EmptyReplyDelay: time.Hour}).effectiveEmptyReplyDelay(); got != 30*time.Second {
		t.Fatalf("huge EmptyReplyDelay = %v, want cap 30s", got)
	}
	if got := (&Config{EmptyReplyDelay: -time.Second}).effectiveEmptyReplyDelay(); got != 500*time.Millisecond {
		t.Fatalf("negative EmptyReplyDelay = %v, want default 500ms", got)
	}
}
