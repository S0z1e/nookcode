package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"unicode/utf8"

	"nook/internal/checkpoint"
	"nook/internal/guidance"
	"nook/internal/llm"
	"nook/internal/tools"
	"nook/internal/workspace"
)

func TestSummaryEvictsOptionalFactsToFitButKeepsUnresolvedFailures(t *testing.T) {
	out, err := checkpoint.Observe("UNRESOLVED-FAILURE", 100)
	if err != nil {
		t.Fatal(err)
	}
	state := checkpoint.State{Version: checkpoint.Version, Failures: []checkpoint.Failure{{
		Fingerprint: strings.Repeat("a", 64), Source: "tool:test", Tool: "bash", Output: out,
	}}}
	for i := range 150 {
		state.Artifacts = append(state.Artifacts, checkpoint.Artifact{
			Kind: "workspace_path", Path: fmt.Sprintf("artifact-%03d-%s", i, strings.Repeat("x", 920)), Source: "tool:test",
		})
	}
	facts, err := checkpointMessage(state)
	if err != nil || len(facts.Content) <= 128<<10 {
		t.Fatalf("test checkpoint must exceed the summary ceiling: bytes=%d, err=%v", len(facts.Content), err)
	}
	prompt, err := BuildCompactPrompt([]llm.Message{facts}, []string{"Keep the source facts."})
	if err != nil || len(prompt) > 128<<10 || strings.Contains(prompt, "artifact-000") || !strings.Contains(prompt, "artifact-149") || !strings.Contains(prompt, "UNRESOLVED-FAILURE") {
		t.Fatalf("summary evicted the wrong content or exceeded its limit: bytes=%d, err=%v", len(prompt), err)
	}
	if _, err := checkpoint.EncodeForSummary(state, 64); err == nil {
		t.Fatal("discarded unresolved failure to fit a smaller limit")
	}
}

func TestContextOverflowDiscardsVisibleDraftBeforeCompaction(t *testing.T) {
	c := budgetConfig(t, nil)
	calls := 0
	c.Client = fakeBudgetClient(func(*http.Request) (*http.Response, error) {
		calls++
		if calls == 1 {
			draft := budgetSSE("discard this draft", nil, nil, false)
			return budgetResponse(draft + `data: {"error":{"code":"context_length_exceeded","message":"context window exceeded"}}` + "\n\n"), nil
		}
		return budgetResponse(budgetSSE("replayed answer", nil, newInt(5), true)), nil
	})
	c.CompactHistory = func(context.Context, []llm.Message) (string, llm.Usage, error) {
		return "summary", llm.Usage{PromptTokens: 1, TotalTokens: 1}, nil
	}
	var events []Event
	c.OnEvent = func(e Event) { events = append(events, e) }
	answer, _, err := c.Run(t.Context(), []llm.Message{{Role: "user", Kind: "task", Content: "work"}})
	if err != nil || calls != 2 || answer != "replayed answer" {
		t.Fatalf("context overflow was not recovered: answer=%q, calls=%d, err=%v", answer, calls, err)
	}
	if len(events) < 3 || events[0].Kind != EventTextDelta || events[1].Kind != EventStepDiscard || events[2].Kind != EventStepUsage || events[0].StepID != events[1].StepID {
		t.Fatalf("draft not discarded before the first usage event: %+v", events)
	}
}

func TestShouldCompact(t *testing.T) {
	cases := []struct {
		lastPrompt, limit int
		want              bool
	}{
		{7000, 10000, true},      // exactly 70%
		{6999, 10000, false},     // just below 70%
		{100, 0, false},          // 0 limit falls back to default 128,000
		{800000, 1048576, true},  // explicitly configured 1M window
		{734002, 1048576, false}, // just below 70% of the configured window
		{734003, 1048576, true},  // 70% of the configured window (int truncation)
	}
	for _, c := range cases {
		if got := ShouldCompact(c.lastPrompt, c.limit); got != c.want {
			t.Errorf("ShouldCompact(%d, %d) = %v, want %v", c.lastPrompt, c.limit, got, c.want)
		}
	}
}

func TestSummaryCapsToolArgumentsWithoutSplittingUTF8(t *testing.T) {
	args := strings.Repeat("中", 10000) + "END-SENTINEL"
	call := func(args string) []llm.Message {
		return []llm.Message{{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "a", Function: llm.FunctionCall{Name: "write", Arguments: args}}}}}
	}
	prompt := testCompactPrompt(t, call(args), nil)
	base := testCompactPrompt(t, call(""), nil)
	if !strings.Contains(prompt, "END-SENTINEL") || len(prompt)-len(base) > 1000 || !utf8.ValidString(prompt) {
		t.Fatal("summary tool arguments were not safely bounded")
	}
}

func TestSummarizeRetryPolicy(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		calls  int32
	}{
		{"transient failure exhausts the configured budget", http.StatusForbidden, 2},
		{"invalid credentials are not retried", http.StatusUnauthorized, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv, calls := retryTestServer(t, 100, tc.status, "1")
			var events []Event
			cfg := &Config{Client: &llm.Client{BaseURL: srv.URL, APIKey: "test", Model: "mock"}, MaxLLMAttempts: 2, OnEvent: func(e Event) { events = append(events, e) }}
			_, _, err := cfg.Summarize(context.Background(), []llm.Message{{Role: "user", Content: "task"}}, nil)
			if err == nil || atomic.LoadInt32(calls) != tc.calls || countKind(events, EventStepRetry) != int(tc.calls-1) {
				t.Fatalf("error = %v, calls = %d, events = %+v", err, atomic.LoadInt32(calls), events)
			}
			if tc.calls > 1 && (!strings.Contains(err.Error(), "after 2 attempts") || !strings.Contains(events[0].Text, "Compaction failed")) {
				t.Fatalf("retry cause/budget missing: %v; %+v", err, events)
			}
		})
	}
}

func TestSummarizeRetriesPrivateDraftWithoutDiscardingVisibleOutput(t *testing.T) {
	srv, calls := cutoffTestServer(t, 1, true, "<summary>final answer</summary>")
	var events []Event
	cfg := &Config{Client: &llm.Client{BaseURL: srv.URL, APIKey: "test", Model: "mock"}, OnEvent: func(e Event) { events = append(events, e) }}
	summary, _, err := cfg.Summarize(context.Background(), []llm.Message{{Role: "user", Content: "task"}}, nil)
	if err != nil || summary != "final answer" || atomic.LoadInt32(calls) != 2 {
		t.Fatalf("summary = %q, error = %v, calls = %d", summary, err, atomic.LoadInt32(calls))
	}
	if len(events) != 1 || events[0].Kind != EventStepRetry {
		t.Fatalf("private summary drafts leaked UI events: %+v", events)
	}
}

func TestSummarizeCancelledBackoffDoesNotRetry(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	srv, calls := retryTestServer(t, 100, http.StatusForbidden, "1")
	cfg := &Config{Client: &llm.Client{BaseURL: srv.URL, APIKey: "test", Model: "mock"}, OnEvent: func(e Event) {
		if e.Kind == EventStepRetry {
			cancel()
		}
	}}
	_, _, err := cfg.Summarize(ctx, []llm.Message{{Role: "user", Content: "task"}}, nil)
	if err == nil || atomic.LoadInt32(calls) != 1 {
		t.Fatalf("cancelled summary retried: error = %v, calls = %d", err, atomic.LoadInt32(calls))
	}
}

func TestSummarizeRejectsTruncatedSummaryWithoutRetry(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, `data: {"choices":[{"delta":{"content":"partial"},"finish_reason":"length"}]}`+"\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()
	cfg := &Config{Client: &llm.Client{BaseURL: srv.URL, APIKey: "test", Model: "mock"}}
	_, _, err := cfg.Summarize(context.Background(), []llm.Message{{Role: "user", Content: "task"}}, nil)
	if err == nil || !strings.Contains(err.Error(), "truncated") || calls.Load() != 1 {
		t.Fatalf("truncated summary = %v, calls = %d", err, calls.Load())
	}
}

func TestBuildCompactPromptHasSevenSections(t *testing.T) {
	history := []llm.Message{
		{Role: "user", Content: "add a test"},
		{Role: "assistant", Content: "done", ToolCalls: []llm.ToolCall{{ID: "1", Function: llm.FunctionCall{Name: "write", Arguments: "{}"}}}},
		{Role: "tool", Content: "created test.go", ToolCallID: "1"},
	}
	prompt := testCompactPrompt(t, history, nil)
	for _, section := range []string{
		"1. Task Overview", "2. Progress", "3. Technical Context & Decisions",
		"4. Errors & Fixes", "5. Active Context", "6. Next Steps", "7. Commitments & Constraints",
	} {
		if !strings.Contains(prompt, section) {
			t.Fatalf("missing section %q", section)
		}
	}
	for _, want := range []string{"add a test", "done", "write", "created test.go"} {
		if !strings.Contains(prompt, want) {
			t.Fatalf("history content %q missing from prompt", want)
		}
	}
}

func TestBuildCompactPromptTruncatesToolResults(t *testing.T) {
	history := []llm.Message{
		{Role: "tool", Content: strings.Repeat("x", 2000), ToolCallID: "1"},
	}
	prompt := testCompactPrompt(t, history, nil)
	if strings.Contains(prompt, strings.Repeat("x", 2000)) {
		t.Fatal("tool result was not truncated in the summary prompt")
	}
	if !strings.Contains(prompt, "truncated in this summary request only") {
		t.Fatal("truncation marker missing")
	}
}

// Phase 4: session_before_compact extras go after section 7 and
// before the conversation, so a plugin steers what the summary
// keeps without replacing it.
func TestBuildCompactPromptExtrasPosition(t *testing.T) {
	history := []llm.Message{{Role: "user", Content: "do the thing"}}
	extras := []string{
		"[plugin plan] Keep the current plan in the summary.",
		"[plugin todo] Keep the open todos.",
	}
	prompt := testCompactPrompt(t, history, extras)
	sec7 := strings.Index(prompt, "7. Commitments & Constraints")
	extra := strings.Index(prompt, "Additional instructions from plugins:")
	first := strings.Index(prompt, "[plugin plan]")
	second := strings.Index(prompt, "[plugin todo]")
	conv := strings.Index(prompt, "--- conversation ---")
	if sec7 < 0 || extra < 0 || first < 0 || second < 0 || conv < 0 {
		t.Fatalf("prompt missing a block:\n%s", prompt)
	}
	if !(sec7 < extra && extra < first && first < second && second < conv) {
		t.Fatalf("extras out of order (want section 7, extras block, plan, todo, conversation):\n%s", prompt)
	}
}

func TestBuildCompactPromptNoExtrasBlock(t *testing.T) {
	history := []llm.Message{{Role: "user", Content: "do the thing"}}
	if prompt := testCompactPrompt(t, history, nil); strings.Contains(prompt, "Additional instructions") {
		t.Fatalf("extras block present with no extras:\n%s", prompt)
	}
	if prompt := testCompactPrompt(t, history, []string{}); strings.Contains(prompt, "Additional instructions") {
		t.Fatalf("extras block present with empty extras:\n%s", prompt)
	}
}

func testCompactPrompt(t *testing.T, history []llm.Message, extras []string) string {
	t.Helper()
	prompt, err := BuildCompactPrompt(history, extras)
	if err != nil {
		t.Fatal(err)
	}
	return prompt
}

func TestSummaryRequestHasIndependentBound(t *testing.T) {
	history := []llm.Message{{Role: "user", Kind: "checkpoint", Content: `{"version":1}`}}
	for i := 0; i < 10000; i++ {
		history = append(history, llm.Message{Role: "assistant", Content: strings.Repeat("x", 1000)})
	}
	history = append(history, llm.Message{Role: "tool", Content: "HEAD ERROR" + strings.Repeat("中", 10000) + "TAIL ERROR"})
	prompt, err := buildCompactPrompt(history, nil, 12000)
	if err != nil || len(prompt) > 12000 || !utf8.ValidString(prompt) || !strings.Contains(prompt, "TAIL ERROR") || !strings.Contains(prompt, "omitted") {
		t.Fatalf("unbounded or incomplete narration: bytes=%d err=%v", len(prompt), err)
	}
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var request struct {
			Messages []llm.Message `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Error(err)
		}
		if n := estimatePromptTokens(request.Messages, nil); n > 2800 {
			t.Errorf("summary sent over budget: %d", n)
		}
		fmt.Fprint(w, textSSE("<summary>summary</summary>"))
	}))
	defer srv.Close()
	cfg := &Config{ContextLimit: 4000, Client: &llm.Client{BaseURL: srv.URL, Model: "mock", APIKey: "test", MaxTokens: 500}}
	if _, _, err := cfg.Summarize(context.Background(), history, nil); err != nil {
		t.Fatal(err)
	}
	if _, _, err := cfg.Summarize(context.Background(), history, []string{strings.Repeat("x", 12000)}); err == nil || calls.Load() != 1 {
		t.Fatalf("oversized extras called provider: %v calls=%d", err, calls.Load())
	}
	mandatory := []llm.Message{{Role: "user", Kind: "checkpoint", Content: strings.Repeat("x", 12000)}}
	if _, _, err := cfg.Summarize(context.Background(), mandatory, nil); err == nil || calls.Load() != 1 {
		t.Fatalf("oversized mandatory state called provider: %v calls=%d", err, calls.Load())
	}
}

func TestSummaryCannotDropSourcesWithoutStructuredFacts(t *testing.T) {
	history := []llm.Message{{Role: "user", Kind: "task", Content: strings.Repeat("preserve every instruction ", 1000)}}
	before := history[0].Content
	cfg := &Config{ContextLimit: 1000, Client: &llm.Client{MaxTokens: 100}}
	if _, _, err := cfg.Summarize(context.Background(), history, nil); err == nil || !strings.Contains(err.Error(), "input budget") {
		t.Fatalf("unprotected source text silently clipped: %v", err)
	}
	if history[0].Content != before {
		t.Fatal("failed summary changed source history")
	}
}

func TestSummaryReservesAnthropicDefaultOutput(t *testing.T) {
	cfg := &Config{ContextLimit: 16000, Client: &llm.Client{API: "anthropic"}}
	if _, _, err := cfg.Summarize(context.Background(), nil, nil); err == nil || !strings.Contains(err.Error(), "no context input budget") {
		t.Fatalf("default output budget was not reserved before dispatch: %v", err)
	}
}

func TestClampOutputLimit(t *testing.T) {
	cases := []struct {
		name         string
		maxTokens    int
		contextLimit int
		want         int
	}{
		{"equal 4m window", 4194304, 4194304, 1258292},
		{"normal below window", 65536, 983040, 65536},
		{"default exceeds small window", 16384, 16000, 4800},
		{"leaves too little input", 3900, 4000, 1200},
		{"non-positive unchanged", 0, 128000, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := ClampOutputLimit(tc.maxTokens, tc.contextLimit); got != tc.want {
				t.Fatalf("ClampOutputLimit(%d, %d) = %d, want %d", tc.maxTokens, tc.contextLimit, got, tc.want)
			}
		})
	}
}

func forkCompactTextSSE(api, text string, promptTokens, completionTokens int) string {
	total := promptTokens + completionTokens
	switch api {
	case "chat":
		chunk, _ := json.Marshal(map[string]any{
			"choices": []any{map[string]any{"delta": map[string]any{"content": text}, "finish_reason": "stop"}},
			"usage":   map[string]any{"prompt_tokens": promptTokens, "completion_tokens": completionTokens, "total_tokens": total},
		})
		return fmt.Sprintf("data: %s\n\ndata: [DONE]\n\n", chunk)
	case "responses":
		delta, _ := json.Marshal(map[string]any{"type": "response.output_text.delta", "delta": text})
		done, _ := json.Marshal(map[string]any{
			"type": "response.completed",
			"response": map[string]any{
				"output": []any{},
				"usage":  map[string]any{"input_tokens": promptTokens, "output_tokens": completionTokens, "total_tokens": total},
			},
		})
		return fmt.Sprintf("data: %s\n\ndata: %s\n\n", delta, done)
	case "anthropic":
		start, _ := json.Marshal(map[string]any{
			"type":    "message_start",
			"message": map[string]any{"usage": map[string]any{"input_tokens": promptTokens, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}},
		})
		delta, _ := json.Marshal(map[string]any{"type": "content_block_delta", "index": 0, "delta": map[string]any{"type": "text_delta", "text": text}})
		msgDelta, _ := json.Marshal(map[string]any{
			"type":  "message_delta",
			"delta": map[string]any{"stop_reason": "end_turn"},
			"usage": map[string]any{"output_tokens": completionTokens},
		})
		return fmt.Sprintf("data: %s\n\n", start) +
			"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
			fmt.Sprintf("data: %s\n\n", delta) +
			"data: {\"type\":\"content_block_stop\",\"index\":0}\n\n" +
			fmt.Sprintf("data: %s\n\n", msgDelta) +
			"data: {\"type\":\"message_stop\"}\n\n"
	default:
		panic("unsupported api: " + api)
	}
}

func TestForkCompactionPreservesWirePrefixAcrossAPIs(t *testing.T) {
	for _, api := range []string{"chat", "responses", "anthropic"} {
		t.Run(api, func(t *testing.T) {
			var bodies []string
			call := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				b, _ := io.ReadAll(r.Body)
				bodies = append(bodies, string(b))
				w.Header().Set("Content-Type", "text/event-stream")
				call++
				switch call {
				case 1:
					fmt.Fprint(w, forkCompactTextSSE(api, "first reply", 1000, 20))
				case 2:
					fmt.Fprint(w, forkCompactTextSSE(api, "<summary>1. Goal\nShip it.</summary>", 1100, 40))
				default:
					fmt.Fprint(w, forkCompactTextSSE(api, "unexpected", 10, 5))
				}
			}))
			defer srv.Close()

			var traces []llm.RequestTrace
			defs := []llm.ToolDef{llm.Tool("read", "Read a file.", `{"type":"object","properties":{"path":{"type":"string"}}}`)}
			cfg := &Config{
				Client: &llm.Client{
					BaseURL: srv.URL, APIKey: "test", Model: "mock", API: api,
					PromptCacheKey: "sess-fork-" + api, MaxTokens: 2048,
				},
				System:        "You are a careful coding agent.",
				Tools:         defs,
				ContextLimit:  100000,
				TraceRequests: true,
				OnEvent: func(e Event) {
					if e.Request != nil {
						traces = append(traces, *e.Request)
					}
				},
			}
			// Mirror production Runner.compactHistory: forward ctx + plugin extras to Summarize.
			cfg.CompactHistory = func(ctx context.Context, history []llm.Message) (string, llm.Usage, error) {
				return cfg.Summarize(ctx, history, []string{"[plugin keep] Preserve the migration plan."})
			}

			task := llm.Message{Role: "user", Kind: "task", Content: "implement feature X"}
			reply, _, err := cfg.Run(context.Background(), []llm.Message{task})
			if err != nil || reply != "first reply" || len(traces) != 1 {
				t.Fatalf("turn 1 failed: reply=%q err=%v traces=%d", reply, err, len(traces))
			}

			history := []llm.Message{task, {Role: "assistant", Content: reply}}
			out, usage, err := cfg.Compact(context.Background(), history)
			if err != nil {
				t.Fatalf("Compact failed: %v", err)
			}
			if len(traces) != 2 {
				t.Fatalf("traces=%d want 2", len(traces))
			}
			if traces[1].SystemChanged || traces[1].SystemHash != traces[0].SystemHash {
				t.Fatalf("fork compaction changed SystemHash: prev=%s got=%s", traces[0].SystemHash, traces[1].SystemHash)
			}
			if traces[1].ToolsChanged || traces[1].ToolsHash != traces[0].ToolsHash {
				t.Fatalf("fork compaction changed ToolsHash: prev=%s got=%s", traces[0].ToolsHash, traces[1].ToolsHash)
			}
			if traces[1].Relation != "append" || traces[1].SharedMessages != len(traces[0].MessageHashes) {
				t.Fatalf("fork compaction did not append onto live prefix: trace=%+v prevLen=%d", traces[1], len(traces[0].MessageHashes))
			}
			if !strings.Contains(bodies[1], "Do NOT call any tools") || !strings.Contains(bodies[1], "[plugin keep] Preserve the migration plan.") {
				t.Fatalf("fork compaction request missing instruction or extras: %s", bodies[1])
			}
			if usage.PromptTokens != 1100 || usage.CompletionTokens != 40 {
				t.Fatalf("unexpected compaction usage: %+v", usage)
			}
			foundSummary := false
			for _, m := range out {
				if m.Kind == "summary" && strings.Contains(m.Content, "Ship it.") {
					foundSummary = true
				}
			}
			if !foundSummary {
				t.Fatalf("compacted output missing fork summary: %+v", out)
			}
		})
	}
}

func TestForkCompactionInLoopPreservesWirePrefix(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "f.txt"), []byte("hello"), 0600); err != nil {
		t.Fatal(err)
	}
	var bodies []string
	var traces []llm.RequestTrace
	call := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		bodies = append(bodies, string(b))
		w.Header().Set("Content-Type", "text/event-stream")
		call++
		switch call {
		case 1:
			// Step 1: request a read tool call and report prompt_tokens over the 70% trigger
			// (7500 >= 7000) while still below hard input limit (10000 - 1000 = 9000).
			fmt.Fprint(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"read","arguments":"{\"path\":\"f.txt\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":7500,"completion_tokens":10,"total_tokens":7510}}`+"\n\ndata: [DONE]\n\n")
		case 2:
			// Step 2 pre-call compaction: forked summary call!
			fmt.Fprint(w, forkCompactTextSSE("chat", "<summary>1. Goal\nRead f.txt.</summary>", 7600, 30))
		default:
			// Step 2 post-compaction LLM call.
			fmt.Fprint(w, forkCompactTextSSE("chat", "all done", 400, 10))
		}
	}))
	defer srv.Close()

	cfg := &Config{
		Client:        &llm.Client{BaseURL: srv.URL, APIKey: "test", Model: "mock", MaxTokens: 1000, PromptCacheKey: "in-loop-fork"},
		Exec:          &tools.Executor{Root: root},
		System:        "In-loop system prompt.",
		Tools:         []llm.ToolDef{llm.Tool("read", "Read a file.", `{"type":"object","properties":{"path":{"type":"string"}}}`)},
		Mode:          "auto",
		ContextLimit:  10000,
		TraceRequests: true,
		OnEvent: func(e Event) {
			if e.Request != nil {
				traces = append(traces, *e.Request)
			}
		},
	}
	answer, _, err := cfg.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "read f.txt"}})
	if err != nil || answer != "all done" || len(traces) != 3 {
		t.Fatalf("Run failed: answer=%q err=%v traces=%d", answer, err, len(traces))
	}
	// Trace 1 is the forked compaction call right after Trace 0 (Step 1).
	if traces[1].SystemChanged || traces[1].ToolsChanged || traces[1].Relation != "append" || traces[1].SharedMessages != len(traces[0].MessageHashes) {
		t.Fatalf("in-loop fork compaction broke cache prefix: trace0=%+v trace1=%+v", traces[0], traces[1])
	}
	if !strings.Contains(bodies[1], "Context compaction requested") {
		t.Fatalf("call 2 was not fork compaction: %s", bodies[1])
	}
}

func TestForkCompactionFallsBackOnToolCallEmptyTextAndProviderError(t *testing.T) {
	cases := []struct {
		name             string
		forkResp         func(w http.ResponseWriter)
		wantPromptTokens int
		wantCompTokens   int
	}{
		{
			name: "tool_call",
			forkResp: func(w http.ResponseWriter) {
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"read","arguments":"{}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":500,"completion_tokens":20,"total_tokens":520}}`+"\n\ndata: [DONE]\n\n")
			},
			wantPromptTokens: 700,
			wantCompTokens:   50,
		},
		{
			name: "empty_text",
			forkResp: func(w http.ResponseWriter) {
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, forkCompactTextSSE("chat", "   \n\t ", 400, 5))
			},
			wantPromptTokens: 600,
			wantCompTokens:   35,
		},
		{
			name: "truncated",
			forkResp: func(w http.ResponseWriter) {
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, `data: {"choices":[{"delta":{"content":"partial"},"finish_reason":"length"}],"usage":{"prompt_tokens":300,"completion_tokens":15,"total_tokens":315}}`+"\n\ndata: [DONE]\n\n")
			},
			wantPromptTokens: 500,
			wantCompTokens:   45,
		},
		{
			name: "context_overflow",
			forkResp: func(w http.ResponseWriter) {
				w.WriteHeader(http.StatusBadRequest)
				fmt.Fprint(w, `{"error":{"code":"context_length_exceeded","message":"context window exceeded"}}`)
			},
			wantPromptTokens: 200,
			wantCompTokens:   30,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var bodies []string
			call := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				b, _ := io.ReadAll(r.Body)
				bodies = append(bodies, string(b))
				call++
				if call == 1 {
					tc.forkResp(w)
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, forkCompactTextSSE("chat", "<summary>fallback summary text</summary>", 200, 30))
			}))
			defer srv.Close()

			cfg := &Config{
				Client:       &llm.Client{BaseURL: srv.URL, APIKey: "test", Model: "mock", MaxTokens: 1000},
				System:       "Live agent system prompt.",
				Tools:        []llm.ToolDef{llm.Tool("read", "Read a file.", `{"type":"object"}`)},
				ContextLimit: 50000,
			}
			liveMsgs := []llm.Message{
				{Role: "system", Content: cfg.System},
				{Role: "user", Kind: "task", Content: "solve problem"},
				{Role: "assistant", Content: "working on it"},
			}
			summary, usage, err := cfg.Summarize(context.Background(), liveMsgs, []string{"[plugin note] keep details"})
			if err != nil {
				t.Fatalf("Summarize fallback failed: %v", err)
			}
			if summary != "fallback summary text" {
				t.Fatalf("summary = %q, want fallback summary text", summary)
			}
			if len(bodies) != 2 {
				t.Fatalf("calls = %d, want 2 (fork + flat fallback)", len(bodies))
			}
			if !strings.Contains(bodies[0], "Live agent system prompt.") || !strings.Contains(bodies[0], `"tools"`) {
				t.Fatalf("call 1 was not forked call: %s", bodies[0])
			}
			if !strings.Contains(bodies[1], "compact conversation summaries") || strings.Contains(bodies[1], `"tools"`) || !strings.Contains(bodies[1], "[plugin note] keep details") {
				t.Fatalf("call 2 was not toolless flattened fallback: %s", bodies[1])
			}
			if usage.PromptTokens != tc.wantPromptTokens || usage.CompletionTokens != tc.wantCompTokens {
				t.Fatalf("usage = %+v, want prompt=%d completion=%d", usage, tc.wantPromptTokens, tc.wantCompTokens)
			}
		})
	}
}

func TestForkCompactionShrinksOldResultsToFitInputBudget(t *testing.T) {
	for name, tc := range map[string]struct {
		narration string
		wantFork  bool
	}{
		// A large tool output (~13,300 bytes, ~4,400 tokens) pushes the live
		// fork over hardInputLimit (3000 tokens); shortening it fits.
		"shrinks tool results": {"read complete", true},
		// Narration cannot be shortened, so the flat summary takes over.
		"falls back to flat": {"read complete " + strings.Repeat("n", 12000), false},
	} {
		t.Run(name, func(t *testing.T) {
			var bodies []string
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				b, _ := io.ReadAll(r.Body)
				bodies = append(bodies, string(b))
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, forkCompactTextSSE("chat", "<summary>summary</summary>", 100, 20))
			}))
			defer srv.Close()
			cfg := &Config{
				Client:       &llm.Client{BaseURL: srv.URL, APIKey: "test", Model: "mock", MaxTokens: 1000},
				System:       "Live system prompt.",
				Tools:        []llm.ToolDef{llm.Tool("read", "Read a file.", `{"type":"object"}`)},
				ContextLimit: 4000,
			}
			history := []llm.Message{
				{Role: "user", Kind: "task", Content: "short task"},
				{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "c1", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{"path":"big.txt"}`}}}},
				{Role: "tool", ToolCallID: "c1", Content: strings.Repeat("file contents line\n", 700)},
				{Role: "assistant", Content: tc.narration},
			}
			out, _, err := cfg.Compact(context.Background(), history)
			if err != nil {
				t.Fatalf("Compact failed: %v", err)
			}
			if len(bodies) != 1 || len(out) == 0 {
				t.Fatalf("calls = %d, out = %d; want one summary request", len(bodies), len(out))
			}
			fork := strings.Contains(bodies[0], `"tools"`) && strings.Contains(bodies[0], "for the summary request only")
			flat := strings.Contains(bodies[0], "compact conversation summaries")
			if fork != tc.wantFork || flat == tc.wantFork {
				t.Fatalf("fork=%v flat=%v, want fork=%v: %.400s", fork, flat, tc.wantFork, bodies[0])
			}
		})
	}
}

func TestForkCompactionPreservesUntrustedMaskingAndCustomCompactHistory(t *testing.T) {
	t.Run("untrusted_workspace", func(t *testing.T) {
		t.Setenv("HOME", t.TempDir())
		t.Setenv("USERPROFILE", t.TempDir())
		id, err := workspace.Identify(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(id.Path, "AGENTS.md"), []byte("SECRET-UNTRUSTED-GUIDANCE"), 0600); err != nil {
			t.Fatal(err)
		}
		var bodies []string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			b, _ := io.ReadAll(r.Body)
			bodies = append(bodies, string(b))
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, forkCompactTextSSE("chat", "<summary>safe summary</summary>", 100, 10))
		}))
		defer srv.Close()

		trustedCfg := &Config{Exec: &tools.Executor{Root: id.Path, Guidance: guidance.ForWorkspace(id)}}
		snap, err := trustedCfg.Exec.Guidance.Resolve(context.Background(), "")
		if err != nil {
			t.Fatal(err)
		}
		guideMsg := trustedCfg.newGuidanceTurn().renderGuidance(snap, snap.Root, maxGuidancePreviewBytes)

		// Now workspace is untrusted (!GuidanceEnabled()): forked compaction must mask guidance.
		untrustedCfg := &Config{
			Client:       &llm.Client{BaseURL: srv.URL, APIKey: "test", Model: "mock", MaxTokens: 1000},
			Exec:         &tools.Executor{Root: id.Path, UntrustedWorkspace: true},
			System:       "Live system prompt.",
			ContextLimit: 50000,
		}
		history := []llm.Message{
			{Role: "user", Kind: "task", Content: "work"},
			guideMsg,
			{Role: "assistant", Content: "done"},
		}
		if _, _, err := untrustedCfg.Compact(context.Background(), history); err != nil {
			t.Fatalf("Compact failed: %v", err)
		}
		if len(bodies) != 1 || strings.Contains(bodies[0], "SECRET-UNTRUSTED-GUIDANCE") || !strings.Contains(bodies[0], "[Earlier project guidance is unavailable in this workspace.]") {
			t.Fatalf("untrusted fork compaction leaked or failed to mask guidance: %v", bodies)
		}
	})

	t.Run("foreign_workspace_guidance", func(t *testing.T) {
		t.Setenv("HOME", t.TempDir())
		t.Setenv("USERPROFILE", t.TempDir())
		firstID, err := workspace.Identify(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		secondID, err := workspace.Identify(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(firstID.Path, "AGENTS.md"), []byte("FOREIGN-WORKSPACE-SECRET"), 0600); err != nil {
			t.Fatal(err)
		}
		firstCfg := &Config{Exec: &tools.Executor{Root: firstID.Path, Guidance: guidance.ForWorkspace(firstID)}}
		snap, err := firstCfg.Exec.Guidance.Resolve(context.Background(), "")
		if err != nil {
			t.Fatal(err)
		}
		foreignGuide := firstCfg.newGuidanceTurn().renderGuidance(snap, snap.Root, maxGuidancePreviewBytes)

		var bodies []string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			b, _ := io.ReadAll(r.Body)
			bodies = append(bodies, string(b))
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, forkCompactTextSSE("chat", "<summary>rebound summary</summary>", 100, 10))
		}))
		defer srv.Close()

		secondCfg := &Config{
			Client:       &llm.Client{BaseURL: srv.URL, APIKey: "test", Model: "mock", MaxTokens: 1000},
			Exec:         &tools.Executor{Root: secondID.Path, Guidance: guidance.ForWorkspace(secondID)},
			System:       "Live system prompt.",
			ContextLimit: 50000,
		}
		history := []llm.Message{
			{Role: "user", Kind: "task", Content: "work"},
			foreignGuide,
			{Role: "assistant", Content: "done"},
		}
		if _, _, err := secondCfg.Compact(context.Background(), history); err != nil {
			t.Fatalf("Compact failed: %v", err)
		}
		if len(bodies) != 1 || strings.Contains(bodies[0], "FOREIGN-WORKSPACE-SECRET") {
			t.Fatalf("foreign workspace guidance leaked into forked compaction: %v", bodies)
		}
	})

	t.Run("custom_compact_history_hook", func(t *testing.T) {
		var httpCalls atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			httpCalls.Add(1)
			fmt.Fprint(w, forkCompactTextSSE("chat", "unexpected", 10, 5))
		}))
		defer srv.Close()

		hookCalled := false
		cfg := &Config{
			Client:       &llm.Client{BaseURL: srv.URL, APIKey: "test", Model: "mock"},
			System:       "Live system prompt.",
			ContextLimit: 50000,
			CompactHistory: func(_ context.Context, _ []llm.Message) (string, llm.Usage, error) {
				hookCalled = true
				return "custom hook summary", llm.Usage{PromptTokens: 7, CompletionTokens: 3, TotalTokens: 10}, nil
			},
		}
		out, usage, err := cfg.Compact(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "work"}})
		if err != nil || !hookCalled || httpCalls.Load() != 0 || usage.TotalTokens != 10 {
			t.Fatalf("custom CompactHistory did not take precedence: err=%v hook=%v httpCalls=%d usage=%+v", err, hookCalled, httpCalls.Load(), usage)
		}
		if !strings.Contains(out[1].Content, "custom hook summary") {
			t.Fatalf("unexpected summary: %+v", out)
		}
	})
}

func TestForkCompactionFailsFastOnAuthAndExhaustedServerErrors(t *testing.T) {
	for _, tc := range []struct {
		name      string
		status    int
		body      string
		wantCalls int32
		wantErr   bool
	}{
		{"unauthorized_fails_fast", http.StatusUnauthorized, `{"error":{"message":"invalid api key"}}`, 1, true},
		{"rate_limit_does_not_double_retry_in_flat", http.StatusTooManyRequests, `{"error":{"message":"rate limited"}}`, 2, true},
		{"server_error_does_not_double_retry_in_flat", http.StatusInternalServerError, `{"error":{"message":"upstream down"}}`, 2, true},
		{"bad_request_falls_back_to_flat", http.StatusBadRequest, `{"error":{"message":"unsupported block"}}`, 2, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				n := calls.Add(1)
				if tc.wantErr || n == 1 {
					w.Header().Set("Retry-After", "0")
					w.WriteHeader(tc.status)
					fmt.Fprint(w, tc.body)
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, forkCompactTextSSE("chat", "<summary>flat fallback ok</summary>", 100, 20))
			}))
			defer srv.Close()

			cfg := &Config{
				Client:         &llm.Client{BaseURL: srv.URL, APIKey: "test", Model: "mock", MaxTokens: 1000},
				System:         "Live agent system prompt.",
				Tools:          []llm.ToolDef{llm.Tool("read", "Read a file.", `{"type":"object"}`)},
				ContextLimit:   50000,
				MaxLLMAttempts: 2,
			}
			liveMsgs := []llm.Message{
				{Role: "system", Content: cfg.System},
				{Role: "user", Kind: "task", Content: "work"},
				{Role: "assistant", Content: "in progress"},
			}
			summary, _, err := cfg.Summarize(context.Background(), liveMsgs, nil)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got summary=%q", summary)
				}
				if calls.Load() != tc.wantCalls {
					t.Fatalf("calls = %d, want %d (must not repeat retry budget in flat fallback)", calls.Load(), tc.wantCalls)
				}
				if tc.wantCalls > 1 && !strings.Contains(err.Error(), "after 2 attempts") {
					t.Fatalf("expected attempt count in error, got %v", err)
				}
			} else {
				if err != nil || summary != "flat fallback ok" || calls.Load() != tc.wantCalls {
					t.Fatalf("expected flat fallback success, got summary=%q err=%v calls=%d", summary, err, calls.Load())
				}
			}
		})
	}
}

func TestForkAndFlatCompactionShareUnifiedSevenSections(t *testing.T) {
	instr := buildForkCompactInstruction([]string{"[plugin] keep todos"}, turnActive)
	for _, section := range []string{
		"1. Task Overview", "2. Progress", "3. Technical Context & Decisions",
		"4. Errors & Fixes", "5. Active Context", "6. Next Steps", "7. Commitments & Constraints",
		"[plugin] keep todos",
	} {
		if !strings.Contains(instr, section) {
			t.Fatalf("fork compact instruction missing %q:\n%s", section, instr)
		}
	}
}

func TestSummarizeFlatLowersHighReasoningEffort(t *testing.T) {
	var seenEffort string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		if v, ok := body["reasoning_effort"].(string); ok {
			seenEffort = v
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, forkCompactTextSSE("chat", "<summary>compact brief</summary>", 100, 20))
	}))
	defer srv.Close()

	cfg := &Config{
		Client:       &llm.Client{BaseURL: srv.URL, APIKey: "test", Model: "mock", Effort: "high", MaxTokens: 1000},
		ContextLimit: 50000,
	}
	summary, _, err := cfg.Summarize(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "work"}}, nil)
	if err != nil || summary != "compact brief" {
		t.Fatalf("Summarize failed: summary=%q err=%v", summary, err)
	}
	if seenEffort != "low" {
		t.Fatalf("flat summary reasoning_effort = %q, want low", seenEffort)
	}
	if cfg.Client.Effort != "high" {
		t.Fatalf("Summarize mutated cfg.Client.Effort to %q, want high", cfg.Client.Effort)
	}
}

func TestSupersededBaselineHiddenFromPromptViewButRestoredOnRollback(t *testing.T) {
	cfg := &Config{
		ContextLimit: DefaultContextLimit,
		CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
			return "concise brief", llm.Usage{PromptTokens: 50, CompletionTokens: 15, TotalTokens: 65}, nil
		},
	}
	history := []llm.Message{
		{Role: "user", Kind: "task", Content: "first-turn-constraint-UNIQUE-A"},
		{Role: "assistant", Content: "settled decision A"},
		{Role: "user", Kind: "task", Content: "second-turn-task-UNIQUE-B"},
		{Role: "assistant", Content: "settled decision B"},
	}
	compacted, _, err := cfg.Compact(context.Background(), history)
	if err != nil {
		t.Fatalf("Compact failed: %v", err)
	}
	// Raw compacted slice MUST keep baseline checkpoint before task for /rollback.
	if len(compacted) < 4 || compacted[0].Kind != "checkpoint" || compacted[1].Kind != "task" || compacted[3].Kind != "checkpoint" {
		t.Fatalf("unexpected raw compacted shape: %+v", compacted)
	}
	// promptView and promptViewCache MUST omit the superseded baseline checkpoint.
	full := append([]llm.Message{{Role: "system", Content: "sys"}}, compacted...)
	pv := cfg.promptView(full)
	cpCount := 0
	for _, m := range pv {
		if m.Kind == "checkpoint" {
			cpCount++
			if !strings.Contains(m.Content, "second-turn-task-UNIQUE-B") {
				t.Fatalf("promptView kept wrong checkpoint: %s", m.Content)
			}
		}
	}
	if cpCount != 1 {
		t.Fatalf("promptView sent %d checkpoints to LLM, want 1 (baseline must be omitted)", cpCount)
	}
	// estimateRepairedPromptStats MUST match estimatePromptStats(promptViewRepaired).
	gotBytes, gotImgs := estimateRepairedPromptStats(full, cfg.Tools, cfg.Exec.GuidanceEnabled())
	wantBytes, wantImgs := estimatePromptStats(cfg.promptViewRepaired(full), cfg.Tools)
	if gotBytes != wantBytes || gotImgs != wantImgs {
		t.Fatalf("estimateRepairedPromptStats = (%d, %d), want (%d, %d)", gotBytes, gotImgs, wantBytes, wantImgs)
	}
	// Incremental promptViewCache MUST agree with promptView across appends.
	var cache promptViewCache
	v1 := cache.render(cfg, full)
	if len(v1) != len(pv) {
		t.Fatalf("cache len=%d want %d", len(v1), len(pv))
	}
	extended := append(append([]llm.Message(nil), full...), llm.Message{Role: "assistant", Content: "next reply"})
	v2 := cache.render(cfg, extended)
	if wantV2 := cfg.promptView(extended); len(v2) != len(wantV2) {
		t.Fatalf("incremental cache len=%d want %d", len(v2), len(wantV2))
	}
	// After /rollback 1 drops the active turn, baseline becomes the ONLY checkpoint
	// and promptView MUST immediately include it again!
	rolledBack := compacted[:1]
	rbView := cfg.promptView(append([]llm.Message{{Role: "system", Content: "sys"}}, rolledBack...))
	rbCP := 0
	for _, m := range rbView {
		if m.Kind == "checkpoint" {
			rbCP++
			if !strings.Contains(m.Content, "first-turn-constraint-UNIQUE-A") || strings.Contains(m.Content, "second-turn-task-UNIQUE-B") {
				t.Fatalf("rolled-back baseline content wrong: %s", m.Content)
			}
		}
	}
	if rbCP != 1 {
		t.Fatalf("promptView after rollback sent %d checkpoints, want 1", rbCP)
	}
}

func TestBudgetScaledCheckpointPreventsContextOverflow(t *testing.T) {
	// 32k context window (trigger budget = 22,400 tokens -> preferred checkpoint
	// budget = 16,800 bytes). Without budget scaling, 100 KiB of artifacts and
	// assistant tool narration would remain under checkpoint.MaxBytes (256 KiB)
	// and fail commitCheckpointNamed with "preserved checkpoint exceeds context input budget".
	cfg := &Config{
		ContextLimit: 32000,
		System:       "You are a coding agent.",
		CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
			return "compact summary", llm.Usage{PromptTokens: 100, CompletionTokens: 20, TotalTokens: 120}, nil
		},
	}
	history := []llm.Message{{Role: "user", Kind: "task", Content: "refactor module"}}
	for i := range 120 {
		id := fmt.Sprintf("c%d", i)
		path := fmt.Sprintf("pkg/sub/file-%03d-%s.go", i, strings.Repeat("p", 350))
		history = append(history,
			llm.Message{
				Role:    "assistant",
				Content: fmt.Sprintf("TOOL-PREAMBLE-%03d: %s", i, strings.Repeat("let me inspect ", 30)),
				ToolCalls: []llm.ToolCall{{
					ID:       id,
					Type:     "function",
					Function: llm.FunctionCall{Name: "edit", Arguments: fmt.Sprintf(`{"path":%q}`, path)},
				}},
			},
			llm.Message{Role: "tool", ToolCallID: id, Content: "ok"},
		)
	}
	history = append(history, llm.Message{Role: "assistant", Content: "FINAL-DECISION-KEEP"})

	out, _, err := cfg.Compact(context.Background(), history)
	if err != nil {
		t.Fatalf("Compact failed on 32k window with large history: %v", err)
	}
	var cpMsg llm.Message
	for _, m := range out {
		if m.Kind == "checkpoint" {
			cpMsg = m
		}
	}
	if len(cpMsg.Content) > 16800 {
		t.Fatalf("checkpoint size = %d bytes, want <= 16800 (25%% of 32k trigger budget)", len(cpMsg.Content))
	}
	state, err := checkpoint.Decode([]byte(cpMsg.Content))
	if err != nil {
		t.Fatal(err)
	}
	// Intermediate tool-call assistant prose must not pollute state.Decisions,
	// while the final non-tool decision is retained.
	foundFinal := false
	for _, d := range state.Decisions {
		if strings.Contains(d.Content, "TOOL-PREAMBLE-") {
			t.Fatalf("tool-call preamble polluted state.Decisions: %q", d.Content)
		}
		if d.Content == "FINAL-DECISION-KEEP" {
			foundFinal = true
		}
	}
	if !foundFinal {
		t.Fatalf("final non-tool assistant decision was lost: %+v", state.Decisions)
	}
	if cfg.LastCompactStats == nil || cfg.LastCompactStats.AfterTokens >= cfg.contextBudget() {
		t.Fatalf("unexpected LastCompactStats: %+v", cfg.LastCompactStats)
	}
}

func TestPruneCheckpointPrioritizesSupersededReads(t *testing.T) {
	// Unique earlier read (must survive when evicting superseded read satisfies reclaim target).
	uniqueContent := "UNIQUE-ARCH-" + strings.Repeat("a", 600)
	// Earlier read of target.go (superseded by later edit of target.go).
	staleContent := "STALE-TARGET-" + strings.Repeat("b", 9000)

	msgs := []llm.Message{
		{Role: "system", Content: "sys"},
		{Role: "user", Content: "refactor target.go"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "c1", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{"path":"arch.md"}`}}}},
		{Role: "tool", ToolCallID: "c1", Content: uniqueContent},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "c2", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{"path":"target.go"}`}}}},
		{Role: "tool", ToolCallID: "c2", Content: staleContent},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "c3", Type: "function", Function: llm.FunctionCall{Name: "edit", Arguments: `{"path":"target.go","old_text":"x","new_text":"y"}`}}}},
		{Role: "tool", ToolCallID: "c3", Content: "edited target.go"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "c4", Type: "function", Function: llm.FunctionCall{Name: "bash", Arguments: `{"command":"go test"}`}}}},
		{Role: "tool", ToolCallID: "c4", Content: "ok"},
	}

	// Context limit chosen so reclaimTarget (35% of 70% budget) is met after
	// pruning only the superseded read of target.go, preserving arch.md.
	cfg := &Config{ContextLimit: 5000}
	pruned, count, ok := cfg.pruneCheckpointWithStats(msgs, nil)
	if !ok {
		t.Fatal("expected pruneCheckpointWithStats to succeed")
	}
	if count != 1 {
		t.Fatalf("expected exactly 1 pruned message (superseded read), got %d", count)
	}
	if pruned[3].Content != uniqueContent {
		t.Fatalf("unique earlier read arch.md was unexpectedly pruned: %q", pruned[3].Content)
	}
	if !strings.Contains(pruned[5].Content, "superseded by later edit") {
		t.Fatalf("expected superseded read placeholder for target.go, got %q", pruned[5].Content)
	}
}

func TestPruneCheckpointDefaultWindowReadDoesNotSupersedeOffsetWindow(t *testing.T) {
	// Earlier unique offset-window read of big.go; a later default
	// read returns only the first window (footer present), so it
	// must not supersede the offset window. A separate stale read
	// superseded by an edit provides the reclaim, as in
	// TestPruneCheckpointPrioritizesSupersededReads.
	windowContent := "WINDOW-BIG-" + strings.Repeat("w", 600)
	defaultContent := "1\tfirst\n" + strings.Repeat("d", 500) + "\n[showing lines 1-2000; more lines follow, use offset=2001 to continue]\n"
	staleContent := "STALE-TARGET-" + strings.Repeat("b", 9000)
	msgs := []llm.Message{
		{Role: "system", Content: "sys"},
		{Role: "user", Content: "inspect big.go"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "c1", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{"path":"big.go","offset":3000,"limit":20}`}}}},
		{Role: "tool", ToolCallID: "c1", Content: windowContent},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "c2", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{"path":"big.go"}`}}}},
		{Role: "tool", ToolCallID: "c2", Content: defaultContent},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "c3", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{"path":"target.go"}`}}}},
		{Role: "tool", ToolCallID: "c3", Content: staleContent},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "c4", Type: "function", Function: llm.FunctionCall{Name: "edit", Arguments: `{"path":"target.go","old_text":"x","new_text":"y"}`}}}},
		{Role: "tool", ToolCallID: "c4", Content: "edited target.go"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "c5", Type: "function", Function: llm.FunctionCall{Name: "bash", Arguments: `{"command":"go test"}`}}}},
		{Role: "tool", ToolCallID: "c5", Content: "ok"},
	}
	cfg := &Config{ContextLimit: 5000}
	pruned, count, ok := cfg.pruneCheckpointWithStats(msgs, nil)
	if !ok {
		t.Fatal("expected pruneCheckpointWithStats to succeed")
	}
	if pruned[3].Content != windowContent {
		t.Fatalf("offset-window read was pruned as superseded by a default window read: %q", pruned[3].Content)
	}
	if count != 1 || !strings.Contains(pruned[7].Content, "superseded by later edit") {
		t.Fatalf("expected only the stale target.go read pruned, count=%d content=%q", count, pruned[7].Content)
	}
}

func TestPruneCheckpointSmallFileDefaultReadStillSupersedes(t *testing.T) {
	// A later default read whose result has no footer reached EOF
	// (small file), so it still supersedes an earlier read.
	earlierContent := "EARLIER-SMALL-" + strings.Repeat("s", 9000)
	msgs := []llm.Message{
		{Role: "system", Content: "sys"},
		{Role: "user", Content: "inspect small.txt"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "c1", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{"path":"small.txt","offset":5,"limit":10}`}}}},
		{Role: "tool", ToolCallID: "c1", Content: earlierContent},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "c2", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{"path":"small.txt"}`}}}},
		{Role: "tool", ToolCallID: "c2", Content: "1\thello\n2\tworld\n3\t\n"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "c3", Type: "function", Function: llm.FunctionCall{Name: "bash", Arguments: `{"command":"go test"}`}}}},
		{Role: "tool", ToolCallID: "c3", Content: "ok"},
	}
	cfg := &Config{ContextLimit: 5000}
	pruned, count, ok := cfg.pruneCheckpointWithStats(msgs, nil)
	if !ok {
		t.Fatal("expected pruneCheckpointWithStats to succeed")
	}
	if count != 1 || !strings.Contains(pruned[3].Content, "superseded by later read") {
		t.Fatalf("expected earlier read pruned as superseded by later full read, count=%d content=%q", count, pruned[3].Content)
	}
}

func TestReadResultIsPartialWithHookDecoration(t *testing.T) {
	footer := "[showing lines 1-2000; more lines follow, use offset=2001 to continue]\n"
	if !readResultIsPartial("1\tfirst\n" + footer) {
		t.Fatal("plain partial footer not detected")
	}
	// A result hook appending decoration after the footer must
	// not turn a partial read into a full one.
	if !readResultIsPartial("1\tfirst\n" + footer + "[hook note]\n") {
		t.Fatal("partial footer hidden by one hook line not detected")
	}
	if !readResultIsPartial("1\tfirst\n... [truncated: showing entries 1-9; more entries follow, use offset=10 to continue]\n[hook]\n\n[hook2]\n") {
		t.Fatal("directory truncation hidden by hook lines not detected")
	}
	// Pre-window sessions emitted the single-line truncation
	// marker without a [showing lines ...] footer; a resumed
	// legacy result carrying only that marker is still partial.
	if !readResultIsPartial("1\t" + strings.Repeat("y", 100) + "\n... [line truncated at read byte limit]\n") {
		t.Fatal("legacy single-line truncation marker not detected as partial")
	}
	if !readResultIsPartial("1\tfirst\n... [line truncated at read byte limit]\n[hook]\n") {
		t.Fatal("legacy marker hidden by a hook line not detected")
	}
	if readResultIsPartial("1\tfirst\n2\tsecond\n3\t\n") {
		t.Fatal("full read misdetected as partial")
	}
	// Any number of hook decoration lines after the footer must
	// not defeat detection (pen-test round 2: a bounded tail
	// scan let >=4 hook lines turn a windowed read "full", so
	// compaction pruned an earlier unique offset read).
	deep := "1\tfirst\n" + footer + strings.Repeat("[hook]\n", 6)
	if !readResultIsPartial(deep) {
		t.Fatal("partial footer hidden by six hook lines not detected")
	}
	// Footer-like text inside file content carries the "N\t"
	// line prefix, so a full read quoting the footer verbatim
	// (even at line starts) must stay full.
	quoted := "1\t[showing lines 1-2000; more lines follow, use offset=2001 to continue]\n" +
		"2\t... [truncated: showing entries 1-9; more entries follow, use offset=10 to continue]\n" +
		"3\t... [read scan limit reached before line 3000; offset paging cannot reach it]\n" +
		"4\t... [line truncated at read byte limit]\n"
	if readResultIsPartial(quoted) {
		t.Fatal("full read with footer-like content lines misdetected as partial")
	}
}
