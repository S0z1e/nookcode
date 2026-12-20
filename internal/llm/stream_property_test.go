package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"testing/iotest"
	"time"
)

// TestPropertyLLMStreamFramingAndRejection covers Bug Group 17:
//   - Lossless text/thinking/signature accumulation across arbitrary chunk splits
//     and both LF (\n) and CRLF (\r\n) SSE framing.
//   - Fail-closed rejection of truncated streams (missing message_stop / [DONE]).
//   - Retryability classification consistency for StreamError.
func TestPropertyLLMStreamFramingAndRejection(t *testing.T) {
	rng := rand.New(rand.NewSource(1717))

	for trial := range 30 {
		crlf := rng.Intn(2) == 0
		sep := "\n"
		if crlf {
			sep = "\r\n"
		}
		nChunks := 1 + rng.Intn(40)
		var wantText, wantThinking strings.Builder
		var body strings.Builder
		writeEvent := func(ev string) {
			body.WriteString("data: ")
			body.WriteString(ev)
			body.WriteString(sep)
			body.WriteString(sep)
		}
		writeEvent(`{"type":"message_start","message":{"usage":{"input_tokens":10}}}`)
		writeEvent(`{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}`)
		for i := range nChunks {
			tok := fmt.Sprintf("think-%d-%d ", trial, i)
			wantThinking.WriteString(tok)
			b, _ := json.Marshal(tok)
			writeEvent(fmt.Sprintf(`{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":%s}}`, b))
		}
		writeEvent(`{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig-part-1"}}`)
		writeEvent(`{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"-part-2"}}`)
		writeEvent(`{"type":"content_block_stop","index":0}`)
		writeEvent(`{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}`)
		for i := range nChunks {
			tok := fmt.Sprintf("chunk-%d-%d ", trial, i)
			wantText.WriteString(tok)
			b, _ := json.Marshal(tok)
			writeEvent(fmt.Sprintf(`{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":%s}}`, b))
		}
		writeEvent(`{"type":"content_block_stop","index":1}`)
		writeEvent(`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":50}}`)
		truncate := trial%5 == 0
		if !truncate {
			writeEvent(`{"type":"message_stop"}`)
		}
		payload := []byte(body.String())

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write(payload)
		}))
		c := &Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "anthropic"}
		var got Message
		var streamedText, streamedThinking strings.Builder
		err := c.Stream(context.Background(), []Message{{Role: "user", Content: "hi"}}, nil,
			func(s string) { streamedText.WriteString(s) },
			func(m Message, _ Usage) { got = m },
			func(s string) { streamedThinking.WriteString(s) },
		)
		srv.Close()
		if truncate {
			if err == nil {
				t.Fatalf("trial %d: truncated stream without message_stop succeeded", trial)
			}
			continue
		}
		if err != nil {
			t.Fatalf("trial %d (crlf=%v): unexpected Stream error: %v", trial, crlf, err)
		}
		if got.Content != wantText.String() || streamedText.String() != wantText.String() {
			t.Fatalf("trial %d: text mismatch", trial)
		}
		if streamedThinking.String() != wantThinking.String() {
			t.Fatalf("trial %d: thinking mismatch", trial)
		}
		if len(got.AnthropicContent) != 2 || got.AnthropicContent[0].Signature != "sig-part-1-part-2" || got.AnthropicContent[0].Thinking != wantThinking.String() {
			t.Fatalf("trial %d: Anthropic replay blocks corrupted: %+v", trial, got.AnthropicContent)
		}
	}

	// Retryability property: permanent auth/policy errors are NEVER retryable.
	nonRetryable := []StreamError{
		{Code: "authentication_error", StatusCode: 401},
		{Code: "invalid_api_key", StatusCode: 401},
		{Code: "permission_error", StatusCode: 403},
		{Code: "context_length_exceeded", StatusCode: 400},
		{Type: "invalid_request_error", StatusCode: 400},
	}
	for _, se := range nonRetryable {
		if IsRetryable(&se) {
			t.Fatalf("non-retryable StreamError %+v classified as retryable", se)
		}
	}
	retryable := []StreamError{
		{Type: "overloaded_error"},
		{Code: "rate_limit_exceeded"},
		{StatusCode: 503},
		{StatusCode: 429},
	}
	for _, se := range retryable {
		if !IsRetryable(&se) {
			t.Fatalf("retryable StreamError %+v classified as non-retryable", se)
		}
	}
}

type chunkedReader struct {
	data []byte
	rng  *rand.Rand
	maxK int
}

func (r *chunkedReader) Read(p []byte) (int, error) {
	if len(r.data) == 0 {
		return 0, io.EOF
	}
	k := 1 + r.rng.Intn(r.maxK)
	if k > len(p) {
		k = len(p)
	}
	if k > len(r.data) {
		k = len(r.data)
	}
	n := copy(p, r.data[:k])
	r.data = r.data[n:]
	return n, nil
}

func collectSSEEvents(r io.Reader) ([]string, error) {
	s := newSSEScanner(r, 0, "fuzz", "chat")
	defer s.close()
	var events []string
	for {
		ev, ok, err := s.next()
		if !ok {
			return events, err
		}
		events = append(events, ev)
	}
}

func FuzzSSEArbitraryChunkBoundaries(f *testing.F) {
	f.Add([]byte("data: {\"a\":1}\n\ndata: {\"b\":2}\n\n"), uint64(1))
	f.Add([]byte("\ufeff: ping\r\nevent: delta\r\ndata: line1\r\ndata: line2\r\n\r\ndata: [DONE]\r\n\r\n"), uint64(2))
	f.Add([]byte("data: first\r\rdata: 中文🚀\r\r"), uint64(3))
	f.Add([]byte("data: \n\ndata:\n\n"), uint64(4))
	f.Add([]byte("data: incomplete\n"), uint64(5))

	f.Fuzz(func(t *testing.T, payload []byte, seed uint64) {
		if len(payload) > 64*1024 {
			return
		}
		wantEvents, wantErr := collectSSEEvents(bytes.NewReader(payload))

		for _, maxK := range []int{1, 3, 7, 19} {
			rng := rand.New(rand.NewSource(int64(seed) ^ int64(maxK*997)))
			gotEvents, gotErr := collectSSEEvents(&chunkedReader{data: payload, rng: rng, maxK: maxK})
			if (gotErr != nil) != (wantErr != nil) {
				t.Fatalf("maxK=%d err mismatch: got %v, want %v (payload=%q)", maxK, gotErr, wantErr, payload)
			}
			if len(gotEvents) != len(wantEvents) {
				t.Fatalf("maxK=%d event count=%d, want %d (payload=%q)", maxK, len(gotEvents), len(wantEvents), payload)
			}
			for i := range wantEvents {
				if gotEvents[i] != wantEvents[i] {
					t.Fatalf("maxK=%d event[%d]=%q, want %q", maxK, i, gotEvents[i], wantEvents[i])
				}
			}
		}

		// Also verify against iotest.OneByteReader for small payloads.
		if len(payload) <= 2048 {
			gotEvents, gotErr := collectSSEEvents(iotest.OneByteReader(bytes.NewReader(payload)))
			if (gotErr != nil) != (wantErr != nil) || len(gotEvents) != len(wantEvents) {
				t.Fatalf("OneByteReader mismatch: got (%d, %v), want (%d, %v)", len(gotEvents), gotErr, len(wantEvents), wantErr)
			}
			for i := range wantEvents {
				if gotEvents[i] != wantEvents[i] {
					t.Fatalf("OneByteReader event[%d]=%q, want %q", i, gotEvents[i], wantEvents[i])
				}
			}
		}
	})
}

func TestPropertyToolCallAccumulationAllModes(t *testing.T) {
	// 1. Out-of-order tool call indices sort canonically in chat & anthropic.
	t.Run("out_of_order_indices", func(t *testing.T) {
		chatBody := protocolEvent(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"tool_calls": []any{map[string]any{"index": 2, "id": "c2", "type": "function", "function": map[string]any{"name": "third", "arguments": `{"k":`}}}}}}}) +
			protocolEvent(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"tool_calls": []any{map[string]any{"index": 0, "id": "c0", "type": "function", "function": map[string]any{"name": "first", "arguments": `{}`}}}}}}}) +
			protocolEvent(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"tool_calls": []any{map[string]any{"index": 1, "id": "c1", "type": "function", "function": map[string]any{"name": "second", "arguments": ""}}}}}}}) +
			protocolEvent(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"tool_calls": []any{map[string]any{"index": 2, "function": map[string]any{"arguments": `3}`}}}}}}}) +
			"data: [DONE]\n\n"
		msg, done, err := runProtocolStream(t, "chat", chatBody)
		if !done || err != nil || len(msg.ToolCalls) != 3 {
			t.Fatalf("chat out-of-order: done=%v err=%v calls=%+v", done, err, msg.ToolCalls)
		}
		if msg.ToolCalls[0].ID != "c0" || msg.ToolCalls[1].ID != "c1" || msg.ToolCalls[2].ID != "c2" {
			t.Fatalf("chat order = %+v, want [c0 c1 c2]", msg.ToolCalls)
		}
		if msg.ToolCalls[1].Function.Arguments != "{}" || msg.ToolCalls[2].Function.Arguments != `{"k":3}` {
			t.Fatalf("chat normalized args = %+v", msg.ToolCalls)
		}

		anthBody := protocolEvent(map[string]any{"type": "content_block_start", "index": 1, "content_block": map[string]any{"type": "tool_use", "id": "c1", "name": "second", "input": map[string]any{}}}) +
			protocolEvent(map[string]any{"type": "content_block_start", "index": 0, "content_block": map[string]any{"type": "tool_use", "id": "c0", "name": "first", "input": map[string]any{}}}) +
			protocolEvent(map[string]any{"type": "content_block_stop", "index": 1}) +
			protocolEvent(map[string]any{"type": "content_block_stop", "index": 0}) +
			protocolEvent(map[string]any{"type": "message_delta", "delta": map[string]any{"stop_reason": "tool_use"}}) +
			protocolEvent(map[string]any{"type": "message_stop"})
		msg, done, err = runProtocolStream(t, "anthropic", anthBody)
		if !done || err != nil || len(msg.ToolCalls) != 2 || msg.ToolCalls[0].ID != "c0" || msg.ToolCalls[1].ID != "c1" {
			t.Fatalf("anthropic out-of-order: done=%v err=%v calls=%+v", done, err, msg.ToolCalls)
		}
	})

	// 2. Zero-arg empty string "" normalizes to "{}" across all 4 API modes.
	t.Run("zero_arg_empty_normalizes_all_modes", func(t *testing.T) {
		fixtures := []struct{ api, body string }{
			{"chat", protocolEvent(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"tool_calls": []any{map[string]any{"index": 0, "id": "c1", "type": "function", "function": map[string]any{"name": "pwd", "arguments": ""}}}}}}}) + "data: [DONE]\n\n"},
			{"responses", protocolEvent(map[string]any{"type": "response.output_item.added", "item": map[string]any{"type": "function_call", "id": "item1", "call_id": "c1", "name": "pwd", "arguments": ""}}) + protocolEvent(map[string]any{"type": "response.output_item.done", "item": map[string]any{"type": "function_call", "id": "item1", "call_id": "c1", "name": "pwd", "arguments": ""}}) + protocolEvent(map[string]any{"type": "response.completed", "response": map[string]any{"output": []any{}}})},
			{"responses", protocolEvent(map[string]any{"type": "response.completed", "response": map[string]any{"output": []any{map[string]any{"type": "function_call", "call_id": "c1", "name": "pwd", "arguments": ""}}}})},
			{"anthropic", protocolEvent(map[string]any{"type": "content_block_start", "index": 0, "content_block": map[string]any{"type": "tool_use", "id": "c1", "name": "pwd", "input": map[string]any{}}}) + protocolEvent(map[string]any{"type": "content_block_stop", "index": 0}) + protocolEvent(map[string]any{"type": "message_delta", "delta": map[string]any{"stop_reason": "tool_use"}}) + protocolEvent(map[string]any{"type": "message_stop"})},
			{"gemini", `data: {"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"id":"c1","name":"pwd"}}]},"finishReason":"STOP"}]}` + "\n\n"},
		}
		for i, f := range fixtures {
			msg, done, err := runProtocolStream(t, f.api, f.body)
			if !done || err != nil || len(msg.ToolCalls) != 1 || msg.ToolCalls[0].Function.Arguments != "{}" {
				t.Fatalf("case %d (%s): done=%v err=%v calls=%+v", i, f.api, done, err, msg.ToolCalls)
			}
		}
	})

	// 3. Truncated finish strips unfinished tool calls across all 4 modes (including responses status=incomplete).
	t.Run("truncated_strips_tool_calls_all_modes", func(t *testing.T) {
		fixtures := []struct{ api, body, wantFinish string }{
			{"chat", protocolEvent(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"content": "ok", "tool_calls": []any{map[string]any{"index": 0, "id": "c1", "type": "function", "function": map[string]any{"name": "read", "arguments": `{"path":`}}}}, "finish_reason": "length"}}}) + "data: [DONE]\n\n", "length"},
			{"responses", protocolEvent(map[string]any{"type": "response.output_text.delta", "delta": "ok"}) + protocolEvent(map[string]any{"type": "response.output_item.added", "item": map[string]any{"type": "function_call", "id": "i1", "call_id": "c1", "name": "read", "arguments": `{"path":`}}) + protocolEvent(map[string]any{"type": "response.completed", "response": map[string]any{"status": "incomplete", "output": []any{}}}), "incomplete"},
			{"anthropic", protocolEvent(map[string]any{"type": "content_block_start", "index": 0, "content_block": map[string]any{"type": "text", "text": "ok"}}) + protocolEvent(map[string]any{"type": "content_block_stop", "index": 0}) + protocolEvent(map[string]any{"type": "content_block_start", "index": 1, "content_block": map[string]any{"type": "tool_use", "id": "c1", "name": "read", "input": map[string]any{}}}) + protocolEvent(map[string]any{"type": "message_delta", "delta": map[string]any{"stop_reason": "max_tokens"}}) + protocolEvent(map[string]any{"type": "message_stop"}), "max_tokens"},
			{"gemini", `data: {"candidates":[{"content":{"role":"model","parts":[{"text":"ok"},{"functionCall":{"name":"read","args":{"path":"x"}}}]},"finishReason":"MAX_TOKENS"}]}` + "\n\n", "max_tokens"},
		}
		for _, f := range fixtures {
			msg, done, err := runProtocolStream(t, f.api, f.body)
			if !done || err != nil || msg.FinishReason != f.wantFinish || msg.Content != "ok" || len(msg.ToolCalls) != 0 {
				t.Fatalf("%s: done=%v err=%v msg=%+v", f.api, done, err, msg)
			}
		}
	})

	// 4. Missing terminal marker returns *ProtocolError in all 4 modes.
	t.Run("missing_terminal_all_modes", func(t *testing.T) {
		fixtures := []struct{ api, body string }{
			{"chat", `data: {"choices":[{"delta":{"content":"hi"}}]}` + "\n\n"},
			{"responses", `data: {"type":"response.output_text.delta","delta":"hi"}` + "\n\n"},
			{"anthropic", `data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"hi"}}` + "\n\n"},
			{"gemini", `data: {"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]}}]}` + "\n\n"},
		}
		for _, f := range fixtures {
			_, done, err := runProtocolStream(t, f.api, f.body)
			var pe *ProtocolError
			if done || !errors.As(err, &pe) {
				t.Fatalf("%s: done=%v err=%v, want *ProtocolError", f.api, done, err)
			}
		}
	})
}

func TestPropertyUsageAndTraceConsistency(t *testing.T) {
	t.Run("chat_trailing_empty_and_sticky_invalid", func(t *testing.T) {
		cases := []struct {
			name        string
			events      string
			wantInvalid bool
			wantPrompt  int
			wantComp    int
			wantTotal   int
			wantCached  int
		}{
			{
				name: "trailing_empty_preserves_valid_tokens",
				events: `data: {"choices":[{"delta":{"content":"hi"}}]}` + "\n\n" +
					`data: {"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":30,"total_tokens":150,"prompt_tokens_details":{"cached_tokens":80}}}` + "\n\n" +
					`data: {"choices":[],"usage":{}}` + "\n\n" +
					"data: [DONE]\n\n",
				wantInvalid: false, wantPrompt: 120, wantComp: 30, wantTotal: 150, wantCached: 80,
			},
			{
				name: "sticky_invalid_negative_never_erased",
				events: `data: {"choices":[],"usage":{"prompt_tokens":-5,"completion_tokens":10,"total_tokens":5}}` + "\n\n" +
					`data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120}}` + "\n\n" +
					"data: [DONE]\n\n",
				wantInvalid: true, wantPrompt: 100, wantComp: 20, wantTotal: 120,
			},
			{
				name: "sticky_invalid_overflow_never_erased",
				events: fmt.Sprintf(`data: {"choices":[],"usage":{"prompt_tokens":%d,"completion_tokens":1}}`, math.MaxInt) + "\n\n" +
					`data: {"choices":[],"usage":{"prompt_tokens":50,"completion_tokens":5,"total_tokens":55}}` + "\n\n" +
					"data: [DONE]\n\n",
				wantInvalid: true, wantPrompt: 50, wantComp: 5, wantTotal: 55,
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					w.Header().Set("Content-Type", "text/event-stream")
					fmt.Fprint(w, tc.events)
				}))
				defer srv.Close()
				var tr RequestTrace
				ctx := WithRequestObserver(context.Background(), func(v RequestTrace) { tr = v })
				c := &Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "chat"}
				_, gotUsage, err := c.Chat(ctx, []Message{{Role: "user", Content: "hi"}}, nil, nil)
				if err != nil {
					t.Fatal(err)
				}
				if gotUsage.Invalid != tc.wantInvalid || gotUsage.PromptTokens != tc.wantPrompt || gotUsage.CompletionTokens != tc.wantComp || gotUsage.TotalTokens != tc.wantTotal || gotUsage.CachedTokens != tc.wantCached {
					t.Fatalf("onDone usage = %+v", gotUsage)
				}
				if tr.Usage == nil {
					t.Fatalf("trace.Usage is nil")
				}
				if tr.Usage.Invalid != gotUsage.Invalid || tr.Usage.PromptTokens != gotUsage.PromptTokens || tr.Usage.CompletionTokens != gotUsage.CompletionTokens || tr.Usage.TotalTokens != gotUsage.TotalTokens || tr.Usage.CachedTokens != gotUsage.CachedTokens {
					t.Fatalf("trace.Usage=%+v != onDone usage=%+v", *tr.Usage, gotUsage)
				}
				if !tc.wantInvalid && (!tr.TokensComplete || !tr.PriceCountsComplete) {
					t.Fatalf("trailing empty usage clobbered completeness flags: %+v", tr)
				}
			})
		}
	})

	t.Run("responses_trailing_empty_and_sticky_invalid", func(t *testing.T) {
		events := `data: {"type":"response.in_progress","response":{"usage":{"input_tokens":-1,"output_tokens":2,"total_tokens":1}}}` + "\n\n" +
			`data: {"type":"response.completed","response":{"output":[],"usage":{"input_tokens":40,"output_tokens":10,"total_tokens":50}}}` + "\n\n"
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, events)
		}))
		defer srv.Close()
		var tr RequestTrace
		ctx := WithRequestObserver(context.Background(), func(v RequestTrace) { tr = v })
		c := &Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "responses"}
		_, gotUsage, err := c.Chat(ctx, []Message{{Role: "user", Content: "hi"}}, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		if !gotUsage.Invalid || tr.Usage == nil || !tr.Usage.Invalid {
			t.Fatalf("sticky Invalid erased: onDone=%+v trace=%+v", gotUsage, tr.Usage)
		}
		if gotUsage.PromptTokens != tr.Usage.PromptTokens || gotUsage.CompletionTokens != tr.Usage.CompletionTokens || gotUsage.TotalTokens != tr.Usage.TotalTokens {
			t.Fatalf("responses usage mismatch: onDone=%+v trace=%+v", gotUsage, *tr.Usage)
		}
	})
}

type trackingBody struct {
	closed atomic.Bool
}

func (b *trackingBody) Read([]byte) (int, error) { return 0, io.EOF }
func (b *trackingBody) Close() error {
	b.closed.Store(true)
	return nil
}

func TestDoPostHeadersCancelVsIdleTimeoutAndNoBodyLeak(t *testing.T) {
	// 1. Parent ctx cancellation must return context.Canceled (never ErrIdleTimeout).
	t.Run("parent_cancel_wins_over_idle_timeout", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		c := &Client{
			BaseURL:     "http://example.invalid",
			APIKey:      "k",
			Model:       "m",
			IdleTimeout: 30 * time.Millisecond,
			HTTP: &http.Client{Transport: shutdownTransport(func(r *http.Request) (*http.Response, error) {
				<-r.Context().Done()
				return nil, r.Context().Err()
			})},
		}
		go func() {
			time.Sleep(5 * time.Millisecond)
			cancel()
		}()
		_, _, err := c.doPost(ctx, []byte(`{}`))
		if !errors.Is(err, context.Canceled) || errors.Is(err, ErrIdleTimeout) || IsRetryable(err) {
			t.Fatalf("err = %v, want non-retryable context.Canceled", err)
		}
	})

	// 2. If idle timer fires right before RoundTrip returns a response, resp.Body must be closed.
	t.Run("late_response_closes_body_on_idle", func(t *testing.T) {
		tb := &trackingBody{}
		c := &Client{
			BaseURL:     "http://example.invalid",
			APIKey:      "k",
			Model:       "m",
			IdleTimeout: 20 * time.Millisecond,
			HTTP: &http.Client{Transport: shutdownTransport(func(r *http.Request) (*http.Response, error) {
				<-r.Context().Done()
				return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: tb}, nil
			})},
		}
		resp, _, err := c.doPost(context.Background(), []byte(`{}`))
		if resp != nil || !errors.Is(err, ErrIdleTimeout) {
			t.Fatalf("resp=%v err=%v, want nil resp and ErrIdleTimeout", resp, err)
		}
		if !tb.closed.Load() {
			t.Fatal("resp.Body leaked when idle timer fired before RoundTrip returned")
		}
	})
}

func TestResponsesMultiPartTextBackfillAndOnText(t *testing.T) {
	t.Run("output_item_done_multipart_backfill", func(t *testing.T) {
		events := protocolEvent(map[string]any{
			"type": "response.output_item.done",
			"item": map[string]any{
				"type": "message",
				"content": []any{
					map[string]any{"type": "output_text", "text": "part-1 "},
					map[string]any{"type": "output_text", "text": "part-2 "},
					map[string]any{"type": "output_text", "text": "part-3"},
				},
			},
		}) + protocolEvent(map[string]any{"type": "response.completed", "response": map[string]any{"output": []any{}}})
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			fmt.Fprint(w, events)
		}))
		defer srv.Close()
		c := &Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "responses"}
		var streamed strings.Builder
		var got Message
		if err := c.Stream(context.Background(), nil, nil, func(s string) { streamed.WriteString(s) }, func(m Message, _ Usage) { got = m }, nil); err != nil {
			t.Fatal(err)
		}
		want := "part-1 part-2 part-3"
		if got.Content != want || streamed.String() != want {
			t.Fatalf("got=%q streamed=%q want=%q", got.Content, streamed.String(), want)
		}
	})

	t.Run("response_completed_message_backfill_calls_onText", func(t *testing.T) {
		events := protocolEvent(map[string]any{
			"type": "response.completed",
			"response": map[string]any{
				"output": []any{
					map[string]any{
						"type": "message",
						"content": []any{
							map[string]any{"type": "output_text", "text": "alpha "},
							map[string]any{"type": "output_text", "text": "beta "},
						},
					},
					map[string]any{
						"type": "message",
						"content": []any{
							map[string]any{"type": "output_text", "text": "gamma"},
						},
					},
				},
			},
		})
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			fmt.Fprint(w, events)
		}))
		defer srv.Close()
		c := &Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "responses"}
		var streamed strings.Builder
		var got Message
		if err := c.Stream(context.Background(), nil, nil, func(s string) { streamed.WriteString(s) }, func(m Message, _ Usage) { got = m }, nil); err != nil {
			t.Fatal(err)
		}
		if got.Content != "alpha beta gamma" || streamed.String() != "alpha beta gamma" {
			t.Fatalf("got=%q streamed=%q want %q", got.Content, streamed.String(), "alpha beta gamma")
		}
	})
}

func TestMergeSamplingParamsBlocklistAndLargeInts(t *testing.T) {
	body := []byte(`{"model":"m","big_id":9007199254740993}`)
	out, err := mergeSamplingParams(body, map[string]any{
		"reasoning":        map[string]any{"effort": "evil"},
		"REASONING_EFFORT": "evil",
		"model":            "evil",
		"seed":             int64(9007199254740995),
		"temperature":      0.3,
	})
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	if strings.Contains(s, "reasoning") || strings.Contains(s, "evil") {
		t.Fatalf("denylisted key leaked into merged body: %s", s)
	}
	if !strings.Contains(s, `"big_id":9007199254740993`) || !strings.Contains(s, `"seed":9007199254740995`) {
		t.Fatalf(">53-bit integer precision lost: %s", s)
	}
	if !json.Valid(out) {
		t.Fatalf("invalid merged JSON: %s", s)
	}
}

func TestPostProviderNilHeaderAndNoCallerMutation(t *testing.T) {
	var seenUA, seenCustom string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenUA = r.Header.Get("User-Agent")
		seenCustom = r.Header.Get("X-Caller")
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	c := &Client{BaseURL: srv.URL, APIKey: "k", Model: "m"}
	resp, err := c.PostProvider(context.Background(), nil, []byte(`{}`))
	if err != nil {
		t.Fatalf("nil header PostProvider failed: %v", err)
	}
	resp.Body.Close()
	if seenUA == "" {
		t.Fatal("expected User-Agent to be set")
	}

	callerHdr := http.Header{"X-Caller": {"keep"}}
	resp, err = c.PostProvider(context.Background(), callerHdr, []byte(`{}`))
	if err != nil {
		t.Fatalf("PostProvider with header failed: %v", err)
	}
	resp.Body.Close()
	if seenCustom != "keep" {
		t.Fatalf("X-Caller = %q, want keep", seenCustom)
	}
	if callerHdr.Get("User-Agent") != "" {
		t.Fatalf("PostProvider mutated caller's header map: %v", callerHdr)
	}
}

func TestTraceRequestDoesNotAdvanceOnBadURL(t *testing.T) {
	var observed int
	ctx := WithRequestObserver(context.Background(), func(RequestTrace) { observed++ })
	c := &Client{BaseURL: "http://example.com\x7f", APIKey: "k", Model: "m"}
	_, _, err := c.Chat(ctx, []Message{{Role: "user", Content: "hi"}}, nil, nil)
	if err == nil {
		t.Fatal("expected bad URL error")
	}
	if c.previousTrace != nil || observed != 0 {
		t.Fatalf("bad URL advanced trace state: previousTrace=%+v observed=%d", c.previousTrace, observed)
	}
}

func TestStreamProviderErrorIgnoresBenignErrorFields(t *testing.T) {
	for _, errVal := range []string{"null", "false", `""`, "{}", "{ }"} {
		payload := fmt.Sprintf(`data: {"choices":[{"delta":{"content":"ok"}}],"error":%s}`+"\n\ndata: [DONE]\n\n", errVal)
		msg, done, err := runProtocolStream(t, "chat", payload)
		if !done || err != nil || msg.Content != "ok" {
			t.Fatalf("error=%s killed healthy stream: done=%v err=%v msg=%+v", errVal, done, err, msg)
		}
	}
}

func TestGeminiThoughtSignatureOnThoughtBlockAndNonCollidingCallIDs(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, `data: {"candidates":[{"content":{"role":"model","parts":[{"text":"thinking","thought":true,"thoughtSignature":"sig-from-thought"},{"functionCall":{"name":"read","args":{"path":"b.go"}}},{"functionCall":{"name":"grep","args":{"pattern":"x"}}}]}}]}`+"\n\n")
		fmt.Fprint(w, `data: {"candidates":[{"finishReason":"STOP"}]}`+"\n\n")
	}))
	defer srv.Close()

	c := &Client{BaseURL: srv.URL, APIKey: "k", Model: "gemini-2.5-pro", API: "gemini"}
	// Resumed multi-turn history already contains call_gemini_1 and call_gemini_3.
	history := []Message{
		{Role: "user", Content: "turn 1"},
		{Role: "assistant", ToolCalls: []ToolCall{{ID: "call_gemini_1", Type: "function", Function: FunctionCall{Name: "read", Arguments: `{"path":"a.go"}`}}}},
		{Role: "tool", ToolCallID: "call_gemini_1", Content: "ok"},
		{Role: "assistant", ToolCalls: []ToolCall{{ID: "call_gemini_3", Type: "function", Function: FunctionCall{Name: "read", Arguments: `{"path":"c.go"}`}}}},
		{Role: "tool", ToolCallID: "call_gemini_3", Content: "ok"},
	}
	var got Message
	if err := c.Stream(context.Background(), history, nil, nil, func(m Message, _ Usage) { got = m }, nil); err != nil {
		t.Fatal(err)
	}
	if len(got.ToolCalls) != 2 {
		t.Fatalf("calls = %+v, want 2", got.ToolCalls)
	}
	if got.ToolCalls[0].ID != "call_gemini_4" || got.ToolCalls[1].ID != "call_gemini_5" {
		t.Fatalf("synthetic IDs collided or wrong sequence: %+v", got.ToolCalls)
	}
	if got.GeminiThoughtSignatures["call_gemini_4"] != "sig-from-thought" {
		t.Fatalf("thoughtSignature from thought block lost: %+v", got.GeminiThoughtSignatures)
	}
}

func TestRegressionTrailingZeroUsageTraceConsistency(t *testing.T) {
	cases := []struct {
		name      string
		api       string
		sse       string
		wantTotal int
	}{
		{
			name: "chat_trailing_zero_total_after_higher_total",
			api:  "chat",
			sse: "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":20,\"total_tokens\":200}}\n\n" +
				"data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"total_tokens\":0}}\n\n" +
				"data: [DONE]\n\n",
			wantTotal: 200,
		},
		{
			name: "chat_trailing_zero_total_after_total_only",
			api:  "chat",
			sse: "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}],\"usage\":{\"total_tokens\":200}}\n\n" +
				"data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"total_tokens\":0}}\n\n" +
				"data: [DONE]\n\n",
			wantTotal: 200,
		},
		{
			name: "responses_trailing_zero_total_after_higher_total",
			api:  "responses",
			sse: "data: {\"type\":\"response.in_progress\",\"response\":{\"usage\":{\"input_tokens\":100,\"output_tokens\":20,\"total_tokens\":200}}}\n\n" +
				"data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\n" +
				"data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"total_tokens\":0}}}\n\n",
			wantTotal: 200,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, tc.sse)
			}))
			defer srv.Close()

			c := &Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: tc.api}
			var doneUsage Usage
			var trace *RequestTrace
			ctx := WithRequestObserver(context.Background(), func(tr RequestTrace) {
				cp := tr
				trace = &cp
			})
			if err := c.Stream(ctx, []Message{{Role: "user", Content: "hi"}}, nil, nil, func(_ Message, u Usage) {
				doneUsage = u
			}, nil); err != nil {
				t.Fatalf("Stream failed: %v", err)
			}
			if trace == nil || trace.Usage == nil {
				t.Fatalf("missing RequestTrace usage")
			}
			if doneUsage.TotalTokens != tc.wantTotal || trace.Usage.TotalTokens != tc.wantTotal {
				t.Fatalf("usage/trace mismatch: onDone.TotalTokens=%d RequestTrace.Usage.TotalTokens=%d want=%d",
					doneUsage.TotalTokens, trace.Usage.TotalTokens, tc.wantTotal)
			}
		})
	}
}
