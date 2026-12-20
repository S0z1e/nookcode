package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func BenchmarkStreamAnthropicDeltas(b *testing.B) {
	var body strings.Builder
	body.WriteString("data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":100}}}\n\n")
	body.WriteString("data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n")
	for range 4000 {
		body.WriteString("data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello world chunk \"}}\n\n")
	}
	body.WriteString("data: {\"type\":\"content_block_stop\",\"index\":0}\n\n")
	body.WriteString("data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":4000}}\n\n")
	body.WriteString("data: {\"type\":\"message_stop\"}\n\n")
	payload := []byte(body.String())

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write(payload)
	}))
	defer srv.Close()

	c := &Client{
		BaseURL: srv.URL,
		APIKey:  "test",
		Model:   "claude-test",
		API:     "anthropic",
	}
	msgs := []Message{{Role: "user", Content: "hi"}}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		var got Message
		err := c.Stream(context.Background(), msgs, nil, nil, func(m Message, _ Usage) { got = m }, nil)
		if err != nil || len(got.Content) != 4000*len("hello world chunk ") {
			b.Fatalf("Stream: len=%d err=%v", len(got.Content), err)
		}
		_ = fmt.Sprint(len(got.Content))
	}
}

func BenchmarkStreamChatDeltas(b *testing.B) {
	var body strings.Builder
	for range 4000 {
		body.WriteString("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello world chunk \"}}]}\n\n")
	}
	body.WriteString("data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":4000,\"total_tokens\":4100}}\n\n")
	body.WriteString("data: [DONE]\n\n")
	payload := []byte(body.String())

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write(payload)
	}))
	defer srv.Close()

	c := &Client{
		BaseURL: srv.URL,
		APIKey:  "test",
		Model:   "gpt-test",
		API:     "chat",
	}
	msgs := []Message{{Role: "user", Content: "hi"}}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		var got Message
		err := c.Stream(context.Background(), msgs, nil, nil, func(m Message, _ Usage) { got = m }, nil)
		if err != nil || len(got.Content) != 4000*len("hello world chunk ") {
			b.Fatalf("Stream: len=%d err=%v", len(got.Content), err)
		}
	}
}

func BenchmarkStreamResponsesDeltas(b *testing.B) {
	var body strings.Builder
	body.WriteString("data: {\"type\":\"response.created\",\"response\":{}}\n\n")
	for range 4000 {
		body.WriteString("data: {\"type\":\"response.output_text.delta\",\"delta\":\"hello world chunk \"}\n\n")
	}
	body.WriteString("data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[],\"usage\":{\"input_tokens\":100,\"output_tokens\":4000,\"total_tokens\":4100}}}\n\n")
	payload := []byte(body.String())

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write(payload)
	}))
	defer srv.Close()

	c := &Client{
		BaseURL: srv.URL,
		APIKey:  "test",
		Model:   "gpt-test",
		API:     "responses",
	}
	msgs := []Message{{Role: "user", Content: "hi"}}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		var got Message
		err := c.Stream(context.Background(), msgs, nil, nil, func(m Message, _ Usage) { got = m }, nil)
		if err != nil || len(got.Content) != 4000*len("hello world chunk ") {
			b.Fatalf("Stream: len=%d err=%v", len(got.Content), err)
		}
	}
}

func BenchmarkMergeSamplingParamsLargeBody(b *testing.B) {
	// Simulate a ~2 MiB request body (long conversation + base64 image payload).
	msgs := make([]Message, 0, 42)
	msgs = append(msgs, Message{Role: "system", Content: strings.Repeat("system instructions ", 200)})
	for i := range 40 {
		msgs = append(msgs, Message{
			Role:    "user",
			Content: fmt.Sprintf("turn %d: %s", i, strings.Repeat("conversation text and code context ", 500)),
		})
	}
	msgs = append(msgs, Message{
		Role:    "user",
		Content: "inspect screenshot",
		Images: []Image{{
			Path:      "screen.png",
			MediaType: "image/png",
			Data:      strings.Repeat("QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo=", 40000),
		}},
	})
	req := chatRequest{
		Model:    "gpt-test",
		Messages: toChatWireMessages(msgs),
		Stream:   true,
	}
	body, err := json.Marshal(req)
	if err != nil {
		b.Fatal(err)
	}
	params := map[string]any{
		"temperature": 0.2,
		"top_p":       0.95,
		"seed":        int64(42),
		"model":       "blocked",
		"reasoning":   "blocked",
	}
	b.SetBytes(int64(len(body)))
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		out, err := mergeSamplingParams(body, params)
		if err != nil || len(out) <= len(body) {
			b.Fatalf("mergeSamplingParams: len=%d err=%v", len(out), err)
		}
	}
}
