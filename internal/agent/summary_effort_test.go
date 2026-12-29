package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"nook/internal/llm"
)

func TestSummaryOutputBudgetEffortOnlyWhenConfigured(t *testing.T) {
	cases := []struct {
		name   string
		client *llm.Client
		want   string
	}{
		{"no client", nil, ""},
		{"no effort", &llm.Client{API: "chat", MaxTokens: 2048}, ""},
		{"high effort", &llm.Client{API: "chat", MaxTokens: 2048, Effort: "high"}, "low"},
		{"medium effort", &llm.Client{API: "chat", MaxTokens: 2048, Effort: "medium"}, "low"},
		{"low effort stays configured", &llm.Client{API: "chat", MaxTokens: 2048, Effort: "low"}, ""},
		{"minimal effort stays configured", &llm.Client{API: "chat", MaxTokens: 2048, Effort: "minimal"}, ""},
		{"none effort stays configured", &llm.Client{API: "chat", MaxTokens: 2048, Effort: "none"}, ""},
		{"uppercase high effort is lowered", &llm.Client{API: "chat", MaxTokens: 2048, Effort: "HIGH"}, "low"},
		{"anthropic no effort", &llm.Client{API: "anthropic", MaxTokens: 2048}, ""},
		{"anthropic thinking effort", &llm.Client{API: "anthropic", MaxTokens: 2048, Effort: "high"}, "low"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c := &Config{Client: tc.client, ContextLimit: 128000}
			_, effort := c.summaryOutputBudget(1000)
			if effort != tc.want {
				t.Fatalf("effort = %q, want %q", effort, tc.want)
			}
		})
	}
}

func TestSummaryRequestOmitsEffortOverrideWhenClientHasNoEffort(t *testing.T) {
	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body = nil
		_ = json.NewDecoder(r.Body).Decode(&body)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, forkCompactTextSSE("chat", "## Goal\nNo effort summary", 100, 20))
	}))
	defer srv.Close()
	c := &Config{
		Client:         &llm.Client{API: "chat", BaseURL: srv.URL, APIKey: "k", Model: "plain-model", MaxTokens: 2048},
		ContextLimit:   128000,
		CompactGapPass: newBool(false),
	}
	hist := []llm.Message{
		{Role: "user", Kind: "task", Content: "Do work"},
		{Role: "assistant", Content: "Working"},
		{Role: "user", Kind: "task", Content: "Continue"},
	}
	if _, _, err := c.Summarize(context.Background(), hist, nil); err != nil {
		t.Fatal(err)
	}
	if body == nil {
		t.Fatal("no summary request captured")
	}
	if _, ok := body["reasoning_effort"]; ok {
		t.Fatalf("summary sent reasoning_effort without configured effort: %v", body["reasoning_effort"])
	}
}

func TestSummaryRequestLowersConfiguredEffortToLow(t *testing.T) {
	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body = nil
		_ = json.NewDecoder(r.Body).Decode(&body)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, forkCompactTextSSE("chat", "## Goal\nLow effort summary", 100, 20))
	}))
	defer srv.Close()
	c := &Config{
		Client:         &llm.Client{API: "chat", BaseURL: srv.URL, APIKey: "k", Model: "reasoning-model", MaxTokens: 4096, Effort: "high"},
		ContextLimit:   128000,
		CompactGapPass: newBool(false),
	}
	hist := []llm.Message{
		{Role: "user", Kind: "task", Content: "Do work"},
		{Role: "assistant", Content: "Working"},
		{Role: "user", Kind: "task", Content: "Continue"},
	}
	if _, _, err := c.Summarize(context.Background(), hist, nil); err != nil {
		t.Fatal(err)
	}
	if body == nil || body["reasoning_effort"] != "low" {
		t.Fatalf("reasoning_effort = %v, want low", body["reasoning_effort"])
	}
}

func TestSummaryRequestKeepsConfiguredMinimalEffort(t *testing.T) {
	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body = nil
		_ = json.NewDecoder(r.Body).Decode(&body)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, forkCompactTextSSE("chat", "## Goal\nMinimal effort summary", 100, 20))
	}))
	defer srv.Close()
	c := &Config{
		Client:         &llm.Client{API: "chat", BaseURL: srv.URL, APIKey: "k", Model: "reasoning-model", MaxTokens: 4096, Effort: "minimal"},
		ContextLimit:   128000,
		CompactGapPass: newBool(false),
	}
	hist := []llm.Message{
		{Role: "user", Kind: "task", Content: "Do work"},
		{Role: "assistant", Content: "Working"},
		{Role: "user", Kind: "task", Content: "Continue"},
	}
	if _, _, err := c.Summarize(context.Background(), hist, nil); err != nil {
		t.Fatal(err)
	}
	if body == nil || body["reasoning_effort"] != "minimal" {
		t.Fatalf("reasoning_effort = %v, want configured minimal", body["reasoning_effort"])
	}
}

func TestAnthropicSummaryWithoutEffortSendsNoThinkingBelow1024MaxTokens(t *testing.T) {
	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body = nil
		_ = json.NewDecoder(r.Body).Decode(&body)
		// Emulate Anthropic rejecting enabled thinking with max_tokens <= 1024.
		if _, hasThinking := body["thinking"]; hasThinking {
			w.WriteHeader(http.StatusBadRequest)
			fmt.Fprint(w, `{"type":"error","error":{"type":"invalid_request_error","message":"thinking.enabled.budget_tokens: must be greater than 1024"}}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, forkCompactTextSSE("anthropic", "## Goal\nAnthropic no-thinking summary", 100, 20))
	}))
	defer srv.Close()
	c := &Config{
		Client:         &llm.Client{API: "anthropic", BaseURL: srv.URL, APIKey: "k", Model: "claude-no-thinking", MaxTokens: 512},
		ContextLimit:   3000,
		CompactGapPass: newBool(false),
	}
	hist := []llm.Message{
		{Role: "user", Kind: "task", Content: strings.Repeat("context detail ", 260)},
	}
	// summarizeFlat with <1024 tokens of window headroom is the path that
	// previously sent thinking to Anthropic with max_tokens <=1024.
	summary, _, err := c.summarizeFlat(context.Background(), hist, nil)
	if err != nil {
		t.Fatalf("Anthropic summary without configured effort failed: %v", err)
	}
	if !strings.Contains(summary, "Anthropic no-thinking summary") {
		t.Fatalf("unexpected summary: %q", summary)
	}
	if body == nil {
		t.Fatal("no summary request captured")
	}
	if _, ok := body["thinking"]; ok {
		t.Fatalf("thinking unexpectedly enabled: %v", body["thinking"])
	}
	maxTokens, _ := body["max_tokens"].(float64)
	if maxTokens <= 0 || maxTokens > 1024 {
		t.Fatalf("max_tokens = %v, want room-bounded <= 1024 (exercise thinking error path)", maxTokens)
	}
}
