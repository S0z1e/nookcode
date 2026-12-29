package agent

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"nook/internal/llm"
	"nook/internal/tools"
)

func overCapVideoHistory() []llm.Message {
	return []llm.Message{
		{Role: "user", Kind: "task", Content: "first clip", Videos: []llm.Video{{
			Path: "old1.mp4", MediaType: "video/mp4", Bytes: 40 << 20, Data: "T0xEMQ==",
		}}},
		{Role: "assistant", Content: "saw first"},
		{Role: "user", Kind: "task", Content: "second clip", Videos: []llm.Video{{
			Path: "old2.mp4", MediaType: "video/mp4", Bytes: 40 << 20, Data: "T0xEMg==",
		}}},
		{Role: "assistant", Content: "saw second"},
		{Role: "user", Kind: "task", Content: "new clip", Videos: []llm.Video{{
			Path: "new.mp4", MediaType: "video/mp4", Bytes: 30 << 20, Data: "TkVX",
		}}},
	}
}

func TestVideoCapRecoveryCompactsOverCapHistory(t *testing.T) {
	var mu sync.Mutex
	var bodies []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		bodies = append(bodies, string(b))
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()

	var compactCalls atomic.Int32
	c := &Config{
		Client:       &llm.Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "chat"},
		Exec:         &tools.Executor{Root: t.TempDir(), VideoInput: true},
		MaxSteps:     1,
		ContextLimit: 0,
		CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
			compactCalls.Add(1)
			return "summary of earlier clips", llm.Usage{}, nil
		},
	}
	history := overCapVideoHistory()
	text, _, err := c.RunTask(context.Background(), history, "new clip")
	if err != nil {
		t.Fatalf("RunTask failed to recover over-cap video history: %v", err)
	}
	if text != "ok" {
		t.Fatalf("RunTask text = %q, want ok", text)
	}
	if compactCalls.Load() != 1 {
		t.Fatalf("compaction calls = %d, want 1", compactCalls.Load())
	}
	mu.Lock()
	got := append([]string(nil), bodies...)
	mu.Unlock()
	if len(got) != 1 {
		t.Fatalf("HTTP requests = %d, want 1", len(got))
	}
	body := got[0]
	if !strings.Contains(body, `"video_url"`) || !strings.Contains(body, "TkVX") {
		t.Fatalf("request after compaction missing current-turn video: %.500s", body)
	}
	for _, old := range []string{"T0xEMQ", "T0xEMg"} {
		if strings.Contains(body, old) {
			t.Fatalf("request after compaction still carried old video %s", old)
		}
	}
	if strings.Contains(body, "request video byte limit exceeded") {
		t.Fatalf("compaction recovery should not need placeholders: %.500s", body)
	}
	// Live history keeps its original videos even though compaction replaced
	// the agent loop's retained copy.
	if len(history[0].Videos) != 1 || history[0].Videos[0].Data != "T0xEMQ==" {
		t.Fatalf("input history mutated: %+v", history[0].Videos)
	}
}

func TestVideoCapRecoveryFallsBackToOldestPlaceholders(t *testing.T) {
	var mu sync.Mutex
	var bodies []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		bodies = append(bodies, string(b))
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()

	var compactCalls atomic.Int32
	c := &Config{
		Client:       &llm.Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "chat"},
		Exec:         &tools.Executor{Root: t.TempDir(), VideoInput: true},
		MaxSteps:     1,
		ContextLimit: 0,
		CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
			compactCalls.Add(1)
			return "", llm.Usage{}, errors.New("summary provider unavailable")
		},
	}
	history := overCapVideoHistory()
	text, _, err := c.RunTask(context.Background(), history, "new clip")
	if err != nil {
		t.Fatalf("RunTask failed instead of omitting oldest over-cap videos: %v", err)
	}
	if text != "ok" {
		t.Fatalf("RunTask text = %q, want ok", text)
	}
	if compactCalls.Load() != 1 {
		t.Fatalf("compaction attempts = %d, want 1", compactCalls.Load())
	}
	mu.Lock()
	got := append([]string(nil), bodies...)
	mu.Unlock()
	if len(got) != 1 {
		t.Fatalf("HTTP requests = %d, want 1", len(got))
	}
	body := got[0]
	if strings.Contains(body, "T0xEMQ") {
		t.Fatalf("oldest video was not omitted from request: %.500s", body)
	}
	if strings.Contains(body, "T0xEMg") == false || strings.Contains(body, "TkVX") == false {
		t.Fatalf("newer and current videos should remain inline: %.500s", body)
	}
	if !strings.Contains(body, `[video omitted: request video byte limit exceeded]`) {
		t.Fatalf("request missing cap placeholder text: %.500s", body)
	}
	// The transient request view must not mutate live history.
	if len(history[0].Videos) != 1 || history[0].Videos[0].Data != "T0xEMQ==" {
		t.Fatalf("placeholder fallback mutated history: %+v", history[0].Videos)
	}
	if len(history[2].Videos) != 1 || len(history[4].Videos) != 1 {
		t.Fatalf("placeholder fallback mutated retained history: %+v", history)
	}
}

func TestVideoCapRecoveryRefusesOverCapCurrentTurn(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()

	var compactCalls atomic.Int32
	c := &Config{
		Client:       &llm.Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "chat"},
		Exec:         &tools.Executor{Root: t.TempDir(), VideoInput: true},
		MaxSteps:     1,
		ContextLimit: 0,
		CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
			compactCalls.Add(1)
			return "summary", llm.Usage{}, nil
		},
	}
	history := []llm.Message{{
		Role: "user", Kind: "task", Content: "watch huge",
		Videos: []llm.Video{{Path: "huge.mp4", MediaType: "video/mp4", Bytes: 120 << 20, Data: "QUFBQQ=="}},
	}}
	_, _, err := c.RunTask(context.Background(), history, "watch huge")
	if err == nil {
		t.Fatal("RunTask accepted a single over-cap current-turn video")
	}
	for _, want := range []string{"video", "per-request cap", "120.0 MiB", "remove or trim videos"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("error %q missing %q", err, want)
		}
	}
	if compactCalls.Load() != 0 {
		t.Fatalf("unrecoverable current turn attempted %d compactions, want 0", compactCalls.Load())
	}
	if calls.Load() != 0 {
		t.Fatalf("unrecoverable current turn sent %d HTTP requests, want 0", calls.Load())
	}
}
