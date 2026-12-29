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

func TestVideoCapRecoveryPreservesTextHistoryWithoutCompaction(t *testing.T) {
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
	if compactCalls.Load() != 0 {
		t.Fatalf("video-only over-cap request ran %d summary compactions, want 0", compactCalls.Load())
	}
	mu.Lock()
	got := append([]string(nil), bodies...)
	mu.Unlock()
	if len(got) != 1 {
		t.Fatalf("HTTP requests = %d, want 1", len(got))
	}
	body := got[0]
	// Text history is kept verbatim; only the oldest over-cap video becomes
	// placeholder text in the transient request view.
	for _, want := range []string{"first clip", "saw first", "second clip", "saw second", "new clip"} {
		if !strings.Contains(body, want) {
			t.Fatalf("request after cap fit lost text history %q: %.500s", want, body)
		}
	}
	if !strings.Contains(body, `"video_url"`) || !strings.Contains(body, "TkVX") {
		t.Fatalf("request after cap fit missing current-turn video: %.500s", body)
	}
	if strings.Contains(body, "T0xEMQ") {
		t.Fatalf("request after cap fit still carried oldest video: %.500s", body)
	}
	if !strings.Contains(body, "T0xEMg") {
		t.Fatalf("request after cap fit dropped newer history video that still fits: %.500s", body)
	}
	if !strings.Contains(body, `[video omitted: request video byte limit exceeded]`) {
		t.Fatalf("request missing cap placeholder text: %.500s", body)
	}
	// Live history keeps its original videos even though the request view
	// replaced one with a placeholder.
	if len(history[0].Videos) != 1 || history[0].Videos[0].Data != "T0xEMQ==" {
		t.Fatalf("input history mutated: %+v", history[0].Videos)
	}
}

func TestVideoCapRecoveryOmitsOldestVideosFirstWithoutCompaction(t *testing.T) {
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
	history := []llm.Message{
		{Role: "user", Kind: "task", Content: "clip one", Videos: []llm.Video{{
			Path: "old1.mp4", MediaType: "video/mp4", Bytes: 50 << 20, Data: "T0xEMQ==",
		}}},
		{Role: "assistant", Content: "saw one"},
		{Role: "user", Kind: "task", Content: "clip two", Videos: []llm.Video{{
			Path: "old2.mp4", MediaType: "video/mp4", Bytes: 40 << 20, Data: "T0xEMg==",
		}}},
		{Role: "assistant", Content: "saw two"},
		{Role: "user", Kind: "task", Content: "clip three", Videos: []llm.Video{{
			Path: "old3.mp4", MediaType: "video/mp4", Bytes: 40 << 20, Data: "T0xEMw==",
		}}},
		{Role: "assistant", Content: "saw three"},
		{Role: "user", Kind: "task", Content: "new clip", Videos: []llm.Video{{
			Path: "new.mp4", MediaType: "video/mp4", Bytes: 30 << 20, Data: "TkVX",
		}}},
	}
	text, _, err := c.RunTask(context.Background(), history, "new clip")
	if err != nil {
		t.Fatalf("RunTask failed instead of omitting oldest over-cap videos: %v", err)
	}
	if text != "ok" {
		t.Fatalf("RunTask text = %q, want ok", text)
	}
	if compactCalls.Load() != 0 {
		t.Fatalf("video-only over-cap request ran %d summary compactions, want 0", compactCalls.Load())
	}
	mu.Lock()
	got := append([]string(nil), bodies...)
	mu.Unlock()
	if len(got) != 1 {
		t.Fatalf("HTTP requests = %d, want 1", len(got))
	}
	body := got[0]
	for _, old := range []string{"T0xEMQ", "T0xEMg"} {
		if strings.Contains(body, old) {
			t.Fatalf("over-cap request still carried video %s: %.500s", old, body)
		}
	}
	for _, keep := range []string{"T0xEMw", "TkVX"} {
		if !strings.Contains(body, keep) {
			t.Fatalf("request dropped video %s that fits the cap: %.500s", keep, body)
		}
	}
	if n := strings.Count(body, `[video omitted: request video byte limit exceeded]`); n != 2 {
		t.Fatalf("cap placeholder count = %d, want 2: %.500s", n, body)
	}
	for _, want := range []string{"clip one", "clip two", "clip three", "new clip"} {
		if !strings.Contains(body, want) {
			t.Fatalf("request after cap fit lost text history %q: %.500s", want, body)
		}
	}
	// The transient request view must not mutate live history.
	if len(history[0].Videos) != 1 || history[0].Videos[0].Data != "T0xEMQ==" {
		t.Fatalf("placeholder fallback mutated history: %+v", history[0].Videos)
	}
	for _, idx := range []int{2, 4, 6} {
		if len(history[idx].Videos) != 1 {
			t.Fatalf("placeholder fallback mutated retained history[%d]: %+v", idx, history[idx])
		}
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
