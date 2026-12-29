package app

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"nook/internal/llm"
	"nook/internal/session"
)

func writeTestMP4(t *testing.T, root, name string) {
	t.Helper()
	data := append([]byte{0, 0, 0, 0x20, 'f', 't', 'y', 'p', 'i', 's', 'o', 'm', 0, 0, 2, 0}, []byte("test-mp4-body")...)
	if err := os.WriteFile(filepath.Join(root, name), data, 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestVideoAttachAndSend(t *testing.T) {
	var bodies []string
	srv := sseMockServer(t, func(body []byte) {
		bodies = append(bodies, string(body))
	})
	defer srv.Close()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OPENAI_API_KEY", "test-key")
	t.Setenv("OPENAI_BASE_URL", srv.URL)
	root := t.TempDir()
	cfg := `{"providers": {"mock": {"apiKey": "$OPENAI_API_KEY", "baseUrl": "http://127.0.0.1:1", "api": "chat", "models": [{"id": "mock", "input": ["text", "image", "video"]}]}}}`
	if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o600); err != nil {
		t.Fatal(err)
	}
	writeTestMP4(t, root, "tiny.mp4")

	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, Mode: "auto", MaxSteps: 5, Videos: []string{"tiny.mp4"}})
	if err != nil {
		t.Fatalf("Setup with -video failed: %v", err)
	}
	defer a.Store.Close()
	if len(a.PendingVideos) != 1 || a.PendingVideos[0].MediaType != "video/mp4" {
		t.Fatalf("pending videos = %+v", a.PendingVideos)
	}
	var printed []string
	r := &Runner{App: a, Print: func(format string, args ...any) {
		printed = append(printed, fmt.Sprintf(format, args...))
	}}
	if quit := r.Handle(context.Background(), "what color is the video"); quit {
		t.Fatal("task should not quit")
	}
	if len(a.PendingVideos) != 0 {
		t.Fatal("pending videos should clear after the turn")
	}
	if len(bodies) != 1 || !strings.Contains(bodies[0], `"video_url"`) || !strings.Contains(bodies[0], "data:video/mp4;base64,") || strings.Contains(bodies[0], `"image_url"`) {
		t.Fatalf("request body should carry video_url data URI and no image_url: %v", bodies)
	}

	if quit := r.Handle(context.Background(), "/video tiny.mp4"); quit {
		t.Fatal("/video should not quit")
	}
	if len(a.PendingVideos) != 1 {
		t.Fatalf("pending after /video = %d, want 1", len(a.PendingVideos))
	}
	printed = nil
	r.Handle(context.Background(), "/video")
	if !strings.Contains(strings.Join(printed, "\n"), "tiny.mp4") {
		t.Fatalf("/video listing = %v", printed)
	}
	if _, err := Setup(Params{WorkspaceTrust: "trust", Root: root, Mode: "auto", MaxSteps: 5, Videos: []string{"gone.mp4"}}); err == nil {
		t.Fatal("missing -video file should fail setup")
	}

	// Switching to a model without video input while a video is pending is refused.
	switchRoot := t.TempDir()
	switchCfg := `{"defaultProvider":"mock","defaultModel":"vid-model","providers":{"mock":{"apiKey":"$OPENAI_API_KEY","baseUrl":"http://127.0.0.1:1","api":"chat","models":[{"id":"vid-model","input":["text","video"]},{"id":"text-only","input":["text"]}]}}}`
	if err := os.WriteFile(filepath.Join(switchRoot, ".nook.json"), []byte(switchCfg), 0o600); err != nil {
		t.Fatal(err)
	}
	writeTestMP4(t, switchRoot, "tiny.mp4")
	sa, err := Setup(Params{WorkspaceTrust: "trust", Root: switchRoot, Mode: "auto", Videos: []string{"tiny.mp4"}})
	if err != nil {
		t.Fatalf("Setup vid-model: %v", err)
	}
	defer sa.Store.Close()
	if _, _, _, err := sa.SwitchModel("", "text-only"); err == nil || !strings.Contains(err.Error(), "video") {
		t.Fatalf("SwitchModel to non-video model with pending video err = %v", err)
	}
}

func TestVideoRefusedWithoutInput(t *testing.T) {
	root := t.TempDir()
	cfg := `{"providers": {"mock": {"apiKey": "$OPENAI_API_KEY", "baseUrl": "http://127.0.0.1:1", "api": "chat", "models": [{"id": "mock", "input": ["text", "image"]}]}}}`
	if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o600); err != nil {
		t.Fatal(err)
	}
	writeTestMP4(t, root, "tiny.mp4")
	t.Setenv("OPENAI_API_KEY", "test-key")

	_, err := Setup(Params{WorkspaceTrust: "trust", Root: root, Mode: "auto", Videos: []string{"tiny.mp4"}})
	if err == nil || !strings.Contains(err.Error(), "video input is not enabled") {
		t.Fatalf("-video without model video input err = %v, want video input is not enabled", err)
	}
}

func TestVideoHistoryRestoresFromImmutableBlobs(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OPENAI_API_KEY", "test")
	root := t.TempDir()
	writeMockProvider(t, root)
	writeTestMP4(t, root, "clip.mp4")
	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, Mode: "auto"})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()
	a.Cfg.Exec.VideoInput = true
	vid, err := a.Cfg.Exec.LoadVideo("clip.mp4")
	if err != nil {
		t.Fatal(err)
	}
	if err := a.Store.Append(llm.Message{Role: "user", Kind: "task", Content: "watch", Videos: []llm.Video{vid}}); err != nil {
		t.Fatal(err)
	}
	// Origin file is deleted; historical bytes must still come from the saved blob store.
	if err := os.Remove(filepath.Join(root, "clip.mp4")); err != nil {
		t.Fatal(err)
	}
	history, err := session.Load(a.Store.ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(history[0].Videos) != 1 || history[0].Videos[0].Data != "" {
		t.Fatalf("loaded transcript must carry video metadata without inline bytes: %+v", history)
	}
	a.hydrateImages(history)
	if history[0].Videos[0].Data != vid.Data || history[0].Videos[0].Unavailable != "" {
		t.Fatalf("hydrated video mismatch: dataLen=%d want=%d unavail=%q", len(history[0].Videos[0].Data), len(vid.Data), history[0].Videos[0].Unavailable)
	}
}
