package app

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The config declares a video-capable chat model, but -api or
// OPENAI_API_MODE switches the running client to a non-chat API. Config
// validation cannot see either override, so the attach itself must refuse
// instead of queueing a video the prompt view would silently replace with a
// placeholder.
func TestVideoAttachRefusedWhenRuntimeAPIIsNotChat(t *testing.T) {
	for _, tc := range []struct {
		name   string
		flag   string
		envAPI string
	}{
		{name: "api flag", flag: "responses"},
		{name: "OPENAI_API_MODE", envAPI: "anthropic"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("HOME", t.TempDir())
			t.Setenv("OPENAI_API_KEY", "test-key")
			t.Setenv("OPENAI_API_MODE", tc.envAPI)
			root := t.TempDir()
			cfg := `{"providers": {"mock": {"apiKey": "$OPENAI_API_KEY", "baseUrl": "http://127.0.0.1:1", "api": "chat", "models": [{"id": "mock", "input": ["text", "video"]}]}}}`
			if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o600); err != nil {
				t.Fatal(err)
			}
			writeTestMP4(t, root, "tiny.mp4")

			_, err := Setup(Params{WorkspaceTrust: "trust", Root: root, Mode: "auto", API: tc.flag, Videos: []string{"tiny.mp4"}})
			if err == nil || !strings.Contains(err.Error(), `api "chat"`) {
				t.Fatalf("-video with non-chat runtime api err = %v, want a refusal naming api \"chat\"", err)
			}

			a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, Mode: "auto", API: tc.flag})
			if err != nil {
				t.Fatalf("Setup without video: %v", err)
			}
			defer a.Store.Close()
			if a.Cfg.Exec.VideoInput {
				t.Fatalf("Exec.VideoInput = true with api %q, want false", a.Cfg.Client.API)
			}
			if _, err := a.AttachVideo("tiny.mp4"); err == nil || !strings.Contains(err.Error(), `api "chat"`) {
				t.Fatalf("AttachVideo with api %q err = %v, want refusal", a.Cfg.Client.API, err)
			}
			if len(a.PendingVideos) != 0 {
				t.Fatalf("pending videos = %d, want 0", len(a.PendingVideos))
			}
		})
	}
}
