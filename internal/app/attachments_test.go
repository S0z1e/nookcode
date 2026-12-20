package app

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"nook/internal/agent"
	"nook/internal/tools"
)

func TestAttachFileRejectsBinaryAndBoundsQueue(t *testing.T) {
	root := t.TempDir()
	a := App{Cfg: &agent.Config{Exec: &tools.Executor{Root: root}}}
	write := func(dir, name, data string) string {
		t.Helper()
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte(data), 0o600); err != nil {
			t.Fatal(err)
		}
		return path
	}
	write(root, "binary.dat", "text\x00")
	write(root, "large.log", strings.Repeat("x", tools.MaxTextAttachmentBytes+1))
	for _, path := range []string{"", ".", "binary.dat", "large.log"} {
		if _, err := a.AttachFile(path); err == nil {
			t.Errorf("AttachFile(%q) should fail", path)
		}
	}
	if len(a.PendingFiles) != 0 {
		t.Fatal("failed attachments entered the queue")
	}
	maxFile := write(t.TempDir(), "outside.log", strings.Repeat("x", tools.MaxTextAttachmentBytes))
	if _, err := a.AttachFile(maxFile); err != nil {
		t.Fatal(err)
	}
	write(root, "small.log", "x")
	if _, err := a.AttachFile("small.log"); err == nil || len(a.PendingFiles) != 1 {
		t.Fatalf("aggregate limit was not enforced: err=%v, queued=%d", err, len(a.PendingFiles))
	}
}

func TestImageAttachAndSend(t *testing.T) {
	var bodies []string
	srv := sseMockServer(t, func(body []byte) {
		bodies = append(bodies, string(body))
	})
	defer srv.Close()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OPENAI_API_KEY", "test-key")
	t.Setenv("OPENAI_BASE_URL", srv.URL)
	root := t.TempDir()
	cfg := `{"providers": {"mock": {"apiKey": "$OPENAI_API_KEY", "baseUrl": "http://127.0.0.1:1", "api": "chat", "models": [{"id": "mock", "input": ["text", "image"]}]}}}`
	if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	writeTestPNG(t, root, "pic.png")

	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, Mode: "auto", MaxSteps: 5, Images: []string{"pic.png"}})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()
	if len(a.PendingImages) != 1 || a.PendingImages[0].MediaType != "image/png" {
		t.Fatalf("pending = %+v", a.PendingImages)
	}
	var printed []string
	r := &Runner{App: a, Print: func(format string, args ...any) {
		printed = append(printed, fmt.Sprintf(format, args...))
	}}
	if quit := r.Handle(context.Background(), "describe the image"); quit {
		t.Fatal("task should not quit")
	}
	if len(a.PendingImages) != 0 {
		t.Fatal("pending images should clear after the turn")
	}
	if len(bodies) != 1 || !strings.Contains(bodies[0], "image_url") || !strings.Contains(bodies[0], "data:image/png;base64,") {
		t.Fatalf("request body has no image part: %v", bodies)
	}
	if quit := r.Handle(context.Background(), "/image pic.png"); quit {
		t.Fatal("/image should not quit")
	}
	if len(a.PendingImages) != 1 {
		t.Fatalf("pending after /image = %d, want 1", len(a.PendingImages))
	}
	if !strings.Contains(strings.Join(printed, "\n"), "Attached pic.png") {
		t.Fatalf("no attach confirmation: %v", printed)
	}
	if quit := r.Handle(context.Background(), "again"); quit {
		t.Fatal("task should not quit")
	}
	if len(bodies) != 2 || !strings.Contains(bodies[1], "image_url") {
		t.Fatalf("second request has no image part: %v", bodies)
	}
	printed = nil
	r.Handle(context.Background(), "/image")
	if !strings.Contains(strings.Join(printed, "\n"), "No images attached") {
		t.Fatalf("/image with no arg = %v", printed)
	}
	if _, err := Setup(Params{WorkspaceTrust: "trust", Root: root, Mode: "auto", MaxSteps: 5, Images: []string{"gone.png"}}); err == nil {
		t.Fatal("missing -image file should fail setup")
	}
}

func TestImageRefusedWithoutInput(t *testing.T) {
	a, r, printed, root := newTestRunner(t, true, func(root string) {
		writeTestPNG(t, root, "pic.png")
	})
	r.Handle(context.Background(), "/image pic.png")
	if len(a.PendingImages) != 0 {
		t.Fatal("refused image must not queue")
	}
	if !strings.Contains(strings.Join(*printed, "\n"), "image input is not enabled") {
		t.Fatalf("/image refusal = %v", *printed)
	}
	if _, err := Setup(Params{WorkspaceTrust: "trust", Root: root, Mode: "auto", MaxSteps: 5, Images: []string{"pic.png"}}); err == nil || !strings.Contains(err.Error(), "image input is not enabled") {
		t.Fatalf("-image setup err = %v, want the image-input hint", err)
	}
}
