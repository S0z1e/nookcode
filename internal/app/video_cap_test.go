package app

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"nook/internal/llm"
)

func writeSparseTestMP4(t *testing.T, root, name string, size int) {
	t.Helper()
	f, err := os.Create(filepath.Join(root, name))
	if err != nil {
		t.Fatal(err)
	}
	header := make([]byte, 16)
	copy(header[4:], "ftyp")
	header[12] = 'x'
	if _, err := f.Write(header); err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(int64(size)); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestAttachVideoPrechecksRequestCap(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	root := t.TempDir()
	cfg := `{"defaultProvider":"mock","defaultModel":"vid-model","providers":{"mock":{
		"apiKey":"test-key","baseUrl":"http://127.0.0.1:1","api":"chat",
		"models":[{"id":"vid-model","input":["text","image","video"],"contextWindow":1000000}]
	}}}`
	if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o600); err != nil {
		t.Fatal(err)
	}
	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, Mode: "auto", MaxSteps: 1})
	if err != nil {
		t.Fatalf("Setup: %v", err)
	}
	defer a.Store.Close()

	const fiftyMiB = 50 << 20
	for i := 0; i < 4; i++ {
		writeSparseTestMP4(t, root, fmt.Sprintf("clip%d.mp4", i+1), fiftyMiB)
	}
	for i := 0; i < 4; i++ {
		vid, err := a.AttachVideo(fmt.Sprintf("clip%d.mp4", i+1))
		if i < 2 {
			if err != nil {
				t.Fatalf("attach %d of 50 MiB video failed: %v", i+1, err)
			}
			if vid.Bytes != fiftyMiB {
				t.Fatalf("attached video %d bytes = %d, want %d", i+1, vid.Bytes, fiftyMiB)
			}
			continue
		}
		if err == nil {
			t.Fatalf("attach %d of 50 MiB video was accepted over the request cap", i+1)
		}
		for _, want := range []string{"per-request cap", "150.0 MiB", "remove attached videos", "new session", "compaction"} {
			if !strings.Contains(err.Error(), want) {
				t.Fatalf("attach %d error %q missing %q", i+1, err, want)
			}
		}
	}
	if len(a.PendingVideos) != 2 {
		t.Fatalf("pending videos = %d after cap refusals, want 2", len(a.PendingVideos))
	}

	// Historical inline videos count together with the new candidate.
	a.PendingVideos = nil
	a.History = []llm.Message{{
		Role: "user", Kind: "task", Content: "old clip",
		Videos: []llm.Video{{Path: "old.mp4", MediaType: "video/mp4", Bytes: 60 << 20, Data: "QUFBQQ=="}},
	}}
	if _, err := a.AttachVideo("clip1.mp4"); err == nil {
		t.Fatal("AttachVideo ignored historical video bytes in the request cap")
	} else if !strings.Contains(err.Error(), "per-request cap") || !strings.Contains(err.Error(), "110.0 MiB") {
		t.Fatalf("historical cap error = %q, want total and cap details", err)
	}
	if len(a.PendingVideos) != 0 {
		t.Fatalf("rejected historical-over-cap attach queued %d videos", len(a.PendingVideos))
	}

	// A missing historical blob is sent as placeholder text, not inline bytes.
	a.History[0].Videos[0].Data = ""
	if _, err := a.AttachVideo("clip1.mp4"); err != nil {
		t.Fatalf("AttachVideo counted unavailable historical blob toward request cap: %v", err)
	}
	if len(a.PendingVideos) != 1 {
		t.Fatalf("pending videos = %d after valid attach, want 1", len(a.PendingVideos))
	}
}
