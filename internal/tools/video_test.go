package tools

import (
	"encoding/base64"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeTinyMP4ForTest(t *testing.T, path string) []byte {
	t.Helper()
	// Minimal ISO BMFF ftyp box + payload marker (header check only; loader does not decode video frames).
	data := []byte{0, 0, 0, 0x20, 'f', 't', 'y', 'p', 'i', 's', 'o', 'm', 0, 0, 2, 0, 'm', 'p', '4', '2'}
	data = append(data, []byte("fake-video-payload")...)
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return data
}

func TestLoadVideoGatesCapabilityAndExtensions(t *testing.T) {
	root := t.TempDir()
	data := writeTinyMP4ForTest(t, filepath.Join(root, "tiny.mp4"))
	writeTinyMP4ForTest(t, filepath.Join(root, "corrupt.mp4"))
	os.WriteFile(filepath.Join(root, "corrupt.mp4"), []byte("not a video at all"), 0o600)
	os.WriteFile(filepath.Join(root, "pic.gif"), []byte("GIF89a"), 0o600)

	off := &Executor{Root: root, VideoInput: false}
	if _, err := off.LoadVideo("tiny.mp4"); err == nil || !strings.Contains(err.Error(), `add "video" to the model's input`) {
		t.Fatalf("LoadVideo with VideoInput=false err = %v, want video-input hint", err)
	}

	on := &Executor{Root: root, VideoInput: true}
	vid, err := on.LoadVideo("tiny.mp4")
	if err != nil {
		t.Fatalf("LoadVideo valid mp4 failed: %v", err)
	}
	if vid.MediaType != "video/mp4" || vid.Path != "tiny.mp4" || vid.Bytes != len(data) || len(vid.Digest) != 64 {
		t.Fatalf("loaded video metadata = %+v", vid)
	}
	raw, err := base64.StdEncoding.DecodeString(vid.Data)
	if err != nil || string(raw) != string(data) {
		t.Fatalf("video Data does not roundtrip original bytes: err=%v len=%d", err, len(raw))
	}

	for _, tc := range []struct{ path, wantSub string }{
		{"missing.mp4", ""},                  // missing file -> OS error
		{"corrupt.mp4", "not a valid video"}, // garbage content with .mp4 ext
		{"pic.gif", "not a supported video"},
		{".", "not a supported video"},
	} {
		if _, err := on.LoadVideo(tc.path); err == nil {
			t.Errorf("LoadVideo(%q) unexpectedly succeeded", tc.path)
		} else if tc.wantSub != "" && !strings.Contains(err.Error(), tc.wantSub) {
			t.Errorf("LoadVideo(%q) err = %q, want substring %q", tc.path, err.Error(), tc.wantSub)
		}
	}

	// WebM EBML magic accepted.
	webm := append([]byte{0x1A, 0x45, 0xDF, 0xA3}, make([]byte, 16)...)
	os.WriteFile(filepath.Join(root, "clip.webm"), webm, 0o600)
	wv, err := on.LoadVideo("clip.webm")
	if err != nil || wv.MediaType != "video/webm" {
		t.Fatalf("webm LoadVideo = %+v err=%v", wv, err)
	}

	// Size cap enforced.
	huge := append([]byte{0, 0, 0, 0x20, 'f', 't', 'y', 'p'}, make([]byte, MaxVideoBytes)...)
	os.WriteFile(filepath.Join(root, "huge.mp4"), huge, 0o600)
	if _, err := on.LoadVideo("huge.mp4"); err == nil || !strings.Contains(err.Error(), "cap") {
		t.Fatalf("oversized video err = %v, want size cap error", err)
	}
}
