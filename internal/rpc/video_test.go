package rpc

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"nook/internal/app"
)

func TestSlashVideoCommands(t *testing.T) {
	for line, wantType := range map[string]string{
		"/video":       "list_pending_videos",
		"/video a.mp4": "attach_video",
	} {
		cmd, ok := app.ParseSlashCommand(line)
		if !ok || cmd.RPCType != wantType {
			t.Fatalf("ParseSlashCommand(%q) = (%+v, %v), want RPCType %q", line, cmd, ok, wantType)
		}
		if req := slashToRequest("id", cmd); req.Type != wantType {
			t.Fatalf("slashToRequest(%q).Type = %q, want %q", line, req.Type, wantType)
		}
	}
	if req := slashToRequest("id", mustParseSlash(t, "/video clip.mp4")); req.Path != "clip.mp4" {
		t.Fatalf("attach_video Path = %q, want clip.mp4", req.Path)
	}
}

func mustParseSlash(t *testing.T, s string) app.SlashCommand {
	t.Helper()
	cmd, ok := app.ParseSlashCommand(s)
	if !ok {
		t.Fatalf("expected valid slash command %q", s)
	}
	return cmd
}

func TestAttachVideoRPC(t *testing.T) {
	d, a, root, _ := startTestDriver(t, "auto", []fakeStep{{kind: "text", text: "Red."}})
	mp4 := append([]byte{0, 0, 0, 0x20, 'f', 't', 'y', 'p', 'i', 's', 'o', 'm', 0, 0, 2, 0}, []byte("payload")...)
	if err := os.WriteFile(filepath.Join(root, "tiny.mp4"), mp4, 0o644); err != nil {
		t.Fatal(err)
	}
	a.Cfg.Exec.VideoInput = true

	// Unsupported model refuses attach_video and never falls back to text attach_file.
	a.Cfg.Exec.VideoInput = false
	d.send(map[string]any{"id": "v0", "type": "attach_video", "path": "tiny.mp4"})
	resp := d.waitFor("error", 5*time.Second)
	if resp["id"] != "v0" || len(a.PendingVideos) != 0 || len(a.PendingFiles) != 0 {
		t.Fatalf("refused attach_video = %v (pendingV=%d pendingF=%d)", resp, len(a.PendingVideos), len(a.PendingFiles))
	}
	a.Cfg.Exec.VideoInput = true

	d.send(map[string]any{"id": "v1", "type": "attach_video", "path": "missing.mp4"})
	resp = d.waitFor("error", 5*time.Second)
	if resp["id"] != "v1" || len(a.PendingVideos) != 0 {
		t.Fatalf("missing video attach = %v", resp)
	}

	d.send(map[string]any{"id": "v2", "type": "attach_video", "path": "tiny.mp4"})
	resp = d.waitFor("response", 5*time.Second)
	data, _ := resp["data"].(map[string]any)
	if data["attached"] != true || data["media_type"] != "video/mp4" {
		t.Fatalf("attach_video response = %v", resp)
	}

	d.send(map[string]any{"id": "v3", "type": "list_pending_videos"})
	resp = d.waitFor("response", 5*time.Second)
	data, _ = resp["data"].(map[string]any)
	vids, _ := data["videos"].([]any)
	if len(vids) != 1 {
		t.Fatalf("list_pending_videos = %v, want 1 video", data)
	}

	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "describe video"})
	d.waitFor("response", 5*time.Second)
	settled := d.waitFor("agent_settled", 10*time.Second)
	if settled["error"] != nil {
		t.Fatalf("settled with error: %v", settled["error"])
	}
	if len(a.PendingVideos) != 0 {
		t.Fatal("pending videos should clear after the turn")
	}
	d.quit(t)
}
