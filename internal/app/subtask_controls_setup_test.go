package app

import (
	"os"
	"path/filepath"
	"testing"
)

func TestResolveSubtaskControls(t *testing.T) {
	if got := resolveSubtaskMaxDepth(nil); got != 0 {
		t.Fatalf("resolveSubtaskMaxDepth nil = %d, want 0", got)
	}
	if got := resolveSubtaskMaxDepth(intPtr(3)); got != 3 {
		t.Fatalf("resolveSubtaskMaxDepth 3 = %d, want 3", got)
	}
	for _, tc := range []struct {
		name     string
		new, old *int
		want     int
	}{
		{"both unset", nil, nil, 0},
		{"new wins", intPtr(6), intPtr(4), 6},
		{"legacy fallback", nil, intPtr(4), 4},
		{"new zero falls back to legacy", intPtr(0), intPtr(4), 4},
		{"both zero default", intPtr(0), intPtr(0), 0},
	} {
		if got := resolveSubtaskConcurrency(tc.new, tc.old); got != tc.want {
			t.Errorf("resolveSubtaskConcurrency(%s) = %d, want %d", tc.name, got, tc.want)
		}
	}
}

func TestSetupSubtaskControlsPlumbing(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	root := t.TempDir()
	p := filepath.Join(t.TempDir(), "cfg.json")
	body := `{
		"defaultProvider":"p","providers":{"p":{"baseUrl":"https://example.test/v1","api":"chat","model":"m","apiKey":"k"}},
		"subtaskMaxDepth":2,"subtaskConcurrency":6,"subtaskWorktree":false,"maxBackgroundSubtasks":3
	}`
	if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	a, err := Setup(Params{Root: root, ConfigPath: p})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()
	if a.Cfg.SubtaskMaxDepth != 2 || a.Cfg.MaxBackgroundSubtasks != 6 {
		t.Fatalf("subtask concurrency/depth not plumbed: %+v", a.Cfg)
	}
	if a.Cfg.SubtaskWorktree == nil || *a.Cfg.SubtaskWorktree || a.Cfg.SubtaskWorktreeEnabled() {
		t.Fatal("subtaskWorktree false not plumbed")
	}
}
