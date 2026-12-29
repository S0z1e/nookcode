package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeSubtaskConfigFile(t *testing.T, body string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "runtime.json")
	if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestSubtaskControlsConfigLoad(t *testing.T) {
	f, err := LoadExplicit(writeSubtaskConfigFile(t, `{}`))
	if err != nil {
		t.Fatal(err)
	}
	if f.SubtaskConcurrency != nil || f.SubtaskMaxDepth != nil || f.SubtaskWorktree != nil {
		t.Fatalf("expected nil subtask fields by default: %+v", f)
	}
	f, err = LoadExplicit(writeSubtaskConfigFile(t, `{"subtaskConcurrency":5,"subtaskMaxDepth":2,"subtaskWorktree":false}`))
	if err != nil {
		t.Fatal(err)
	}
	if f.SubtaskConcurrency == nil || *f.SubtaskConcurrency != 5 ||
		f.SubtaskMaxDepth == nil || *f.SubtaskMaxDepth != 2 ||
		f.SubtaskWorktree == nil || *f.SubtaskWorktree {
		t.Fatalf("subtask fields not parsed: %+v", f)
	}
}

func TestSubtaskControlsConfigValidation(t *testing.T) {
	cases := []struct{ field, wantErr string }{
		{`"subtaskMaxDepth": 0`, ""},
		{`"subtaskMaxDepth": 8`, ""},
		{`"subtaskMaxDepth": -1`, "subtaskMaxDepth"},
		{`"subtaskMaxDepth": 9`, "subtaskMaxDepth"},
		{`"subtaskConcurrency": 0`, ""},
		{`"subtaskConcurrency": 32`, ""},
		{`"subtaskConcurrency": -1`, "subtaskConcurrency"},
		{`"subtaskConcurrency": 33`, "subtaskConcurrency"},
		{`"subtaskWorktree": false`, ""},
		{`"subtaskWorktree": "no"`, "subtaskWorktree"},
	}
	for _, tc := range cases {
		t.Run(strings.NewReplacer(`"`, "", `:`, ``).Replace(tc.field), func(t *testing.T) {
			_, err := LoadExplicit(writeSubtaskConfigFile(t, `{`+tc.field+`}`))
			if tc.wantErr == "" && err != nil {
				t.Fatalf("LoadExplicit(%s) error = %v, want nil", tc.field, err)
			}
			if tc.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tc.wantErr)) {
				t.Fatalf("LoadExplicit(%s) error = %v, want containing %q", tc.field, err, tc.wantErr)
			}
		})
	}
}

func TestSubtaskControlsExampleConfig(t *testing.T) {
	f, err := LoadExplicit(filepath.Join("..", "..", "config.example.json"))
	if err != nil {
		t.Fatalf("LoadExplicit(config.example.json): %v", err)
	}
	if f.SubtaskMaxDepth == nil || *f.SubtaskMaxDepth != 1 ||
		f.SubtaskConcurrency == nil || *f.SubtaskConcurrency != 2 ||
		f.SubtaskWorktree == nil || !*f.SubtaskWorktree {
		t.Fatalf("config.example.json subtask fields = %+v, want maxDepth=1 concurrency=2 worktree=true", f)
	}
}

func TestSubtaskControlsConfigMerge(t *testing.T) {
	depth, conc := 3, 6
	b := false
	src := &File{SubtaskMaxDepth: &depth, SubtaskConcurrency: &conc, SubtaskWorktree: &b}
	dst := &File{}
	Merge(dst, src)
	depth, conc, b = 1, 1, true
	if dst.SubtaskMaxDepth == nil || *dst.SubtaskMaxDepth != 3 ||
		dst.SubtaskConcurrency == nil || *dst.SubtaskConcurrency != 6 ||
		dst.SubtaskWorktree == nil || *dst.SubtaskWorktree {
		t.Fatalf("Merge did not deep-clone subtask fields: %+v", dst)
	}
}
