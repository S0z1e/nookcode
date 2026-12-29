package app

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSetupCompactionAndToolPruningPlumbing(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	root := t.TempDir()
	p := filepath.Join(t.TempDir(), "cfg.json")
	body := `{
		"defaultProvider":"p","providers":{"p":{"baseUrl":"https://example.test/v1","api":"chat","model":"m","apiKey":"k"}},
		"compactThreshold":0.5,"toolOutputPruning":false,"compactGapPass":false
	}`
	if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	a, err := Setup(Params{Root: root, ConfigPath: p})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()
	if a.Cfg.CompactThreshold != 0.5 {
		t.Fatalf("CompactThreshold = %v, want 0.5", a.Cfg.CompactThreshold)
	}
	if a.Cfg.ToolOutputPruning == nil || *a.Cfg.ToolOutputPruning {
		t.Fatal("toolOutputPruning false not plumbed")
	}
	if a.Cfg.CompactGapPass == nil || *a.Cfg.CompactGapPass {
		t.Fatal("compactGapPass false not plumbed")
	}
}
