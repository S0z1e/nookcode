package config

import (
	"os"
	"path/filepath"
	"testing"
)

func TestMCPLazyMountAndIdleConfig(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.json")
	raw := `{
		"mcpLazyMount": false,
		"mcpIdleMinutes": 0,
		"mcpServers": {
			"pinned": {"command": "echo", "keep": true}
		}
	}`
	if err := os.WriteFile(path, []byte(raw), 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := LoadExplicit(path)
	if err != nil {
		t.Fatalf("LoadExplicit failed: %v", err)
	}
	if f.MCPLazyMount == nil || *f.MCPLazyMount {
		t.Fatalf("MCPLazyMount = %v, want false", f.MCPLazyMount)
	}
	if f.MCPIdleMinutes == nil || *f.MCPIdleMinutes != 0 {
		t.Fatalf("MCPIdleMinutes = %v, want 0", f.MCPIdleMinutes)
	}
	if !f.MCPServers["pinned"].Keep {
		t.Fatal("expected pinned.keep to be true")
	}

	// Merge should override pointer fields cleanly.
	dst := &File{}
	Merge(dst, f)
	if dst.MCPLazyMount == nil || *dst.MCPLazyMount {
		t.Fatalf("merged MCPLazyMount = %v, want false", dst.MCPLazyMount)
	}
	if dst.MCPIdleMinutes == nil || *dst.MCPIdleMinutes != 0 {
		t.Fatalf("merged MCPIdleMinutes = %v, want 0", dst.MCPIdleMinutes)
	}
	if !dst.MCPServers["pinned"].Keep {
		t.Fatal("expected merged pinned.keep to be true")
	}

	// Negative mcpIdleMinutes must be rejected.
	neg := -1
	if err := Validate(&File{MCPIdleMinutes: &neg}); err == nil {
		t.Fatal("expected negative mcpIdleMinutes to fail validation")
	}
}
