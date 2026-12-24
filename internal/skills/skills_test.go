package skills

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadListsReferences(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, ".agents", "skills", "demo")
	if err := os.MkdirAll(filepath.Join(dir, "references"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "SKILL.md"), []byte("---\nname: demo\ndescription: A demo skill.\n---\n# Demo\nBody here.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "references", "api.md"), []byte("API details.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "references", "examples.md"), []byte("Examples.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	found := Discover(root)
	if len(found) != 1 {
		t.Fatalf("discovered %d skills, want 1", len(found))
	}
	sk := found[0]
	loaded, err := sk.Load()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(loaded, "Body here.") {
		t.Fatalf("Load() missing body: %q", loaded)
	}
	if !strings.Contains(loaded, "api.md") || !strings.Contains(loaded, "examples.md") {
		t.Fatalf("Load() missing references footer: %q", loaded)
	}
	if strings.Contains(loaded, "API details.") {
		t.Fatal("Load() must not inline reference contents")
	}
	refs, err := sk.References()
	if err != nil || len(refs) != 2 || refs[0].Name != "api.md" || refs[1].Name != "examples.md" {
		t.Fatalf("References() = %v, err = %v", refs, err)
	}
	// Load one reference file.
	content, err := sk.LoadReference("api.md")
	if err != nil || content != "API details.\n" {
		t.Fatalf("LoadReference(api.md) = %q, err = %v", content, err)
	}
	// Traversal and absolute paths are refused.
	for _, bad := range []string{"../SKILL.md", "../../etc/passwd", "/etc/passwd", "sub/../../SKILL.md"} {
		if _, err := sk.LoadReference(bad); err == nil {
			t.Fatalf("LoadReference(%q) should refuse", bad)
		}
	}
	// Unknown reference.
	if _, err := sk.LoadReference("missing.md"); err == nil {
		t.Fatal("LoadReference(missing.md) should error")
	}
}

func TestLoadWithoutReferences(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, ".agents", "skills", "plain")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "SKILL.md"), []byte("# Plain\nJust body.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	sk := Discover(root)[0]
	loaded, err := sk.Load()
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(loaded, "References") {
		t.Fatalf("Load() should not add a footer without references/: %q", loaded)
	}
}

func TestReferenceRejectsSymlinkEscape(t *testing.T) {
	dir, outside := t.TempDir(), t.TempDir()
	if err := os.WriteFile(filepath.Join(outside, "secret.md"), []byte("secret"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(dir, "references")); err != nil {
		t.Fatal(err)
	}
	sk := Skill{Path: filepath.Join(dir, "SKILL.md")}
	if _, err := sk.LoadReference("secret.md"); err == nil {
		t.Fatal("escaped reference directory")
	}
	if _, err := sk.References(); err == nil {
		t.Fatal("listed outside reference directory")
	}
}

func TestListingBoundsDescriptionAndTotalBytes(t *testing.T) {
	longDesc := strings.Repeat("word ", 60)
	list := make([]Skill, 120)
	for i := range list {
		list[i] = Skill{
			Name:        strings.Repeat("s", 12) + string(rune('a'+(i%26))),
			Description: longDesc,
		}
	}
	out := Listing(list)
	if len(out) > maxSkillListingBytes+256 {
		t.Fatalf("Listing too large: %d bytes", len(out))
	}
	if !strings.Contains(out, "more skills") {
		t.Fatalf("expected truncation summary in bounded listing: %q", out)
	}
	if !strings.Contains(out, "…") {
		t.Fatalf("expected long description truncation ellipsis")
	}
}
