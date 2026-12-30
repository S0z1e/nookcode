package subagents

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseFrontmatterAndBody(t *testing.T) {
	text := "---\nname: go-reviewer\ndescription: \"Reviews Go diffs\"\nprofile: reviewer\ntools: [read, grep, lsp]\nmaxSteps: 30\nmodel: reader-small\n---\nCheck error handling.\n"
	got, err := Parse("file", text, "/x/go-reviewer.md")
	if err != nil {
		t.Fatal(err)
	}
	if got.Name != "go-reviewer" || got.Description != "Reviews Go diffs" || got.Profile != ProfileReviewer ||
		strings.Join(got.Tools, ",") != "read,grep,lsp" || got.MaxSteps != 30 || got.Model != "reader-small" || got.Prompt != "Check error handling." {
		t.Fatalf("parsed %+v", got)
	}
	plain, err := Parse("notes", "Just instructions.", "")
	if err != nil || plain.Name != "notes" || plain.Profile != ProfileExplore || plain.Tools != nil || plain.Prompt != "Just instructions." {
		t.Fatalf("no frontmatter: %+v err=%v", plain, err)
	}
	bare, err := Parse("x", "---\ntools: read, glob\n---\n", "")
	if err != nil || strings.Join(bare.Tools, ",") != "read,glob" || bare.Prompt != "" {
		t.Fatalf("comma tools: %+v err=%v", bare, err)
	}
	none, err := Parse("x", "---\ntools: []\n---\nbody", "")
	if err != nil || none.Tools == nil || len(none.Tools) != 0 {
		t.Fatalf("empty tools must mean no tools: %+v err=%v", none, err)
	}
}

func TestParseRejectsInvalidTypes(t *testing.T) {
	for name, text := range map[string]string{
		"bad name":     "---\nname: Bad Name\n---\n",
		"bad profile":  "---\nprofile: admin\n---\n",
		"zero steps":   "---\nmaxSteps: 0\n---\n",
		"huge steps":   "---\nmaxSteps: 501\n---\n",
		"long prompt":  "---\nname: ok\n---\n" + strings.Repeat("x", MaxPromptBytes+1),
		"long model":   "---\nmodel: " + strings.Repeat("m", maxModelIDBytes+1) + "\n---\n",
		"many tools":   "---\ntools: " + strings.Repeat("read,", maxToolsPerType+1) + "\n---\n",
		"default name": "body only",
	} {
		fallback := "ok"
		if name == "default name" {
			fallback = "Has Spaces"
		}
		if _, err := Parse(fallback, text, ""); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestDiscoverTrustOrderAndShadowing(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	root := t.TempDir()
	write := func(dir, file, text string) {
		t.Helper()
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, file), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	global := filepath.Join(home, ".config", "nook", "agents")
	project := filepath.Join(root, ".agents", "agents")
	write(global, "shared.md", "---\ndescription: global\n---\nG")
	write(global, "zeta.md", "Z")
	write(project, "shared.md", "---\ndescription: project\n---\nP")
	write(project, "alpha.md", "A")
	write(project, "broken.md", "---\nprofile: root\n---\n")
	write(project, "ignored.txt", "not an agent")

	types, errs := DiscoverForTrust(root, true)
	if got := strings.Join(Names(types), ","); got != "alpha,shared,zeta" {
		t.Fatalf("trusted names = %s", got)
	}
	if shared, _ := Find(types, "shared"); shared.Description != "project" {
		t.Fatalf("project type must win in a trusted workspace: %+v", shared)
	}
	if len(errs) != 1 || !strings.Contains(errs[0].Error(), "broken.md") {
		t.Fatalf("errs = %v", errs)
	}

	types, errs = DiscoverForTrust(root, false)
	if got := strings.Join(Names(types), ","); got != "shared,zeta" || len(errs) != 0 {
		t.Fatalf("untrusted names = %s errs=%v", got, errs)
	}
	if shared, _ := Find(types, "shared"); shared.Description != "global" {
		t.Fatalf("an untrusted project must not shadow a global type: %+v", shared)
	}
}

func TestDiscoverRefusesSymlinkEscape(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	root := t.TempDir()
	dir := filepath.Join(root, ".agents", "agents")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	outside := filepath.Join(t.TempDir(), "secret.md")
	if err := os.WriteFile(outside, []byte("secret"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(dir, "leak.md")); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	types, errs := DiscoverForTrust(root, true)
	if len(types) != 0 || len(errs) != 1 {
		t.Fatalf("symlink escape loaded: types=%+v errs=%v", types, errs)
	}
}

func TestListingIsStableAndBounded(t *testing.T) {
	if Listing(nil) != "" {
		t.Fatal("empty listing must add nothing")
	}
	types := []Type{{Name: "a", Profile: ProfileExplore, Description: "first"}, {Name: "b", Profile: ProfileCoder}}
	got := Listing(types)
	if !strings.Contains(got, "agent=<name>") || !strings.Contains(got, "- a (explore): first\n") || !strings.Contains(got, "- b (coder)\n") {
		t.Fatalf("listing = %q", got)
	}
	many := make([]Type, 200)
	for i := range many {
		many[i] = Type{Name: "agent", Profile: ProfileExplore, Description: strings.Repeat("d", 200)}
	}
	if got := Listing(many); len(got) > maxListingBytes+200 || !strings.Contains(got, "more agent types") {
		t.Fatalf("listing not bounded: %d bytes", len(got))
	}
}
