package agentdef

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func write(t *testing.T, dir, name, body string) {
	t.Helper()
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
}

func def(front string) string { return "---\n" + front + "\n---\nDo the review.\n" }

func setHome(t *testing.T) string {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	return filepath.Join(home, ".nook", "agents")
}

func TestParse(t *testing.T) {
	d, err := parse("sec", def("description: security review\ntools: Read, grep, Bash\nmodel: inherit\nmcpServers: db, issues\ncolor: red"))
	if err != nil {
		t.Fatal(err)
	}
	if d.Name != "sec" || d.Prompt != "Do the review." || d.Model != "inherit" || !d.Writable() ||
		!slices.Equal(d.Tools, []string{"read", "grep", "bash"}) || !slices.Equal(d.MCPServers, []string{"db", "issues"}) {
		t.Fatalf("definition = %+v", d)
	}
	d, err = parse("ro", def("description: x"))
	if err != nil || d.Writable() || !slices.Contains(d.Tools, "read") {
		t.Fatalf("omitted tools must default to read-only: %+v err=%v", d, err)
	}
	for name, body := range map[string]string{
		"no frontmatter":     "just text",
		"unclosed":           "---\ndescription: x\n",
		"no description":     def("name: a"),
		"no prompt":          "---\ndescription: x\n---\n",
		"unknown tool":       def("description: x\ntools: read, teleport"),
		"unavailable tool":   def("description: x\ntools: webfetch"),
		"empty tools":        def("description: x\ntools:"),
		"yaml list":          def("description: x\ntools:\n  - read"),
		"disallowed":         def("description: x\ndisallowedTools: bash"),
		"reserved":           def("name: Reviewer\ndescription: x"),
		"bad name":           def("name: a b\ndescription: x"),
		"empty server list":  def("description: x\nmcpServers: []"),
		"indented key value": def("description: x\n  tools: read"),
	} {
		if d, err := parse("a", body); err == nil {
			t.Errorf("%s: parsed %+v", name, d)
		}
	}
}

func TestDiscoverOrderPrecedenceAndTrust(t *testing.T) {
	user := setHome(t)
	root := t.TempDir()
	project := filepath.Join(root, ".agents", "agents")
	write(t, user, "zeta.md", def("description: user zeta"))
	write(t, user, "shared.md", def("description: user shared"))
	write(t, user, "broken.md", "nope")
	write(t, user, "notes.txt", "ignored")
	write(t, project, "shared.md", def("description: project shared"))
	write(t, project, "alpha.md", def("description: project alpha\ntools: edit"))

	names := func(defs []Definition) (out []string) {
		for _, d := range defs {
			out = append(out, d.Name+"="+d.Description)
		}
		return out
	}
	got, errs := Discover(root, false)
	if want := []string{"shared=user shared", "zeta=user zeta"}; !slices.Equal(names(got), want) || len(errs) != 1 {
		t.Fatalf("untrusted: %v errs=%v", names(got), errs)
	}
	got, errs = Discover(root, true)
	want := []string{"alpha=project alpha", "shared=project shared", "zeta=user zeta"}
	if !slices.Equal(names(got), want) || len(errs) != 1 {
		t.Fatalf("trusted: %v errs=%v", names(got), errs)
	}
	listing := Listing(got)
	if !strings.Contains(listing, "alpha (needs writable=true)") || strings.Index(listing, "alpha") > strings.Index(listing, "zeta") {
		t.Fatalf("listing = %s", listing)
	}
	if Listing(nil) != "" {
		t.Fatal("no definitions must add nothing to the prompt")
	}
}

func TestDiscoverRefusesLinksAndOversize(t *testing.T) {
	user := setHome(t)
	root := t.TempDir()
	outside := t.TempDir()
	write(t, outside, "evil.md", def("description: x"))
	write(t, user, "big.md", def("description: x")+strings.Repeat("a", maxFileBytes))
	if err := os.MkdirAll(filepath.Join(root, ".agents"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(root, ".agents", "agents")); err != nil {
		t.Skip("symlinks unavailable:", err)
	}
	if err := os.Symlink(filepath.Join(outside, "evil.md"), filepath.Join(user, "link.md")); err != nil {
		t.Fatal(err)
	}
	got, errs := Discover(root, true)
	if len(got) != 0 || len(errs) != 3 {
		t.Fatalf("defs=%+v errs=%v", got, errs)
	}
}
