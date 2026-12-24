// Package skills discovers Agent Skills (SKILL.md) and loads only
// name + description at startup. The full file loads on demand.
package skills

import (
	"fmt"
	"io"
	"nook/internal/fileguard"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

const (
	maxSkillFrontmatterBytes = 64 * 1024
	maxSkillBodyBytes        = 2 << 20
)

type Skill struct {
	Name        string
	Description string
	Path        string
}

// parseFrontmatter extracts name/description from a YAML frontmatter block.
// Format: ---\nname: x\ndescription: y\n---\n<body>
func parseFrontmatter(path string) (Skill, error) {
	f, err := os.Open(path)
	if err != nil {
		return Skill{}, err
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, maxSkillFrontmatterBytes))
	if err != nil {
		return Skill{}, err
	}
	s := Skill{Path: path, Name: filepath.Base(filepath.Dir(path))}
	text := string(data)
	if !strings.HasPrefix(text, "---") {
		return s, nil
	}
	end := strings.Index(text[3:], "---")
	if end < 0 {
		return s, nil
	}
	front := text[3 : 3+end]
	for _, line := range strings.Split(front, "\n") {
		kv := strings.SplitN(line, ":", 2)
		if len(kv) != 2 {
			continue
		}
		k := strings.TrimSpace(kv[0])
		v := strings.TrimSpace(kv[1])
		v = strings.Trim(v, `"'`)
		if k == "name" {
			s.Name = v
		}
		if k == "description" {
			s.Description = v
		}
	}
	return s, nil
}

// Discover scans root/.agents/skills/*/SKILL.md and, if present,
// ~/.config/nook/skills/*/SKILL.md. Project skills win on name clash.
func Discover(root string) []Skill {
	return DiscoverForTrust(root, true)
}

func DiscoverForTrust(root string, trusted bool) []Skill {
	var out []Skill
	seen := map[string]bool{}
	add := func(dir string) {
		entries, err := os.ReadDir(dir)
		if err != nil {
			return
		}
		for _, en := range entries {
			if !en.IsDir() {
				continue
			}
			p := filepath.Join(dir, en.Name(), "SKILL.md")
			sk, err := parseFrontmatter(p)
			if err != nil {
				continue
			}
			if seen[sk.Name] {
				continue
			}
			seen[sk.Name] = true
			out = append(out, sk)
		}
	}
	if trusted {
		add(filepath.Join(root, ".agents", "skills"))
	}
	if home, err := os.UserHomeDir(); err == nil {
		add(filepath.Join(home, ".config", "nook", "skills"))
	}
	return out
}

func (s Skill) Body() (string, error) {
	f, err := os.Open(s.Path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, maxSkillBodyBytes+1))
	if err != nil {
		return "", err
	}
	if len(data) > maxSkillBodyBytes {
		return "", fmt.Errorf("skill %q exceeds %d-byte limit", s.Name, maxSkillBodyBytes)
	}
	return string(data), nil
}

// Load returns the SKILL.md body plus, when the skill has a references/
// directory, a footer listing its files. Reference files themselves are
// NOT loaded here — they load on demand via LoadReference, so a big
// skill stays cheap until its details are actually needed.
func (s Skill) Load() (string, error) {
	body, err := s.Body()
	if err != nil {
		return "", err
	}
	refs, err := s.References()
	if err != nil || len(refs) == 0 {
		return body, nil
	}
	var b strings.Builder
	b.WriteString(body)
	if !strings.HasSuffix(body, "\n") {
		b.WriteString("\n")
	}
	b.WriteString("\nReferences (load one with load_skill {name, reference}):\n")
	for _, r := range refs {
		fmt.Fprintf(&b, "- %s (%d bytes)\n", r.Name, r.Size)
	}
	return b.String(), nil
}

// Reference is one file under a skill's references/ directory.
type Reference struct {
	Name string
	Size int64
}

// References lists the files in <skill dir>/references/, sorted by name.
// An absent directory is not an error: it just means no references.
func (s Skill) References() ([]Reference, error) {
	dir := filepath.Join(filepath.Dir(s.Path), "references")
	f, err := fileguard.Open(filepath.Dir(s.Path), dir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	defer f.Close()
	entries, err := f.ReadDir(-1)
	if err != nil {
		return nil, err
	}
	sort.Slice(entries, func(i, j int) bool { return entries[i].Name() < entries[j].Name() })
	var out []Reference
	for _, en := range entries {
		if en.IsDir() {
			continue
		}
		info, err := en.Info()
		if err != nil {
			continue
		}
		out = append(out, Reference{Name: en.Name(), Size: info.Size()})
	}
	return out, nil
}

// LoadReference reads one file from the skill's references/ directory.
// The path is jailed to that directory: absolute paths and ".." escapes
// are refused.
func (s Skill) LoadReference(rel string) (string, error) {
	if rel == "" {
		return "", fmt.Errorf("load_skill needs a reference file name")
	}
	if filepath.IsAbs(rel) {
		return "", fmt.Errorf("reference must be a relative path: %s", rel)
	}
	base := filepath.Join(filepath.Dir(s.Path), "references")
	clean := filepath.Join(base, filepath.Clean(rel))
	if rel2, err := filepath.Rel(base, clean); err != nil || rel2 == ".." || strings.HasPrefix(rel2, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("reference outside references/: %s", rel)
	}
	data, err := fileguard.ReadFile(filepath.Dir(s.Path), clean)
	if err != nil {
		return "", fmt.Errorf("cannot read reference %q: %w", rel, err)
	}
	return string(data), nil
}

const (
	maxSkillDescRunes    = 120
	maxSkillListingBytes = 6 * 1024
)

func compactSkillDesc(s string) string {
	s = strings.TrimSpace(strings.Join(strings.Fields(s), " "))
	if s == "" {
		return ""
	}
	runes := []rune(s)
	if len(runes) > maxSkillDescRunes {
		return strings.TrimSpace(string(runes[:maxSkillDescRunes-1])) + "…"
	}
	return s
}

// Listing renders the compact listing injected into the system prompt,
// bounded so large skill collections cannot bloat every turn's prompt.
func Listing(skills []Skill) string {
	if len(skills) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("\n\nAvailable skills (call load_skill with the name to read the full instructions, or the user can /skill:<name>):\n")
	for i, sk := range skills {
		desc := compactSkillDesc(sk.Description)
		var line string
		if desc == "" {
			line = fmt.Sprintf("- %s\n", sk.Name)
		} else {
			line = fmt.Sprintf("- %s: %s\n", sk.Name, desc)
		}
		if b.Len()+len(line) > maxSkillListingBytes && i > 0 {
			fmt.Fprintf(&b, "... and %d more skills (call load_skill with the skill name)\n", len(skills)-i)
			break
		}
		b.WriteString(line)
	}
	return b.String()
}
