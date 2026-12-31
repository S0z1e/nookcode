// Package agentdef discovers user-defined subagent types: markdown files with
// frontmatter whose body is the child's system prompt.
package agentdef

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
	"unicode/utf8"

	"nook/internal/textutil"
)

const (
	maxFileBytes        = 32 * 1024
	maxDescriptionBytes = 500
	// maxDefinitions bounds one directory, and so the system prompt listing.
	maxDefinitions = 32
)

// Definition is one subagent type.
type Definition struct {
	Name        string
	Description string
	Tools       []string // lower case; never empty
	Model       string   // "", "inherit" or a configured model ID
	MCPServers  []string
	Prompt      string
}

// reserved names belong to the built-in profiles.
var reserved = []string{"explore", "reviewer", "coder"}

var (
	readTools  = []string{"read", "grep", "glob", "lsp", "read_guidance", "git_status"}
	otherTools = []string{"memory"}
	writeTools = []string{"write", "edit", "apply_patch", "bash"}
	nameRE     = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`)
)

// Writable reports whether the type can change files, which requires an
// isolated worktree.
func (d Definition) Writable() bool {
	return slices.ContainsFunc(d.Tools, func(t string) bool { return slices.Contains(writeTools, t) })
}

// Discover loads ~/.nook/agents/*.md and, in a trusted workspace,
// root/.agents/agents/*.md. A project definition replaces a user definition of
// the same name. Definitions in an untrusted workspace are not read, so they
// cannot claim a name. The result is sorted by name.
func Discover(root string, trusted bool) ([]Definition, []error) {
	byName := map[string]Definition{}
	var errs []error
	load := func(base, rel string) {
		defs, loadErrs := loadDir(base, rel)
		errs = append(errs, loadErrs...)
		for _, d := range defs {
			byName[d.Name] = d
		}
	}
	if home, err := os.UserHomeDir(); err == nil {
		load(filepath.Join(home, ".nook", "agents"), ".")
	}
	if trusted && root != "" {
		load(root, ".agents/agents")
	}
	out := make([]Definition, 0, len(byName))
	for _, d := range byName {
		out = append(out, d)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out, errs
}

// loadDir reads the definitions in base/rel without following links out of base.
func loadDir(base, rel string) ([]Definition, []error) {
	root, err := os.OpenRoot(base)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, nil
		}
		return nil, []error{err}
	}
	defer root.Close()
	entries, err := fs.ReadDir(root.FS(), rel)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, nil
		}
		return nil, []error{fmt.Errorf("agent definitions in %s: %w", filepath.Join(base, rel), err)}
	}
	var out []Definition
	var errs []error
	seen := map[string]bool{}
	for _, e := range entries {
		if !strings.HasSuffix(e.Name(), ".md") {
			continue
		}
		path := filepath.Join(base, rel, e.Name())
		if len(out) >= maxDefinitions {
			errs = append(errs, fmt.Errorf("agent %s: more than %d definitions; skipped", path, maxDefinitions))
			break
		}
		d, err := loadFile(root, filepath.Join(rel, e.Name()))
		if err == nil && seen[d.Name] {
			err = fmt.Errorf("name %q is already defined in this directory", d.Name)
		}
		if err != nil {
			errs = append(errs, fmt.Errorf("agent %s: %w", path, err))
			continue
		}
		seen[d.Name] = true
		out = append(out, d)
	}
	return out, errs
}

func loadFile(root *os.Root, name string) (Definition, error) {
	info, err := root.Lstat(name)
	if err != nil {
		return Definition{}, err
	}
	if !info.Mode().IsRegular() {
		return Definition{}, errors.New("not a regular file")
	}
	f, err := root.Open(name)
	if err != nil {
		return Definition{}, err
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, maxFileBytes+1))
	if err != nil {
		return Definition{}, err
	}
	if len(data) > maxFileBytes {
		return Definition{}, fmt.Errorf("exceeds %d bytes", maxFileBytes)
	}
	if !utf8.Valid(data) {
		return Definition{}, errors.New("not valid UTF-8")
	}
	return parse(strings.TrimSuffix(filepath.Base(name), ".md"), string(data))
}

// parse reads single-line "key: value" frontmatter. Lists are comma separated.
func parse(fileName, text string) (Definition, error) {
	lines := strings.Split(strings.ReplaceAll(strings.TrimPrefix(text, "\uFEFF"), "\r\n", "\n"), "\n")
	if strings.TrimSpace(lines[0]) != "---" {
		return Definition{}, errors.New("missing frontmatter")
	}
	d := Definition{Name: fileName}
	end := -1
	var tools []string
	toolsSet := false
	for i := 1; i < len(lines); i++ {
		line := lines[i]
		if strings.TrimSpace(line) == "---" {
			end = i
			break
		}
		if trimmed := strings.TrimSpace(line); trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		key, value, ok := strings.Cut(line, ":")
		if !ok || key != strings.TrimSpace(key) {
			return Definition{}, fmt.Errorf("line %d: use single-line \"key: value\" entries", i+1)
		}
		value = strings.Trim(strings.TrimSpace(value), `"'`)
		switch key {
		case "name":
			d.Name = value
		case "description":
			d.Description = textutil.Prefix(value, maxDescriptionBytes)
		case "model":
			d.Model = value
		case "tools":
			tools, toolsSet = splitList(value), true
			if len(tools) == 0 {
				return Definition{}, errors.New("tools is empty; list them on one line, separated by commas")
			}
		case "mcpServers":
			d.MCPServers = splitList(value)
			if len(d.MCPServers) == 0 {
				return Definition{}, errors.New("mcpServers is empty; list them on one line, separated by commas")
			}
		case "disallowedTools", "permissionMode":
			// Ignoring a restriction would grant more than the author meant.
			return Definition{}, fmt.Errorf("%s is not supported; list the allowed tools in tools", key)
		}
	}
	if end < 0 {
		return Definition{}, errors.New("frontmatter is not closed")
	}
	d.Prompt = strings.TrimSpace(strings.Join(lines[end+1:], "\n"))
	switch {
	case !nameRE.MatchString(d.Name):
		return Definition{}, fmt.Errorf("invalid name %q", d.Name)
	case slices.Contains(reserved, strings.ToLower(d.Name)):
		return Definition{}, fmt.Errorf("name %q is reserved for a built-in profile", d.Name)
	case d.Description == "":
		return Definition{}, errors.New("description is required")
	case d.Prompt == "":
		return Definition{}, errors.New("the prompt after the frontmatter is empty")
	}
	if !toolsSet {
		d.Tools = slices.Clone(readTools)
		return d, nil
	}
	for _, t := range tools {
		t = strings.ToLower(t)
		if !slices.Contains(readTools, t) && !slices.Contains(writeTools, t) && !slices.Contains(otherTools, t) {
			return Definition{}, fmt.Errorf("tool %q is not available to subagents", t)
		}
		if !slices.Contains(d.Tools, t) {
			d.Tools = append(d.Tools, t)
		}
	}
	return d, nil
}

func splitList(value string) []string {
	var out []string
	for _, part := range strings.Split(strings.Trim(value, "[]"), ",") {
		if part = strings.Trim(strings.TrimSpace(part), `"'`); part != "" && !slices.Contains(out, part) {
			out = append(out, part)
		}
	}
	return out
}

// Listing renders the types for the system prompt.
func Listing(defs []Definition) string {
	if len(defs) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("\n\n## Subagent types\nPass one of these as delegate's `agent` argument instead of `profile` when its description fits.\n")
	for _, d := range defs {
		access := "read-only"
		if d.Writable() {
			access = "needs writable=true"
		}
		fmt.Fprintf(&b, "- %s (%s): %s\n", d.Name, access, d.Description)
	}
	return strings.TrimRight(b.String(), "\n")
}
