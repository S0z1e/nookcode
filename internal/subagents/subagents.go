// Package subagents discovers named delegate agent types: markdown files
// whose frontmatter picks a built-in profile (and optionally a tool subset,
// step cap and model) and whose body adds standing instructions for the child.
package subagents

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"nook/internal/fileguard"
)

const (
	// MaxPromptBytes caps an agent type's instructions.
	MaxPromptBytes = 16 * 1024
	// MaxSteps is the largest step cap an agent type may set.
	MaxSteps          = 500
	maxFileBytes      = MaxPromptBytes + 8*1024
	maxDescRunes      = 120
	maxListingBytes   = 4 * 1024
	maxModelIDBytes   = 128
	maxToolsPerType   = 32
	ProfileExplore    = "explore"
	ProfileReviewer   = "reviewer"
	ProfileCoder      = "coder"
	defaultProfile    = ProfileExplore
	agentsDirName     = "agents"
	projectAgentsRoot = ".agents"
)

var nameRE = regexp.MustCompile(`^[a-z0-9][a-z0-9_-]{0,63}$`)

// Type is one named delegate agent type.
type Type struct {
	Name        string
	Description string
	Profile     string   // explore, reviewer or coder
	Tools       []string // nil keeps the profile's full tool set
	MaxSteps    int      // 0 keeps the configured profile cap
	Model       string   // "" keeps the default child model
	MCPServers  []string // configured MCP servers whose tools the child may call
	Prompt      string   // body after the frontmatter
	Path        string
}

// DiscoverForTrust reads <root>/.agents/agents/*.md when the workspace is
// trusted, then ~/.config/nook/agents/*.md. A project type wins over a
// global one with the same name. Invalid files are skipped and reported.
// The result is sorted by name so the prompt listing stays stable.
func DiscoverForTrust(root string, trusted bool) ([]Type, []error) {
	var out []Type
	var errs []error
	seen := map[string]bool{}
	add := func(dir string) {
		entries, err := os.ReadDir(dir)
		if err != nil {
			return
		}
		for _, en := range entries {
			if en.IsDir() || filepath.Ext(en.Name()) != ".md" {
				continue
			}
			t, err := load(dir, en.Name())
			if err != nil {
				errs = append(errs, fmt.Errorf("agent type %s: %w", filepath.Join(dir, en.Name()), err))
				continue
			}
			if seen[t.Name] {
				continue
			}
			seen[t.Name] = true
			out = append(out, t)
		}
	}
	if trusted {
		add(filepath.Join(root, projectAgentsRoot, agentsDirName))
	}
	if home, err := os.UserHomeDir(); err == nil {
		add(filepath.Join(home, ".config", "nook", agentsDirName))
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out, errs
}

// load reads one agent file without following symlinks out of dir.
func load(dir, name string) (Type, error) {
	f, err := fileguard.Open(dir, filepath.Join(dir, name))
	if err != nil {
		return Type{}, err
	}
	defer f.Close()
	if info, err := f.Stat(); err != nil {
		return Type{}, err
	} else if !info.Mode().IsRegular() {
		return Type{}, errors.New("not a regular file")
	}
	data, err := io.ReadAll(io.LimitReader(f, maxFileBytes+1))
	if err != nil {
		return Type{}, err
	}
	if len(data) > maxFileBytes {
		return Type{}, fmt.Errorf("file exceeds %d bytes", maxFileBytes)
	}
	return Parse(strings.TrimSuffix(name, ".md"), string(data), filepath.Join(dir, name))
}

// Parse builds a Type from file text. fallbackName is used when the
// frontmatter has no name.
func Parse(fallbackName, text, path string) (Type, error) {
	t := Type{Name: fallbackName, Profile: defaultProfile, Path: path}
	body := text
	if front, rest, ok := splitFrontmatter(text); ok {
		body = rest
		for _, line := range strings.Split(front, "\n") {
			k, v, ok := strings.Cut(line, ":")
			if !ok {
				continue
			}
			k = strings.TrimSpace(k)
			v = strings.Trim(strings.TrimSpace(v), `"'`)
			switch k {
			case "name":
				t.Name = v
			case "description":
				t.Description = v
			case "profile":
				t.Profile = v
			case "model":
				t.Model = v
			case "tools":
				t.Tools = parseList(v)
			case "mcpServers":
				t.MCPServers = parseList(v)
				if len(t.MCPServers) == 0 {
					return Type{}, errors.New("mcpServers is empty; list them on one line, separated by commas")
				}
			case "disallowedTools", "permissionMode":
				// Ignoring a restriction would grant more than the author meant.
				return Type{}, fmt.Errorf("%s is not supported; list the allowed tools in tools", k)
			case "maxSteps":
				n, err := strconv.Atoi(v)
				if err != nil || n < 1 || n > MaxSteps {
					return Type{}, fmt.Errorf("maxSteps must be between 1 and %d", MaxSteps)
				}
				t.MaxSteps = n
			}
		}
	}
	if !nameRE.MatchString(t.Name) {
		return Type{}, fmt.Errorf("name %q must be lowercase letters, digits, '-' or '_' (at most 64)", t.Name)
	}
	switch t.Profile {
	case ProfileExplore, ProfileReviewer, ProfileCoder:
	default:
		return Type{}, fmt.Errorf("profile must be explore, reviewer or coder, not %q", t.Profile)
	}
	if len(t.Model) > maxModelIDBytes {
		return Type{}, fmt.Errorf("model exceeds %d bytes", maxModelIDBytes)
	}
	if len(t.Tools) > maxToolsPerType {
		return Type{}, fmt.Errorf("tools lists more than %d names", maxToolsPerType)
	}
	t.Prompt = strings.TrimSpace(body)
	if len(t.Prompt) > MaxPromptBytes {
		return Type{}, fmt.Errorf("instructions exceed %d bytes", MaxPromptBytes)
	}
	return t, nil
}

func splitFrontmatter(text string) (front, body string, ok bool) {
	text = strings.TrimPrefix(text, "\uFEFF")
	if !strings.HasPrefix(text, "---") {
		return "", text, false
	}
	rest := strings.TrimLeft(text[3:], " \t")
	if !strings.HasPrefix(rest, "\n") && !strings.HasPrefix(rest, "\r\n") {
		return "", text, false
	}
	end := strings.Index(rest, "\n---")
	if end < 0 {
		return "", text, false
	}
	front = rest[:end]
	body = rest[end+len("\n---"):]
	if i := strings.IndexByte(body, '\n'); i >= 0 {
		body = body[i+1:]
	} else {
		body = ""
	}
	return strings.ReplaceAll(front, "\r", ""), body, true
}

// parseList accepts "a, b" or "[a, b]".
func parseList(v string) []string {
	v = strings.TrimSpace(v)
	v = strings.TrimSuffix(strings.TrimPrefix(v, "["), "]")
	var out []string
	for _, part := range strings.Split(v, ",") {
		if p := strings.Trim(strings.TrimSpace(part), `"'`); p != "" {
			out = append(out, p)
		}
	}
	if out == nil {
		return []string{}
	}
	return out
}

// Find returns the type named name.
func Find(types []Type, name string) (Type, bool) {
	for _, t := range types {
		if t.Name == name {
			return t, true
		}
	}
	return Type{}, false
}

// Names lists type names in order.
func Names(types []Type) []string {
	names := make([]string, len(types))
	for i, t := range types {
		names[i] = t.Name
	}
	return names
}

// Listing renders the system prompt section naming available types.
func Listing(types []Type) string {
	if len(types) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("\n\nDelegate agent types (pass agent=<name> to delegate; a coder type also needs writable=true):\n")
	for i, t := range types {
		line := fmt.Sprintf("- %s (%s)", t.Name, t.Profile)
		if desc := compactDesc(t.Description); desc != "" {
			line += ": " + desc
		}
		line += "\n"
		if b.Len()+len(line) > maxListingBytes && i > 0 {
			fmt.Fprintf(&b, "... and %d more agent types\n", len(types)-i)
			break
		}
		b.WriteString(line)
	}
	return b.String()
}

func compactDesc(s string) string {
	s = strings.Join(strings.Fields(s), " ")
	runes := []rune(s)
	if len(runes) > maxDescRunes {
		return strings.TrimSpace(string(runes[:maxDescRunes-1])) + "…"
	}
	return s
}
