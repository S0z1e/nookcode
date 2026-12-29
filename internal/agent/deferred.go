package agent

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"nook/internal/llm"
	"nook/internal/tools"
)

// defaultCoreTools are the high-frequency built-in tools kept directly on the
// wire when deferred tool loading is enabled.
var defaultCoreTools = map[string]bool{
	"read":       true,
	"write":      true,
	"edit":       true,
	"bash":       true,
	"grep":       true,
	"glob":       true,
	"load_skill": true,
}

// MatchToolPattern reports whether tool name matches pattern (exact match, or
// prefix match when pattern ends with "*").
func MatchToolPattern(name, pattern string) bool {
	pattern = strings.TrimSpace(pattern)
	if pattern == "" {
		return false
	}
	if prefix, ok := strings.CutSuffix(pattern, "*"); ok {
		return strings.HasPrefix(name, prefix)
	}
	return name == pattern
}

// IsToolDisabled reports whether name matches any pattern in disabled.
func IsToolDisabled(name string, disabled []string) bool {
	for _, pat := range disabled {
		if MatchToolPattern(name, pat) {
			return true
		}
	}
	return false
}

// FilterDisabledTools returns a new slice with any tool matching disabled
// patterns removed.
func FilterDisabledTools(all []llm.ToolDef, disabled []string) []llm.ToolDef {
	if len(disabled) == 0 {
		return all
	}
	out := make([]llm.ToolDef, 0, len(all))
	for _, d := range all {
		if !IsToolDisabled(d.Function.Name, disabled) {
			out = append(out, d)
		}
	}
	return out
}

// PartitionDeferredTools splits all into eager (direct wire schema) and
// deferred (accessed via tool_search + tool_call) using the default core tool set.
func PartitionDeferredTools(all []llm.ToolDef, eagerPatterns []string) (eager, deferred []llm.ToolDef) {
	return PartitionDeferredToolsWithCore(all, nil, eagerPatterns)
}

// PartitionDeferredToolsWithCore splits all into eager and deferred sets.
// When coreTools is non-nil, it overrides defaultCoreTools (passing an empty
// non-nil slice keeps zero built-in core tools eager).
func PartitionDeferredToolsWithCore(all []llm.ToolDef, coreTools, eagerPatterns []string) (eager, deferred []llm.ToolDef) {
	for _, d := range all {
		name := d.Function.Name
		if name == tools.ToolSearchTool || name == tools.ToolCallTool {
			continue
		}
		isEager := false
		if coreTools != nil {
			for _, pat := range coreTools {
				if MatchToolPattern(name, pat) {
					isEager = true
					break
				}
			}
		} else {
			isEager = defaultCoreTools[name]
		}
		if !isEager {
			for _, pat := range eagerPatterns {
				if MatchToolPattern(name, pat) {
					isEager = true
					break
				}
			}
		}
		if isEager {
			eager = append(eager, d)
		} else {
			deferred = append(deferred, d)
		}
	}
	if len(deferred) > 0 {
		eager = append(eager, tools.ProxyDefs()...)
	}
	return eager, deferred
}

const maxDeferredDirectoryBytes = 8 * 1024

// BuildDeferredDirectory renders a compact one-line-per-tool index for the
// system prompt so the model knows which deferred tools exist without paying
// their full JSON schema cost on every turn.
func BuildDeferredDirectory(deferred []llm.ToolDef) string {
	if len(deferred) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("\n\nDeferred tools (call tool_search first to load full JSON schemas onto the tool list, then call the loaded tools directly or via tool_call):\n")
	for i, d := range deferred {
		summary := firstSentence(d.Function.Description, 100)
		var line string
		if summary == "" {
			line = fmt.Sprintf("- %s\n", d.Function.Name)
		} else {
			line = fmt.Sprintf("- %s: %s\n", d.Function.Name, summary)
		}
		if b.Len()+len(line) > maxDeferredDirectoryBytes && i > 0 {
			fmt.Fprintf(&b, "... and %d more deferred tools (use tool_search to discover them)\n", len(deferred)-i)
			break
		}
		b.WriteString(line)
	}
	return b.String()
}

func firstSentence(s string, maxChars int) string {
	s = strings.TrimSpace(strings.ReplaceAll(s, "\n", " "))
	if s == "" {
		return ""
	}
	if idx := strings.Index(s, ". "); idx > 0 && idx < maxChars {
		return s[:idx+1]
	}
	runes := []rune(s)
	if len(runes) > maxChars {
		return strings.TrimSpace(string(runes[:maxChars-1])) + "…"
	}
	return s
}

type toolSearchArgs struct {
	Query string `json:"query"`
	Limit int    `json:"limit"`
}

func (c *Config) searchDeferredTools(argsJSON string) (tools.ToolResult, error) {
	var args toolSearchArgs
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
		return tools.ToolResult{}, fmt.Errorf("invalid tool_search arguments: %w", err)
	}
	query := strings.ToLower(strings.TrimSpace(args.Query))
	if query == "" {
		return tools.ToolResult{}, fmt.Errorf("query is required")
	}
	limit := args.Limit
	if limit <= 0 {
		limit = 5
	}
	if limit > 20 {
		limit = 20
	}

	tokens := strings.Fields(query)
	type scored struct {
		def   llm.ToolDef
		score int
	}
	var matches []scored
	deferred := c.deferredToolsSnapshot()
	for _, d := range deferred {
		nameLower := strings.ToLower(d.Function.Name)
		descLower := strings.ToLower(d.Function.Description)
		score := 0
		if nameLower == query {
			score += 100
		} else if strings.Contains(nameLower, query) {
			score += 50
		}
		if strings.Contains(descLower, query) {
			score += 20
		}
		for _, tok := range tokens {
			if strings.Contains(nameLower, tok) {
				score += 10
			}
			if strings.Contains(descLower, tok) {
				score += 3
			}
		}
		if score > 0 {
			matches = append(matches, scored{def: d, score: score})
		}
	}
	slices.SortStableFunc(matches, func(a, b scored) int {
		if a.score != b.score {
			return b.score - a.score
		}
		return strings.Compare(a.def.Function.Name, b.def.Function.Name)
	})
	if len(matches) == 0 {
		return tools.ToolResult{Text: fmt.Sprintf("No deferred tools matched %q.", args.Query)}, nil
	}
	if len(matches) > limit {
		matches = matches[:limit]
	}

	type schemaEntry struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters,omitempty"`
		Note        string          `json:"note,omitempty"`
	}
	mounting := c.mountSearchedToolsEnabled()
	out := make([]schemaEntry, 0, len(matches))
	for _, m := range matches {
		entry := schemaEntry{
			Name:        m.def.Function.Name,
			Description: m.def.Function.Description,
		}
		if mounting {
			entry.Note = "Schema is mounted in the tools list for the next request; call it directly on the next turn."
		} else {
			entry.Parameters = m.def.Function.Parameters
			entry.Note = "Tool mounting is disabled; call this tool through tool_call with its name and arguments."
		}
		out = append(out, entry)
	}
	raw, err := json.MarshalIndent(out, "", "  ")
	if err != nil {
		return tools.ToolResult{}, err
	}
	names := make([]string, len(out))
	for i, entry := range out {
		names[i] = entry.Name
	}
	c.recordSearchedDeferred(names)
	return tools.ToolResult{Text: string(raw)}, nil
}

type toolCallProxyArgs struct {
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
}

func unwrapToolCallProxy(argsJSON string) (string, string, error) {
	var args toolCallProxyArgs
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
		return "", "", fmt.Errorf("invalid tool_call arguments: %w", err)
	}
	name := strings.TrimSpace(args.Name)
	if name == "" {
		return "", "", fmt.Errorf("tool_call requires non-empty name")
	}
	if name == tools.ToolCallTool {
		return "", "", fmt.Errorf("tool_call cannot invoke itself")
	}
	inner := strings.TrimSpace(string(args.Arguments))
	if inner == "" || inner == "null" {
		inner = "{}"
	}
	return name, inner, nil
}

func wrapToolCallProxy(name, argsJSON string) (string, error) {
	raw := json.RawMessage(strings.TrimSpace(argsJSON))
	if len(raw) == 0 || !json.Valid(raw) {
		return "", fmt.Errorf("invalid rewritten arguments for %s", name)
	}
	data, err := json.Marshal(toolCallProxyArgs{Name: name, Arguments: raw})
	if err != nil {
		return "", err
	}
	return string(data), nil
}
