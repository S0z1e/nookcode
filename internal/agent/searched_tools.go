package agent

import (
	"encoding/json"
	"fmt"
	"slices"

	"nook/internal/llm"
	"nook/internal/tools"
)

// searchedToolsKind marks the compact code-generated metadata message that
// records which deferred tools were loaded via tool_search, so -resume after
// compaction can re-mount them without a fresh tool_search round.
const searchedToolsKind = "searched_tools"

// Deferred tool loading contract: a deferred tool becomes callable only after
// tool_search returns its schema. Searched tools are merged append-only into
// wire c.Tools so subsequent steps can call them directly. c.Tools order is
// always baseTools order followed by newly loaded tools in DeferredTools order,
// which keeps repeated renders byte-identical once no new tool was found.

func (c *Config) ensureBaseToolsLocked() {
	if !c.baseToolsSet {
		c.baseTools = slices.Clone(c.Tools)
		c.baseToolsSet = true
	}
}

func (c *Config) rebuildToolsLocked() {
	c.ensureBaseToolsLocked()
	seen := make(map[string]bool, len(c.baseTools))
	out := make([]llm.ToolDef, 0, len(c.baseTools)+len(c.searchedDeferred))
	for _, d := range c.baseTools {
		if d.Function.Name != "" && !seen[d.Function.Name] {
			seen[d.Function.Name] = true
			out = append(out, d)
		}
	}
	// Only currently offered DeferredTools entries are mounted.
	for _, d := range c.DeferredTools {
		name := d.Function.Name
		if name == "" || !c.searchedDeferred[name] || seen[name] {
			continue
		}
		seen[name] = true
		out = append(out, d)
	}
	c.Tools = out
}

// ensureSearchedToolsMounted guarantees c.Tools reflects every searched tool
// before a request is built. Normally recordSearchedDeferred already mounted
// them synchronously during tool execution, so this is a cheap check.
func (c *Config) ensureSearchedToolsMounted() {
	if c == nil {
		return
	}
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	c.ensureBaseToolsLocked()
	mounted := 0
	for _, d := range c.Tools {
		if c.searchedDeferred[d.Function.Name] {
			mounted++
		}
	}
	if mounted < len(c.searchedDeferred) {
		c.rebuildToolsLocked()
	}
}

// SetBaseTools replaces the immutable starting tool list (e.g. when team tools
// are attached/detached) while keeping already searched deferred tools mounted.
func (c *Config) SetBaseTools(defs []llm.ToolDef) {
	if c == nil {
		return
	}
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	c.baseTools = slices.Clone(defs)
	c.baseToolsSet = true
	c.rebuildToolsLocked()
}

func (c *Config) recordSearchedDeferred(names []string) {
	if c == nil || len(names) == 0 {
		return
	}
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	c.ensureBaseToolsLocked()
	available := make(map[string]bool, len(c.DeferredTools))
	for _, d := range c.DeferredTools {
		available[d.Function.Name] = true
	}
	if c.searchedDeferred == nil {
		c.searchedDeferred = make(map[string]bool)
	}
	for _, name := range names {
		if available[name] {
			c.searchedDeferred[name] = true
		}
	}
	c.rebuildToolsLocked()
}

func (c *Config) isSearchedDeferred(name string) bool {
	if c == nil {
		return false
	}
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	return c.searchedDeferred[name]
}

// ResetSearchedTools forgets loaded deferred tools and restores the base wire
// tool list (used by /clear and session switches).
func (c *Config) ResetSearchedTools() {
	if c == nil {
		return
	}
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	c.ensureBaseToolsLocked()
	c.searchedDeferred = make(map[string]bool)
	c.rebuildToolsLocked()
}

// RestoreSearchedTools rebuilds searchedDeferred from historical tool_search
// results (e.g. after -resume) and mounts their current schemas from
// DeferredTools. Tools no longer offered or returning zero matches are ignored.
func (c *Config) RestoreSearchedTools(history []llm.Message) {
	if c == nil {
		return
	}
	c.toolsMu.Lock()
	c.ensureBaseToolsLocked()
	c.searchedDeferred = make(map[string]bool)
	available := make(map[string]bool, len(c.DeferredTools))
	for _, d := range c.DeferredTools {
		available[d.Function.Name] = true
	}
	c.toolsMu.Unlock()

	callNames := make(map[string]string)
	var found []string
	seen := make(map[string]bool)
	for i := range history {
		m := &history[i]
		for _, tc := range m.ToolCalls {
			callNames[tc.ID] = tc.Function.Name
		}
	}
	for i := range history {
		m := &history[i]
		if m.Role == "__clear__" {
			// Raw history slices that still include the clear marker must never
			// resurrect pre-clear tool_search results or persisted lists.
			clear(found)
			found = nil
			clear(seen)
			continue
		}
		if m.Kind == searchedToolsKind && m.Role == "user" && !m.ToolError {
			var names []string
			if err := json.Unmarshal([]byte(m.Content), &names); err == nil {
				for _, name := range names {
					if available[name] && !seen[name] {
						seen[name] = true
						found = append(found, name)
					}
				}
			}
			continue
		}
		if m.Role != "tool" || m.ToolError {
			continue
		}
		toolName := callNames[m.ToolCallID]
		if toolName == "" && m.Observation != nil {
			toolName = m.Observation.Tool
		}
		if toolName != tools.ToolSearchTool {
			continue
		}
		var entries []struct {
			Name string `json:"name"`
		}
		if err := json.Unmarshal([]byte(m.Content), &entries); err != nil {
			continue
		}
		for _, e := range entries {
			if available[e.Name] && !seen[e.Name] {
				seen[e.Name] = true
				found = append(found, e.Name)
			}
		}
	}
	if len(found) > 0 {
		c.recordSearchedDeferred(found)
	}
}

// compactSearchedToolsMessage builds the mechanical metadata message carrying
// the union of live searched deferred tools and previously recorded/searched
// tool names in history. Returns false when nothing was searched.
func (c *Config) compactSearchedToolsMessage(history []llm.Message) (llm.Message, bool) {
	set := make(map[string]bool)
	c.toolsMu.Lock()
	for name := range c.searchedDeferred {
		if name != "" {
			set[name] = true
		}
	}
	c.toolsMu.Unlock()

	callNames := make(map[string]string)
	for i := range history {
		for _, tc := range history[i].ToolCalls {
			callNames[tc.ID] = tc.Function.Name
		}
	}
	for i := range history {
		m := &history[i]
		if m.Role == "__clear__" {
			// Pre-clear history does not belong to the active session context.
			clear(set)
			continue
		}
		if m.Kind == searchedToolsKind && m.Role == "user" {
			var names []string
			if err := json.Unmarshal([]byte(m.Content), &names); err == nil {
				for _, n := range names {
					if n != "" {
						set[n] = true
					}
				}
			}
			continue
		}
		if m.Role != "tool" || m.ToolError {
			continue
		}
		toolName := callNames[m.ToolCallID]
		if toolName == "" && m.Observation != nil {
			toolName = m.Observation.Tool
		}
		if toolName != tools.ToolSearchTool {
			continue
		}
		var entries []struct {
			Name string `json:"name"`
		}
		if err := json.Unmarshal([]byte(m.Content), &entries); err != nil {
			continue
		}
		for _, e := range entries {
			if e.Name != "" {
				set[e.Name] = true
			}
		}
	}
	if len(set) == 0 {
		return llm.Message{}, false
	}
	names := make([]string, 0, len(set))
	for name := range set {
		names = append(names, name)
	}
	slices.Sort(names)
	raw, err := json.Marshal(names)
	if err != nil {
		return llm.Message{}, false
	}
	return llm.Message{Role: "user", Kind: searchedToolsKind, Content: string(raw)}, true
}

func (t *taskRun) denyUnloadedTool(tc llm.ToolCall, wireArgs string) {
	name := tc.Function.Name
	label := name
	if name == tools.ToolCallTool {
		if target, _, err := unwrapToolCallProxy(wireArgs); err == nil {
			label = target
		}
	}
	t.ensureToolIndex()
	_, isDeferred := t.deferredSchemas[label]
	if !isDeferred {
		obs := fmt.Sprintf("Tool %s is not available in this turn. Do not retry this tool call; explain and propose an alternative.", label)
		t.denyPolicyTool(tc, name, wireArgs, tools.AuditSourcePolicy,
			"tool not offered in this turn", "tool not offered: "+label, obs,
			fmt.Errorf("tool %s not offered in this turn", label))
		return
	}
	obs := fmt.Sprintf("Tool %q has not been loaded via tool_search. Call tool_search first to load its schema.", label)
	t.denyPolicyTool(tc, name, wireArgs, tools.AuditSourcePolicy,
		"tool not loaded via tool_search: "+label,
		"tool not loaded via tool_search: "+label, obs,
		fmt.Errorf("tool %s has not been loaded via tool_search; call tool_search first", label))
}
