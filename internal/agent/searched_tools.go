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

// rebuildToolsLocked is the single runtime writer of c.Tools. Callers must hold
// toolsMu (write lock).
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

// toolsSnapshot returns a consistent copy of the current wire tool slice under
// the toolsMu read lock so concurrent mounts/reloads never race with readers.
func (c *Config) toolsSnapshot() []llm.ToolDef {
	if c == nil {
		return nil
	}
	c.toolsMu.RLock()
	defer c.toolsMu.RUnlock()
	return slices.Clone(c.Tools)
}

func (c *Config) toolsIndexSnapshot() (toolsDefs, deferred []llm.ToolDef) {
	c.toolsMu.RLock()
	defer c.toolsMu.RUnlock()
	return slices.Clone(c.Tools), slices.Clone(c.DeferredTools)
}

// mountedToolsSnapshot ensures every searched tool is mounted and returns a
// locked snapshot of c.Tools in one critical section. Callers building request
// defs (before streamVisibleStep) use this so newly mounted tools reach the very
// next request's wire tools list.
func (c *Config) mountedToolsSnapshot() []llm.ToolDef {
	if c == nil {
		return nil
	}
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	c.ensureSearchedToolsMountedLocked()
	return slices.Clone(c.Tools)
}

func (c *Config) ensureSearchedToolsMountedLocked() {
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

// ensureSearchedToolsMounted guarantees c.Tools reflects every searched tool.
// Normally recordSearchedDeferred mounts them synchronously during tool
// execution, so this is a cheap check.
func (c *Config) ensureSearchedToolsMounted() {
	if c == nil {
		return
	}
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	c.ensureSearchedToolsMountedLocked()
}

// SetBaseTools replaces the starting base tool list (e.g. after plugin reload or
// team-mode toggle) and rebuilds c.Tools via rebuildToolsLocked, preserving
// already searched deferred tools that are still in DeferredTools.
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

// SetDeferredTools replaces the deferred registry and drops searched entries
// that are no longer offered, rebuilding c.Tools under the same lock.
func (c *Config) SetDeferredTools(defs []llm.ToolDef) {
	if c == nil {
		return
	}
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	c.DeferredTools = slices.Clone(defs)
	available := make(map[string]bool, len(defs))
	for _, d := range defs {
		available[d.Function.Name] = true
	}
	for name := range c.searchedDeferred {
		if !available[name] {
			delete(c.searchedDeferred, name)
		}
	}
	c.ensureBaseToolsLocked()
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
	c.toolsMu.RLock()
	defer c.toolsMu.RUnlock()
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

// collectSearchedToolNames scans history once for tool names loaded via
// tool_search results and recorded searched_tools metadata blocks. It returns a
// sorted, deduplicated name list and forgets pre-clear entries at any __clear__
// marker. Shared by RestoreSearchedTools and compactSearchedToolsMessage so
// restore and compaction persistence never drift apart.
func collectSearchedToolNames(history []llm.Message) []string {
	callNames := make(map[string]string)
	set := make(map[string]bool)
	for i := range history {
		m := &history[i]
		if m.Role == "__clear__" {
			clear(callNames)
			clear(set)
			continue
		}
		for _, tc := range m.ToolCalls {
			callNames[tc.ID] = tc.Function.Name
		}
		if m.Kind == searchedToolsKind && m.Role == "user" && !m.ToolError {
			var names []string
			if err := json.Unmarshal([]byte(m.Content), &names); err == nil {
				for _, name := range names {
					if name != "" {
						set[name] = true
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
	names := make([]string, 0, len(set))
	for name := range set {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}

// RestoreSearchedTools rebuilds searchedDeferred from historical tool_search
// results and recorded searched_tools blocks (e.g. after -resume) and mounts
// their current schemas from DeferredTools. Tools no longer offered or
// returning zero matches are ignored.
func (c *Config) RestoreSearchedTools(history []llm.Message) {
	if c == nil {
		return
	}
	names := collectSearchedToolNames(history)
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	c.ensureBaseToolsLocked()
	c.searchedDeferred = make(map[string]bool, len(names))
	available := make(map[string]bool, len(c.DeferredTools))
	for _, d := range c.DeferredTools {
		available[d.Function.Name] = true
	}
	for _, name := range names {
		if available[name] {
			c.searchedDeferred[name] = true
		}
	}
	c.rebuildToolsLocked()
}

// compactSearchedToolsMessage builds the mechanical metadata message carrying
// the union of live searched deferred tools and recorded/searched tool names in
// history. Returns false when nothing was searched.
func (c *Config) compactSearchedToolsMessage(history []llm.Message) (llm.Message, bool) {
	names := collectSearchedToolNames(history)
	set := make(map[string]bool, len(names))
	for _, n := range names {
		set[n] = true
	}
	if c != nil {
		c.toolsMu.RLock()
		for name := range c.searchedDeferred {
			if name != "" {
				set[name] = true
			}
		}
		c.toolsMu.RUnlock()
	}
	if len(set) == 0 {
		return llm.Message{}, false
	}
	names = names[:0]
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

func withoutSearchedToolsMessages(history []llm.Message) []llm.Message {
	if !slices.ContainsFunc(history, func(m llm.Message) bool { return m.Kind == searchedToolsKind }) {
		return history
	}
	out := make([]llm.Message, 0, len(history))
	for _, m := range history {
		if m.Kind != searchedToolsKind {
			out = append(out, m)
		}
	}
	return out
}

// withCompactSearchedTools refreshes the single searched_tools metadata message
// in a checkpoint commit candidate, replacing any stale copy and placing it
// after system/checkpoint blocks and before trailing turn_context/steering.
func withCompactSearchedTools(c *Config, msgs []llm.Message) []llm.Message {
	stMeta, ok := c.compactSearchedToolsMessage(msgs)
	if !ok {
		return withoutSearchedToolsMessages(msgs)
	}
	out := withoutSearchedToolsMessages(msgs)
	if len(out) == len(msgs) {
		out = slices.Clone(msgs)
	}
	idx := 0
	for i, m := range out {
		if m.Role == "system" || m.Kind == "checkpoint" {
			idx = i + 1
		}
	}
	return slices.Insert(out, idx, stMeta)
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
