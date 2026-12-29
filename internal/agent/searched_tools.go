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
// tool_search returns its schema. By default (MountSearchedTools omitted or
// false), c.Tools stays identical to baseTools across searches, which keeps the
// prompt-cache prefix stable; tool_search returns full schemas and searched
// deferred tools remain callable through the tool_call proxy only. With
// MountSearchedTools explicitly true (opt-in), searched tools are merged
// append-only into wire c.Tools so subsequent requests can call them directly;
// c.Tools order is always baseTools order followed by newly loaded tools in
// DeferredTools order, which keeps repeated renders byte-identical once no new
// tool was found.

func (c *Config) mountSearchedToolsEnabled() bool {
	return c != nil && c.MountSearchedTools != nil && *c.MountSearchedTools
}

// rebuildToolsLocked is the single runtime writer of c.Tools. Callers must hold
// toolsMu (write lock). It reads the explicitly initialized baseTools snapshot;
// direct assignments to the exported Tools field are never captured as base.

func (c *Config) rebuildToolsLocked() {
	seen := make(map[string]bool, len(c.baseTools))
	out := make([]llm.ToolDef, 0, len(c.baseTools)+len(c.searchedDeferred))
	for _, d := range c.baseTools {
		if d.Function.Name != "" && !seen[d.Function.Name] {
			seen[d.Function.Name] = true
			out = append(out, d)
		}
	}
	// Only currently offered DeferredTools entries are mounted.
	if c.mountSearchedToolsEnabled() {
		for _, d := range c.DeferredTools {
			name := d.Function.Name
			if name == "" || !c.searchedDeferred[name] || seen[name] {
				continue
			}
			seen[name] = true
			out = append(out, d)
		}
	}
	c.Tools = out
	c.toolsVersion++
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

// deferredToolsSnapshot returns a consistent copy of the deferred registry
// under the toolsMu read lock.
func (c *Config) deferredToolsSnapshot() []llm.ToolDef {
	if c == nil {
		return nil
	}
	c.toolsMu.RLock()
	defer c.toolsMu.RUnlock()
	return slices.Clone(c.DeferredTools)
}

// subtaskOfferedTools returns the base tool list a child subtask may pick from.
// It intentionally ignores the deferred registry and whatever the parent
// happened to mount via tool_search: children get the same eager/base tools as
// on main, and child capabilities do not depend on the parent's search history.
func (c *Config) subtaskOfferedTools() []llm.ToolDef {
	if c == nil {
		return nil
	}
	c.toolsMu.RLock()
	defer c.toolsMu.RUnlock()
	base := c.baseTools
	if !c.baseToolsSet {
		// Hand-built Config values that never called SetBaseTools (mostly tests)
		// treat their initial wire list as the base universe.
		base = c.Tools
	}
	out := make([]llm.ToolDef, 0, len(base))
	seen := make(map[string]bool, cap(out))
	for _, d := range base {
		if d.Function.Name == "" || seen[d.Function.Name] {
			continue
		}
		seen[d.Function.Name] = true
		out = append(out, d)
	}
	return out
}

func (c *Config) toolsIndexSnapshot() (toolsDefs, deferred []llm.ToolDef, version uint64) {
	c.toolsMu.RLock()
	defer c.toolsMu.RUnlock()
	return slices.Clone(c.Tools), slices.Clone(c.DeferredTools), c.toolsVersion
}

// requestToolSnapshot freezes the gate inputs for one model request: the tool
// names actually sent on wire tools and the deferred tools already searched
// when the request started. Tool calls produced by that request are checked
// against this snapshot, so a tool_search in the same assistant message only
// unlocks its tool on the next request.
type requestToolSnapshot struct {
	defs     map[string]bool
	searched map[string]bool
}

func (c *Config) captureRequestTools() ([]llm.ToolDef, requestToolSnapshot) {
	if c == nil {
		return nil, requestToolSnapshot{}
	}
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	c.ensureSearchedToolsMountedLocked()
	defs := slices.Clone(c.Tools)
	snap := requestToolSnapshot{
		defs:     make(map[string]bool, len(defs)),
		searched: make(map[string]bool, len(c.searchedDeferred)),
	}
	for _, d := range defs {
		snap.defs[d.Function.Name] = true
	}
	for name := range c.searchedDeferred {
		snap.searched[name] = true
	}
	return defs, snap
}

// toolCallAllowedInRequest applies the hard deferred-tool gate against the
// request-start snapshot. Direct calls must appear in the wire tools sent with
// that request. tool_call proxy calls may target any tool in those wire tools or
// any deferred tool already searched when the request started, which keeps
// searched tools reachable when mountSearchedTools is false. Without a
// request-start snapshot it fails closed so a future caller cannot bypass the
// same-response gate.
func (t *taskRun) toolCallAllowedInRequest(toolName, args string) bool {
	snap := t.requestTools
	if snap == nil {
		return false
	}
	if !snap.defs[toolName] {
		return false
	}
	if toolName != tools.ToolCallTool {
		return true
	}
	target, _, err := unwrapToolCallProxy(args)
	if err != nil {
		// Let the tool_call handler report the malformed proxy arguments.
		return true
	}
	return snap.defs[target] || snap.searched[target]
}

func (t *taskRun) proxyTargetAllowedInRequest(target string) bool {
	snap := t.requestTools
	if snap == nil {
		return false
	}
	return snap.defs[target] || snap.searched[target]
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
	if !c.mountSearchedToolsEnabled() {
		return
	}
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
	c.rebuildToolsLocked()
}

func (c *Config) recordSearchedDeferred(names []string) {
	if c == nil || len(names) == 0 {
		return
	}
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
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

// unmountedSearchedToolSchema returns the deferred JSON schema for a searched
// tool that is intentionally not on the wire tool list (mountSearchedTools
// disabled). Direct-call denials and invalid-args messages re-emit it so the
// model is not left guessing tool_call arguments after compaction/resume.
func (t *taskRun) unmountedSearchedToolSchema(name string) string {
	if t.c == nil || t.c.mountSearchedToolsEnabled() || !t.c.isSearchedDeferred(name) {
		return ""
	}
	t.ensureToolIndex()
	schema, ok := t.deferredSchemas[name]
	if !ok || len(schema) == 0 {
		return ""
	}
	return string(schema)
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
	_, isEager := t.eagerSchemas[label]
	searchedNow := t.c.isSearchedDeferred(label)
	if t.requestTools == nil {
		obs := fmt.Sprintf("Tool %q is not available because this request has no tool snapshot. Do not retry this tool call; retry in a new request.", label)
		t.denyPolicyTool(tc, name, wireArgs, tools.AuditSourcePolicy,
			"tool request snapshot missing: "+label,
			"tool request snapshot missing: "+label, obs,
			fmt.Errorf("tool %s is not available without a request tool snapshot", label))
		return
	}
	if snap := t.requestTools; snap != nil && !snap.defs[label] && (isEager || searchedNow) {
		if snap.searched[label] {
			obs := fmt.Sprintf("Tool %q is not mounted in this request's tools list because mountSearchedTools is disabled. Call it through tool_call with its name and arguments.", label)
			if schema := t.unmountedSearchedToolSchema(label); schema != "" {
				obs += " Schema: " + schema
			}
			t.denyPolicyTool(tc, name, wireArgs, tools.AuditSourcePolicy,
				"tool not mounted (mountSearchedTools=false): "+label,
				"tool not mounted (mountSearchedTools=false): "+label, obs,
				fmt.Errorf("tool %s is not mounted in wire tools; call it through tool_call", label))
			return
		}
		obs := fmt.Sprintf("Tool %q became available after this request started (for example via tool_search in the same response). Tool calls in this response are checked against the tools available when the request started; retry it in the next request.", label)
		t.denyPolicyTool(tc, name, wireArgs, tools.AuditSourcePolicy,
			"tool not available until the next request: "+label,
			"tool not available until the next request: "+label, obs,
			fmt.Errorf("tool %s is not available until the next request", label))
		return
	}
	if isDeferred || searchedNow {
		obs := fmt.Sprintf("Tool %q has not been loaded via tool_search. Call tool_search first to load its schema.", label)
		t.denyPolicyTool(tc, name, wireArgs, tools.AuditSourcePolicy,
			"tool not loaded via tool_search: "+label,
			"tool not loaded via tool_search: "+label, obs,
			fmt.Errorf("tool %s has not been loaded via tool_search; call tool_search first", label))
		return
	}
	obs := fmt.Sprintf("Tool %s is not available in this turn. Do not retry this tool call; explain and propose an alternative.", label)
	t.denyPolicyTool(tc, name, wireArgs, tools.AuditSourcePolicy,
		"tool not offered in this turn", "tool not offered: "+label, obs,
		fmt.Errorf("tool %s not offered in this turn", label))
}
