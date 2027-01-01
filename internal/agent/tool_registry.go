package agent

import (
	"bytes"

	"nook/internal/llm"
)

// Tool registry access. ReloadPlugins and SetTeamMode can run on an RPC
// goroutine while a turn is reading the tool lists, so every read and
// write of Config.Tools / DeferredTools / System after setup goes
// through toolsMu. Writers replace the slices wholesale and never
// mutate definitions in place, so a snapshot slice header taken under
// the lock stays valid after it is released.

func (c *Config) eagerTools() []llm.ToolDef {
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	return c.Tools
}

func (c *Config) deferredTools() []llm.ToolDef {
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	return c.DeferredTools
}

func (c *Config) toolLists() (eager, deferred []llm.ToolDef) {
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	return c.Tools, c.DeferredTools
}

func (c *Config) systemPrompt() string {
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	return c.System
}

// ReplaceToolRegistry atomically swaps the eager/deferred tool lists
// (and the system prompt, unless system is empty) and clears the
// searched-deferred set: after a reload, a deferred tool may keep its
// name but carry a different schema, and the model must search again
// before tool_call unlocks it. Clearing under the same lock that
// searchDeferredTools records under means a search racing the reload
// cannot resurrect an entry for the old schema.
func (c *Config) ReplaceToolRegistry(tools, deferred []llm.ToolDef, system string) {
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	c.Tools = tools
	c.DeferredTools = deferred
	if system != "" {
		c.System = system
	}
	c.searchedDeferred = nil
	c.registryGen++
}

// SetEagerTools swaps only the eager list (team mode attach/detach).
// The deferred partition and its schemas are unchanged, so the
// searched set stays valid.
func (c *Config) SetEagerTools(tools []llm.ToolDef) {
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	c.Tools = tools
}

// ClearSearchedDeferredTools drops every searched entry, re-gating all
// deferred tools until tool_search returns their schemas again.
func (c *Config) ClearSearchedDeferredTools() {
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	c.searchedDeferred = nil
	c.registryGen++
}

// mcpToolLister is implemented by the MCP manager; the agent only
// needs current definitions to detect schema drift on reconnect.
type mcpToolLister interface {
	ToolDefs() []llm.ToolDef
}

// syncMCPToolRegistry reconciles the tool lists with the MCP
// manager's current definitions. An MCP server that reconnects (idle
// unload, subprocess exit) re-registers its tools in the manager, and
// Dispatch executes the new definitions — without this sync the
// agent would keep gating/validating against the stale snapshot and
// a searched entry would unlock a schema the model never saw. On
// any drift (changed/added/removed MCP definition) the lists are
// updated in place (partition preserved; new tools land deferred),
// the searched set is cleared and the generation bumped. Called at
// request start and before gate decisions; a no-op when definitions
// match or no MCP runner is attached. Residual: a reconnect landing
// between the gate check and Dispatch within one call can still swap
// the implementation under an approved call; the window is one tool
// execution and the server is user-configured.
func (c *Config) syncMCPToolRegistry() {
	if c.Exec == nil || c.Exec.MCP == nil {
		return
	}
	lister, ok := c.Exec.MCP.(mcpToolLister)
	if !ok {
		return
	}
	defs := lister.ToolDefs()
	fresh := make(map[string]llm.ToolDef, len(defs))
	for _, d := range defs {
		fresh[d.Function.Name] = d
	}
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	drift := false
	seen := make(map[string]bool, len(fresh))
	for _, list := range [][]llm.ToolDef{c.Tools, c.DeferredTools} {
		for _, d := range list {
			if fd, isMCP := fresh[d.Function.Name]; isMCP {
				seen[d.Function.Name] = true
				if fd.Function.Description != d.Function.Description ||
					!bytes.Equal(fd.Function.Parameters, d.Function.Parameters) {
					drift = true
				}
			} else if c.mcpToolNames[d.Function.Name] {
				drift = true // previously MCP, now gone
			}
		}
	}
	for name := range fresh {
		if !seen[name] {
			drift = true // new MCP tool not in the registry yet
		}
	}
	if !drift {
		c.mcpToolNames = make(map[string]bool, len(fresh))
		for name := range fresh {
			c.mcpToolNames[name] = true
		}
		return
	}
	replace := func(list []llm.ToolDef) []llm.ToolDef {
		out := make([]llm.ToolDef, 0, len(list))
		for _, d := range list {
			if fd, isMCP := fresh[d.Function.Name]; isMCP {
				out = append(out, fd)
				delete(fresh, d.Function.Name)
			} else if c.mcpToolNames[d.Function.Name] {
				// Removed MCP tool: drop it.
				continue
			} else {
				out = append(out, d)
			}
		}
		return out
	}
	c.Tools = replace(c.Tools)
	c.DeferredTools = replace(c.DeferredTools)
	for _, d := range defs {
		if _, isNew := fresh[d.Function.Name]; isNew {
			c.DeferredTools = append(c.DeferredTools, d)
			delete(fresh, d.Function.Name)
		}
	}
	c.mcpToolNames = make(map[string]bool, len(defs))
	for _, d := range defs {
		c.mcpToolNames[d.Function.Name] = true
	}
	c.searchedDeferred = nil
	c.registryGen++
}

func (c *Config) isSearchedDeferred(name string) bool {
	c.toolsMu.Lock()
	defer c.toolsMu.Unlock()
	return c.searchedDeferred[name]
}
