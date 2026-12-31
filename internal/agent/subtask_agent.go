package agent

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"nook/internal/agentdef"
	"nook/internal/llm"
)

// resolveAgent finds the subagent type a delegate call names; nil means a
// built-in profile.
func (c *Config) resolveAgent(name, profile string, writable bool) (*agentdef.Definition, error) {
	name = strings.TrimSpace(name)
	if name == "" {
		return nil, nil
	}
	if strings.TrimSpace(profile) != "" {
		return nil, errors.New("pass either agent or profile, not both")
	}
	i := slices.IndexFunc(c.Agents, func(d agentdef.Definition) bool { return d.Name == name })
	if i < 0 {
		known := make([]string, len(c.Agents))
		for i, d := range c.Agents {
			known[i] = d.Name
		}
		return nil, fmt.Errorf("unknown agent %q; defined: %s", name, strings.Join(known, ", "))
	}
	def := c.Agents[i]
	switch {
	case def.Writable() && !writable:
		return nil, fmt.Errorf("agent %q can change files and requires writable=true", name)
	case !def.Writable() && writable:
		return nil, fmt.Errorf("agent %q is read-only and cannot be used with writable=true", name)
	}
	if mcp, _ := c.agentMCPTools(def); len(mcp) == 0 && len(agentTools(def, c.parentTools())) == 0 {
		return nil, fmt.Errorf("agent %q has no tool that is currently available", name)
	}
	return &def, nil
}

// parentTools is everything the parent can call, deferred tools included.
func (c *Config) parentTools() []llm.ToolDef {
	return append(slices.Clone(c.Tools), c.DeferredTools...)
}

// agentTools narrows the parent's tools to the type's list and to what a child
// process can run.
func agentTools(def agentdef.Definition, offered []llm.ToolDef) []llm.ToolDef {
	var out []llm.ToolDef
	for _, t := range writableSubtaskTools(offered) {
		if slices.Contains(def.Tools, t.Function.Name) {
			out = append(out, t)
		}
	}
	return out
}

// applyAgent turns a prepared child into the user-defined type.
func (c *Config) applyAgent(s *investigationSpec, def *agentdef.Definition) {
	s.Tools = agentTools(*def, c.parentTools())
	s.AgentPrompt = def.Prompt
	var missing []string
	s.MCPTools, missing = c.agentMCPTools(*def)
	if len(missing) != 0 {
		note := "MCP server(s) with no available tools in this run: " + strings.Join(missing, ", ") + "."
		s.AgentPrompt += "\n\n" + note
		c.emit(Event{Kind: EventNotice, NoticeLevel: "warning", Text: "Agent " + def.Name + ": " + note})
	}
	s.MaxSteps = maxReviewerSubtaskSteps
	if def.Writable() {
		s.MaxSteps = maxWritableSubtaskSteps
	}
	if limit, limited := c.EffectiveMaxSteps(); limited {
		s.MaxSteps = min(s.MaxSteps, limit)
	}
}

// childToolsAndPrompt is the worker's view of its own tools and instructions.
func (s *investigationSpec) childToolsAndPrompt() ([]llm.ToolDef, string) {
	if s.AgentPrompt == "" {
		defs, prompt, _ := subtaskToolsAndPrompt(s.Profile, s.Writable, s.Tools)
		return defs, prompt
	}
	defs := append(writableSubtaskTools(s.Tools), s.MCPTools...)
	scope := "\n\nWork read-only within the parent's workspace; do not modify files."
	if s.Writable {
		scope = "\n\nYou work inside an isolated temporary git worktree. The parent working tree is untouched; changed files and diff are summarized back to the parent automatically."
	}
	return defs, formatSubtaskPrompt(s.AgentPrompt+scope+" Follow applicable project guidance and approval requirements.", defs)
}
