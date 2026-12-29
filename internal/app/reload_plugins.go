package app

import (
	"context"
	"fmt"
	"os"
	"slices"

	"nook/internal/agent"
	"nook/internal/llm"
	"nook/internal/plugins"
	"nook/internal/tools"
)

// ReloadPlugins rediscovers plugins from the workspace root, swaps the active
// registry and executor plugin reference, and rebuilds the tool list.
func (a *App) ReloadPlugins(ctx context.Context) []error {
	var disabled []string
	if a.Config != nil && a.Config.Plugins != nil {
		disabled = a.Config.Plugins.Disabled
	}
	reg, errs := plugins.Discover(ctx, a.Root, disabled, a.WorkspaceTrusted)
	reg.ModeSetter = func(name string) error { return a.SetToolMode(agent.ToolMode(name)) }
	reg.ModeGetter = func() string { return string(a.ToolMode()) }
	reg.SessionGetter = a.sessionID

	a.Plugins = reg
	if a.Cfg != nil {
		if a.Cfg.Exec != nil {
			a.Cfg.Exec.Plugins = reg
		}
		var mcpTools []llm.ToolDef
		if a.MCP != nil {
			mcpTools = a.MCP.ToolDefs()
		}
		all := append(append(agent.ToolDefs(), reg.ToolDefs()...), mcpTools...)
		if !a.WorkspaceTrusted {
			all = slices.DeleteFunc(all, func(d llm.ToolDef) bool {
				return d.Function.Name == tools.GuidanceTool || d.Function.Name == tools.GitStatusTool || d.Function.Name == tools.LSPTool
			})
		}
		if a.Config != nil && a.Config.WebSearch == nil && os.Getenv("BRAVE_API_KEY") == "" && os.Getenv("TAVILY_API_KEY") == "" && os.Getenv("SEARXNG_URL") == "" {
			all = slices.DeleteFunc(all, func(d llm.ToolDef) bool {
				return d.Function.Name == tools.WebSearchTool
			})
		}
		if a.Config != nil && len(a.Config.DisabledTools) > 0 {
			all = agent.FilterDisabledTools(all, a.Config.DisabledTools)
		}
		all = agent.ApplySubtaskWorktreeToolDescription(all, a.Cfg.SubtaskWorktreeEnabled())
		deferTools := len(mcpTools) > 0
		if a.Config != nil && a.Config.DeferredTools != nil {
			deferTools = *a.Config.DeferredTools
		}
		var deferred []llm.ToolDef
		if deferTools && a.Config != nil {
			all, deferred = agent.PartitionDeferredToolsWithCore(all, a.Config.CoreTools, a.Config.EagerTools)
		}
		if a.TeamMode() {
			all = append(all, tools.TeamToolDefs()...)
		}
		a.allTools = agent.ApplySubtaskWorktreeToolDescription(all, a.Cfg.SubtaskWorktreeEnabled())
		a.Cfg.Tools = a.allTools
		a.Cfg.DeferredTools = agent.ApplySubtaskWorktreeToolDescription(deferred, a.Cfg.SubtaskWorktreeEnabled())
		if a.baseSystem != "" {
			a.Cfg.System = a.baseSystem + agent.BuildDeferredDirectory(deferred)
		}
	}
	for _, err := range errs {
		fmt.Fprintf(os.Stderr, "warning: plugin: %v\n", err)
	}
	return errs
}
