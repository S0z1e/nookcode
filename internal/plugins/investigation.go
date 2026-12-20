package plugins

import (
	"context"
	"fmt"
	"path/filepath"
	"time"
)

// HookProgram pins the entry that actually registered the parent's hooks.
// A child must never discover an added, edited or previously skipped plugin.
type HookProgram struct {
	Manifest                   Manifest
	Source                     string
	ToolCall, ToolResult, Stop bool
}

type InvestigationHooks struct {
	Programs []HookProgram
	Timeout  time.Duration
	Mode     string
	Session  string
}

func (r *Registry) InvestigationHooks() (InvestigationHooks, error) {
	hooks := InvestigationHooks{Timeout: r.timeout(), Mode: "default"}
	if r == nil {
		return hooks, nil
	}
	for _, p := range r.plugins {
		if !p.hasHook("tool_call") && !p.hasHook("tool_result") && !p.hasHook("stop") {
			continue
		}
		if !p.mu.TryLock() {
			return hooks, fmt.Errorf("policy hooks for plugin %s are busy", p.Name)
		}
		program := p.program
		ready := !p.broken && p.pendingStop == nil
		p.mu.Unlock()
		if !ready || program.Manifest.Name == "" {
			return hooks, fmt.Errorf("policy hooks for plugin %s are unavailable", p.Name)
		}
		hooks.Programs = append(hooks.Programs, program)
	}
	if r.ModeGetter != nil {
		hooks.Mode = r.ModeGetter()
	}
	if r.SessionGetter != nil {
		hooks.Session = r.SessionGetter()
	}
	return hooks, nil
}

// Open creates fresh JS runtimes for the read-only investigation. A required
// program failing to initialize stops the child before its first request.
func (h InvestigationHooks) Open(ctx context.Context, root string) (*Registry, error) {
	r := &Registry{CallTimeout: h.Timeout, isolated: true, ModeGetter: func() string { return h.Mode }, SessionGetter: func() string { return h.Session }}
	for _, program := range h.Programs {
		if err := validateManifest(program.Manifest); err != nil {
			return nil, err
		}
		dir := filepath.Join(root, ".agents", "plugins", program.Manifest.Name)
		loadCtx, cancel := context.WithTimeout(ctx, initialLoadTimeout)
		p, err := loadProgram(loadCtx, nil, dir, program)
		cancel()
		if err != nil {
			return nil, err
		}
		if p.hasHook("tool_call") != program.ToolCall || p.hasHook("tool_result") != program.ToolResult || p.hasHook("stop") != program.Stop {
			closeRuntime(p.rt)
			return nil, fmt.Errorf("investigation hooks for plugin %s changed during initialization", p.Name)
		}
		p.registry = r
		r.plugins = append(r.plugins, p)
	}
	return r, nil
}
