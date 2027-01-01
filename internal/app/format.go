package app

import (
	"fmt"
	"strings"
	"time"

	"nook/internal/config"
	"nook/internal/session"
	"nook/internal/textutil"
	"nook/internal/tools"
)

type ResolvedModel struct {
	ID            string   `json:"id"`
	Name          string   `json:"name"`
	API           string   `json:"api"`
	ContextWindow int      `json:"context_window"`
	MaxTokens     int      `json:"max_tokens"`
	Input         []string `json:"input"`
	// Reasoning and Effort are the model's config values; RPC set_effort
	// accepts an override when either is set.
	Reasoning bool   `json:"reasoning"`
	Effort    string `json:"effort"`
}

type ResolvedProvider struct {
	Name   string          `json:"name"`
	API    string          `json:"api"`
	Models []ResolvedModel `json:"models"`
}

// ListResolvedModels resolves all configured providers and their models in O(P + M).
// Consumed by both REPL format.go and RPC list_models.
func ListResolvedModels(cfg *config.File) []ResolvedProvider {
	if cfg == nil {
		return []ResolvedProvider{}
	}
	defaultInput := []string{"text"}
	list := make([]ResolvedProvider, 0, len(cfg.Providers))
	for _, name := range cfg.ProviderNames() {
		prov := cfg.Providers[name]
		provAPI, _ := config.NormalizeAPI(prov.API)
		models := make([]ResolvedModel, 0, len(prov.Models)+1)
		seen := make(map[string]struct{}, len(prov.Models)+1)
		for _, e := range prov.Models {
			if _, dup := seen[e.ID]; dup {
				continue
			}
			seen[e.ID] = struct{}{}
			api := provAPI
			if e.API != "" {
				if norm, err := config.NormalizeAPI(e.API); err == nil {
					api = norm
				} else {
					api = e.API
				}
			}
			cw := config.DefaultContextWindow
			if e.ContextWindow != nil {
				cw = *e.ContextWindow
			}
			mt := config.DefaultMaxTokens
			if e.MaxTokens != nil {
				mt = *e.MaxTokens
			}
			input := e.Input
			if len(input) == 0 {
				input = defaultInput
			}
			effort, _ := config.NormalizeEffort(e.Effort)
			models = append(models, ResolvedModel{
				ID:            e.ID,
				Name:          e.Name,
				API:           api,
				ContextWindow: cw,
				MaxTokens:     mt,
				Input:         input,
				Reasoning:     e.Reasoning,
				Effort:        effort,
			})
		}
		if prov.Model != "" {
			if _, dup := seen[prov.Model]; !dup {
				models = append(models, ResolvedModel{
					ID:            prov.Model,
					API:           provAPI,
					ContextWindow: config.DefaultContextWindow,
					MaxTokens:     config.DefaultMaxTokens,
					Input:         defaultInput,
				})
			}
		}
		list = append(list, ResolvedProvider{Name: name, API: provAPI, Models: models})
	}
	return list
}

type StatusSnapshot struct {
	SessionID        string `json:"session"`
	Messages         int    `json:"messages"`
	Root             string `json:"root"`
	WorkspaceTrusted bool   `json:"workspace_trusted"`
	Model            string `json:"model"`
	API              string `json:"api"`
	ContextLimit     int    `json:"context_window"`
	MaxSteps         int    `json:"max_steps"`
	MaxStepsLimited  bool   `json:"max_steps_limited"`
	ApprovalMode     string `json:"mode"`
	ToolMode         string `json:"tool_mode"`
	Sandbox          bool   `json:"sandbox"`
	TodoCount        int    `json:"todos"`
	UndoTurns        int    `json:"undo_turns"`
	MCPTools         int    `json:"mcp_tools"`
}

// StatusSnapshot returns a structured snapshot of current App state.
// Consumed by REPL printStatus (format.go) and RPC status query.
func (a *App) StatusSnapshot() StatusSnapshot {
	if a == nil {
		return StatusSnapshot{}
	}
	stepsLimit, stepsLimited := a.EffectiveMaxSteps()
	snap := StatusSnapshot{
		SessionID:        a.sessionID(),
		Messages:         len(a.History),
		Root:             a.Root,
		WorkspaceTrusted: a.WorkspaceTrusted,
		ContextLimit:     a.ContextLimitSnapshot(),
		MaxSteps:         stepsLimit,
		MaxStepsLimited:  stepsLimited,
		ToolMode:         string(a.ToolMode()),
	}
	if a.Cfg != nil {
		a.mu.RLock()
		if a.Cfg.Client != nil {
			snap.Model = a.Cfg.Client.Model
			snap.API = a.Cfg.Client.API
		}
		a.mu.RUnlock()
		snap.ApprovalMode = a.Cfg.ApprovalMode()
		if a.Cfg.Exec != nil {
			snap.Sandbox = a.Cfg.Exec.Sandbox
			snap.TodoCount = len(a.Cfg.Exec.ListTodos())
		}
	}
	if a.MCP != nil {
		snap.MCPTools = len(a.MCP.ToolDefs())
	}
	if a.Undo != nil {
		snap.UndoTurns = a.Undo.Len()
	}
	return snap
}

func (r *Runner) printResumed(id string, n int) {
	if r.App.ResumedMessage != "" {
		r.Print("%s", r.App.ResumedMessage)
		return
	}
	r.Print("Resumed session %s (%d messages).", id, n)
}

func (r *Runner) printHelp() {
	var b strings.Builder
	b.WriteString("Built-in commands:\n")
	for i, spec := range builtinSlashCommands {
		if i > 0 {
			b.WriteByte('\n')
		}
		fmt.Fprintf(&b, "  %-22s %s", spec.Usage, spec.Description)
	}
	if r.App != nil && r.App.PluginRegistry() != nil {
		if names := r.App.PluginRegistry().CommandNames(); len(names) > 0 {
			b.WriteString("\n\nPlugin commands:\n")
			for i, name := range names {
				if i > 0 {
					b.WriteByte('\n')
				}
				fmt.Fprintf(&b, "  /%s", name)
			}
		}
	}
	r.Print("%s", b.String())
}

func (r *Runner) printStatus() {
	snap := r.App.StatusSnapshot()
	trust := "untrusted"
	if snap.WorkspaceTrusted {
		trust = "trusted"
	}
	var b strings.Builder
	fmt.Fprintf(&b, "Session:     %s (%d messages)\n", snap.SessionID, snap.Messages)
	fmt.Fprintf(&b, "Workspace:   %s (%s)\n", snap.Root, trust)
	fmt.Fprintf(&b, "Model:       %s (api=%s, context=%d, max-steps=%s)\n", snap.Model, snap.API, snap.ContextLimit, FormatMaxSteps(snap.MaxSteps, snap.MaxStepsLimited))
	fmt.Fprintf(&b, "Safety:      mode=%s  tool-mode=%s  sandbox=%t\n", snap.ApprovalMode, snap.ToolMode, snap.Sandbox)
	fmt.Fprintf(&b, "State:       todos=%d  undo-turns=%d  mcp-tools=%d", snap.TodoCount, snap.UndoTurns, snap.MCPTools)
	r.Print("%s", b.String())
}

// printModels lists every configured model, current one marked *.
func (r *Runner) printModels() {
	a := r.App
	if a == nil || a.Config == nil {
		r.Print("No config loaded.")
		return
	}
	r.Print("Models (current marked *):")
	for _, prov := range ListResolvedModels(a.Config) {
		for _, mdl := range prov.Models {
			mark := " "
			if prov.Name == a.Provider && mdl.ID == a.Model.ID {
				mark = "*"
			}
			r.Print("%s %s/%s (%s)", mark, prov.Name, mdl.ID, mdl.API)
		}
	}
	r.Print("Usage: /model <provider>/<model> or /model <model>")
}

// printSessions lists the sessions, newest first, current marked *.
func (r *Runner) printSessions() {
	list, err := session.List()
	if err != nil {
		r.Print("[error] %v", err)
		return
	}
	if len(list) == 0 {
		r.Print("No sessions yet.")
		return
	}
	r.Print("Sessions (newest first; * = current):")
	currentID := r.App.sessionID()
	for _, s := range list {
		mark := " "
		if currentID != "" && s.ID == currentID {
			mark = "*"
		}
		line := fmt.Sprintf("%s %s  %d msgs  %s", mark, s.ID, s.Messages, s.Modified.Format("2006-01-02 15:04"))
		if s.Preview != "" {
			line += "  " + s.Preview
		}
		r.Print("%s", line)
	}
	r.Print("/resume <id> to switch, /rename <old> <new> to rename.")
}

// printTrash lists deleted sessions in trash, newest first.
func (r *Runner) printTrash() {
	list, err := session.ListTrash()
	if err != nil {
		r.Print("[error] %v", err)
		return
	}
	if len(list) == 0 {
		r.Print("Trash is empty.")
		return
	}
	r.Print("Trashed sessions (newest first):")
	for _, entry := range list {
		if entry.Corrupt {
			r.Print("  %s  [corrupt]  %s", entry.ID, entry.Error)
			continue
		}
		r.Print("  %s  session=%s  deleted=%s  expires=%s  %d bytes",
			entry.ID,
			entry.SessionID,
			entry.DeletedAt.Local().Format("2006-01-02 15:04"),
			entry.ExpiresAt.Local().Format("2006-01-02 15:04"),
			entry.Bytes,
		)
	}
	r.Print("/trash restore <id> to restore, /trash purge <id> or /trash purge-expired to remove permanently.")
}

func (r *Runner) printSessionSearch(query string) {
	if query == "" {
		r.Print("Usage: /sessions search <query>")
		return
	}
	matches, err := session.Search(query, 20)
	if err != nil {
		r.Print("[error] %v", err)
		return
	}
	if len(matches) == 0 {
		r.Print("No sessions matching %q.", query)
		return
	}
	r.Print("Sessions matching %q (%d):", query, len(matches))
	for _, m := range matches {
		r.Print("  %s (%s, %d msgs) — %s", m.SessionID, m.Role, m.Messages, m.Snippet)
	}
}

// printPlugins lists every discovered plugin with its tools and state.
func (r *Runner) printPlugins() {
	reg := r.App.PluginRegistry()
	if reg == nil {
		r.Print("No plugins found.")
		return
	}
	infos := reg.Infos()
	if len(infos) == 0 {
		r.Print("No plugins found in %s.", reg.Dir())
		return
	}
	r.Print("Plugins in %s:", reg.Dir())
	for _, info := range infos {
		parts := []string{info.Name}
		if info.Version != "" {
			parts = append(parts, info.Version)
		}
		if info.Scope != "" {
			parts = append(parts, "["+info.Scope+"]")
		}
		parts = append(parts, "["+info.State+"]")
		if info.Description != "" {
			parts = append(parts, info.Description)
		}
		if len(info.Tools) > 0 {
			parts = append(parts, "tools: "+strings.Join(info.Tools, ", "))
		}
		if len(info.Commands) > 0 {
			parts = append(parts, "commands: "+strings.Join(info.Commands, ", "))
		}
		if len(info.Hooks) > 0 {
			parts = append(parts, "hooks: "+strings.Join(info.Hooks, ", "))
		}
		if info.Reason != "" {
			parts = append(parts, "("+info.Reason+")")
		}
		r.Print("%s", strings.Join(parts, "  "))
	}
	r.Print("Edit plugins.disabled in the config file and restart to change which plugins load.")
}

// printJobs lists the background bash jobs of this process, oldest first.
func (r *Runner) printJobs() {
	if r.App == nil || r.App.Cfg == nil || r.App.Cfg.Exec == nil {
		r.Print("No background jobs.")
		return
	}
	jobs := r.App.Cfg.Exec.Jobs()
	if len(jobs) == 0 {
		r.Print("No background jobs.")
		return
	}
	for _, j := range jobs {
		snap := j.Snapshot()
		cmd := snap.Command
		if len(cmd) > 80 {
			cmd = textutil.Prefix(cmd, 77) + "…"
		}
		line := fmt.Sprintf("%s  %s  %s  %s", snap.ID, snap.Status, j.Elapsed().Round(time.Second), cmd)
		if snap.PID > 0 {
			line += fmt.Sprintf("  pid=%d", snap.PID)
		}
		if snap.Cwd != "" {
			line += fmt.Sprintf("  cwd=%s", snap.Cwd)
		}
		if snap.OutputFile != "" {
			line += fmt.Sprintf("  output=%s", snap.OutputFile)
		}
		if snap.Status == tools.JobDone {
			line += fmt.Sprintf("  exit %d", snap.Result.ExitCode)
			if snap.Result.Err != nil {
				line += fmt.Sprintf("  (%v)", snap.Result.Err)
			}
		}
		r.Print("%s", line)
	}
}
