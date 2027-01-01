// Package app holds the setup and turn-running logic shared by the plain
// CLI (cmd/nookcode) and JSON-RPC server (internal/rpc). It never imports any
// UI code: the caller supplies the event renderer and the line printer.
package app

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"

	"nook/internal/agent"
	"nook/internal/approvalmode"
	"nook/internal/config"
	"nook/internal/hooks"
	"nook/internal/llm"
	"nook/internal/lsp"
	"nook/internal/mcp"
	"nook/internal/memory"
	"nook/internal/plugins"
	"nook/internal/session"
	"nook/internal/skills"
	"nook/internal/tools"
)

type App struct {
	// mu guards the mutable session state below that ReloadPlugins,
	// SetTeamMode, SwitchModel, SetContextLimit and SetToolMode swap
	// while other goroutines may read it (REPL, RPC queries, embedded
	// callers): Plugins, allTools, baseSystem, toolMode,
	// pendingReminder, Provider, Model, ContextLimit and
	// contextLimitOverride. RPC workControl serializes the official
	// entry points, but the public API must not rely on that. Readers
	// outside this package use PluginRegistry/ToolMode/TeamMode/
	// StatusSnapshot; never hold mu across a turn or a hook call.
	mu                   sync.RWMutex
	WorkspaceTrusted     bool
	Cfg                  *agent.Config
	Store                *session.Store
	History              []llm.Message
	Skills               []skills.Skill
	ContextLimit         int
	contextLimitOverride int
	Root                 string
	// Model is the resolved model entry: id, api, baseUrl,
	// contextWindow, maxTokens, samplingParams, headers, input.
	Model config.Model
	// Config is the loaded config file, kept so /model can re-resolve
	// a different provider or model mid-session. Provider is the
	// current provider's name ("" before Setup).
	Config   *config.File
	Provider string
	// ResumedMessage is non-empty when --resume loaded a session.
	ResumedMessage string
	// TUITheme is the resolved TUI theme name.
	TUITheme string
	// PendingImages are images attached for the next turn (/image,
	// -image, RPC attach_image).
	PendingImages []llm.Image
	PendingFiles  []llm.TextAttachment
	// Plugins is the loaded plugin registry (nil = none loaded).
	// Guarded by mu after Setup publishes the App; read it through
	// PluginRegistry.
	Plugins *plugins.Registry
	// Hooks runs optional declarative shell hooks configured in config.json.
	Hooks *hooks.Runner
	// Undo holds per-turn file snapshots for /undo rollback.
	Undo *tools.UndoStack
	// MCP manages connected Model Context Protocol servers (nil = none configured).
	MCP *mcp.Manager
	// LSP manages lazily started language servers for this workspace.
	LSP *lsp.Manager
	// Memory manages persistent cross-session notes for this workspace.
	Memory *memory.Store
	// toolMode is the loop's active tool policy (agent.ToolModeDefault
	// or ToolModePlan — NOT Cfg.Mode, the approval mode).
	toolMode agent.ToolMode
	// teamMode tracks whether opt-in team coordination tools are loaded.
	teamMode atomic.Bool
	// allTools is the full immutable tool list kept stable on Cfg.Tools across mode switches.
	allTools []llm.ToolDef
	// baseSystem is the startup system prompt before the deferred-tool directory is appended.
	baseSystem string
	// pendingReminder is a reminder for the next turn snapshot set by a mode switch.
	pendingReminder string
	// Writers with undelivered jobs remain owned across session switches.
	retainedStores map[*session.Store]struct{}
	orphansMu      sync.Mutex
	// imageCache memoizes immutable hydrated image blobs by (Path, Digest) for the active session.
	imageCache map[imageCacheKey]cachedImage
}

// EffectiveMaxSteps returns the active per-turn step limit and whether a cap is active.
func (a *App) EffectiveMaxSteps() (int, bool) {
	if a == nil || a.Cfg == nil {
		return agent.DefaultMaxSteps, true
	}
	return a.Cfg.EffectiveMaxSteps()
}

// FormatMaxSteps formats an effective step limit for startup banners ("50" or "unlimited").
func FormatMaxSteps(limit int, limited bool) string {
	if !limited {
		return "unlimited"
	}
	return strconv.Itoa(limit)
}

// SetOnEvent registers the event sink for agent turns.
func (a *App) SetOnEvent(fn func(agent.Event)) {
	if a == nil || a.Cfg == nil {
		return
	}
	a.Cfg.OnEvent = fn
}

// SplitModelArg parses a /model argument: "provider/model" or a bare model id.
func SplitModelArg(arg string) (provider, model string) {
	if p, m, ok := strings.Cut(arg, "/"); ok {
		return p, m
	}
	return "", arg
}

// FindModel locates a bare model id across providers: the current provider
// first, then the rest in config order.
func (a *App) FindModel(modelID string) (string, bool) {
	if a.Config == nil || modelID == "" {
		return "", false
	}
	a.mu.RLock()
	current := a.Provider
	a.mu.RUnlock()
	names := make([]string, 0, len(a.Config.Providers))
	if current != "" {
		names = append(names, current)
	}
	for _, n := range a.Config.ProviderNames() {
		if n != current {
			names = append(names, n)
		}
	}
	for _, n := range names {
		prov, ok := a.Config.Select(n)
		if !ok {
			continue
		}
		if prov.ConfiguredModel(modelID) {
			return n, true
		}
	}
	return "", false
}

// SwitchModel rebuilds the client for another provider/model mid-session (/model).
// A session effort override the new model cannot take is dropped.
func (a *App) SwitchModel(provider, model string) (provName, modelID, api string, err error) {
	sw, err := a.SwitchModelWithEffort(provider, model, nil)
	return sw.Provider, sw.Model, sw.API, err
}

// switchModel applies the switch. check, when set, vets the resolved model
// after every other validation and before anything changes.
func (a *App) switchModel(provider, model string, check func(config.Model) error) (provName, modelID, api string, err error) {
	if a.Config == nil || a.Cfg == nil {
		return "", "", "", fmt.Errorf("no config loaded")
	}
	cfg := a.Config
	searchOtherProviders := provider == "" && model != ""
	a.mu.RLock()
	currentProvider := a.Provider
	pendingImages := len(a.PendingImages)
	contextLimitOverride := a.contextLimitOverride
	currentAPI := ""
	if a.Cfg.Client != nil {
		currentAPI = a.Cfg.Client.API
	}
	a.mu.RUnlock()
	if provider == "" {
		provider = currentProvider
	}
	prov, ok := cfg.Select(provider)
	if !ok {
		return "", "", "", fmt.Errorf("unknown provider %q (configured: %s)", provider, strings.Join(cfg.ProviderNames(), ", "))
	}
	provName = cfg.SelectedName(provider)
	if provName == "" {
		provName = provider
	}
	if model == "" && provName == cfg.DefaultProvider {
		model = cfg.DefaultModel
	}
	mdl, ok := prov.ResolveModel(model)
	if !ok && searchOtherProviders {
		if p, found := a.FindModel(model); found && p != provName {
			prov, _ = cfg.Select(p)
			provName = cfg.SelectedName(p)
			if provName == "" {
				provName = p
			}
			mdl, ok = prov.ResolveModel(model)
		}
	}
	if !ok {
		return "", "", "", fmt.Errorf("unknown model %q for provider %q (models: %s)", model, provName, modelIDs(prov))
	}
	if mdl.ID == "" {
		return "", "", "", fmt.Errorf("provider %q: no model configured (set \"model\" or add a \"models\" entry)", provName)
	}
	apiMode := currentAPI
	if mdl.API != "" {
		m, err := config.NormalizeAPI(mdl.API)
		if err != nil {
			return "", "", "", fmt.Errorf("invalid api for model %q: %w", mdl.ID, err)
		}
		apiMode = m
	}
	baseURL, apiKey, headers, err := resolveEndpointCredentials(provName, prov, mdl)
	if err != nil {
		return "", "", "", err
	}
	imageInput := slices.Contains(mdl.Input, "image")
	if !imageInput && pendingImages > 0 {
		return "", "", "", fmt.Errorf("cannot switch to text-only model %q while %d image(s) are pending", mdl.ID, pendingImages)
	}
	if check != nil {
		if err := check(mdl); err != nil {
			return "", "", "", err
		}
	}
	contextLimit := resolveContextLimit(contextLimitOverride, mdl, cfg)
	client := buildLLMClient(provName, mdl, apiMode, baseURL, apiKey, headers, cfg, contextLimit, a.sessionID())
	// Commit under mu so concurrent switches and snapshot readers
	// never observe a torn Provider/Model/ContextLimit set. The
	// agent loop still reads Cfg.Client directly, so swapping the
	// client mid-turn remains the caller's serialization duty (RPC
	// workControl); mu only makes App-level state consistent.
	a.mu.Lock()
	a.Cfg.Client = client
	if a.Cfg.Exec != nil {
		a.Cfg.Exec.ImageInput = imageInput
	}
	a.Model = mdl
	a.Provider = provName
	a.ContextLimit = contextLimit
	a.Cfg.ContextLimit = contextLimit
	if _, ok := cfg.Providers[provName]; ok {
		a.Cfg.ProviderName = provName
	} else {
		a.Cfg.ProviderName = ""
	}
	a.Cfg.ResetPromptTokenState()
	a.mu.Unlock()
	return provName, mdl.ID, apiMode, nil
}

func modelIDs(p config.Provider) string {
	ids := []string{}
	if p.Model != "" {
		ids = append(ids, p.Model)
	}
	for _, m := range p.Models {
		ids = append(ids, m.ID)
	}
	return strings.Join(ids, ", ")
}

// SetContextLimit overrides the context window in tokens without writing the
// config. Zero clears the override and restores resolveContextLimit (env
// OPENAI_CONTEXT_LIMIT, model contextWindow, config contextLimit, or
// DefaultContextWindow). Negative values are rejected.
func (a *App) SetContextLimit(n int) error {
	if a.Cfg == nil {
		return fmt.Errorf("no config loaded")
	}
	if n < 0 {
		return fmt.Errorf("context_window must be >= 0 (got %d)", n)
	}
	a.mu.Lock()
	a.contextLimitOverride = n
	contextLimit := resolveContextLimit(n, a.Model, a.Config)
	prev := a.ContextLimit
	a.ContextLimit = contextLimit
	a.Cfg.ContextLimit = contextLimit
	if a.Cfg.Client != nil {
		a.Cfg.Client.MaxTokens = resolveMaxTokens(a.Model, a.Config, contextLimit)
	}
	a.mu.Unlock()
	if contextLimit > prev {
		a.Cfg.ResetCompactThrash()
	}
	return nil
}

// SetApprovalMode changes the approval policy safely even while a turn is running.
func (a *App) SetApprovalMode(mode string) error {
	if err := approvalmode.Validate(mode); err != nil {
		return err
	}
	a.Cfg.SetApprovalMode(mode)
	return nil
}

// ToolMode returns the loop's active tool policy (agent.ToolModeDefault or ToolModePlan).
func (a *App) ToolMode() agent.ToolMode {
	if a == nil {
		return agent.ToolModeDefault
	}
	a.mu.RLock()
	defer a.mu.RUnlock()
	if a.toolMode == "" {
		return agent.ToolModeDefault
	}
	return a.toolMode
}

// TeamMode reports whether opt-in team coordination tools are currently loaded.
func (a *App) TeamMode() bool {
	return a != nil && a.teamMode.Load()
}

// PluginRegistry returns the current plugin registry snapshot
// (nil = none loaded), safe against a concurrent ReloadPlugins.
func (a *App) PluginRegistry() *plugins.Registry {
	if a == nil {
		return nil
	}
	a.mu.RLock()
	defer a.mu.RUnlock()
	return a.Plugins
}

// AllTools returns a copy of the current eager tool list, safe
// against concurrent ReloadPlugins/SetTeamMode.
func (a *App) AllTools() []llm.ToolDef {
	if a == nil {
		return nil
	}
	a.mu.RLock()
	defer a.mu.RUnlock()
	return slices.Clone(a.allTools)
}

// ContextLimitSnapshot returns the current context window in tokens.
func (a *App) ContextLimitSnapshot() int {
	if a == nil {
		return 0
	}
	a.mu.RLock()
	defer a.mu.RUnlock()
	return a.ContextLimit
}

// currentModel returns the resolved model entry snapshot.
func (a *App) currentModel() config.Model {
	a.mu.RLock()
	defer a.mu.RUnlock()
	return a.Model
}

func (a *App) clearPendingReminder() {
	a.mu.Lock()
	a.pendingReminder = ""
	a.mu.Unlock()
}

func isTeamToolName(name string) bool {
	switch name {
	case tools.TeamTaskTool, tools.TeamSendTool, tools.TeamMailboxTool, tools.TeamStatusTool:
		return true
	default:
		return false
	}
}

// SetTeamMode dynamically attaches or detaches tools.TeamToolDefs() so normal
// single-agent sessions pay zero token/context overhead until /team on (or -team).
func (a *App) SetTeamMode(enabled bool) {
	if a == nil {
		return
	}
	// mu makes the check-then-store atomic: concurrent toggles
	// cannot double-append team tools or lose each other's update.
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.teamMode.Load() == enabled {
		return
	}
	a.teamMode.Store(enabled)
	filtered := slices.DeleteFunc(slices.Clone(a.allTools), func(d llm.ToolDef) bool {
		return isTeamToolName(d.Function.Name)
	})
	if enabled {
		filtered = append(filtered, tools.TeamToolDefs()...)
	}
	a.allTools = filtered
	if a.Cfg != nil {
		a.Cfg.SetEagerTools(a.allTools)
	}
}

// SetToolMode switches the loop's tool policy between turns while keeping Cfg.Tools immutable.
func (a *App) SetToolMode(m agent.ToolMode) error {
	if !m.Valid() {
		return fmt.Errorf("unknown tool mode %q (want default or plan)", string(m))
	}
	a.mu.Lock()
	if m == a.toolMode || (a.toolMode == "" && m == agent.ToolModeDefault) {
		a.mu.Unlock()
		return nil
	}
	a.toolMode = m
	a.pendingReminder = agent.ReminderFor(m)
	a.mu.Unlock()
	if a.Cfg != nil {
		a.Cfg.SetToolMode(m)
	}
	return nil
}

func (a *App) resetToolMode() {
	a.mu.Lock()
	a.toolMode = agent.ToolModeDefault
	a.pendingReminder = ""
	a.mu.Unlock()
	if a.Cfg != nil {
		a.Cfg.SetToolMode(agent.ToolModeDefault)
	}
}

func (a *App) sessionID() string {
	if a == nil || a.Store == nil {
		return ""
	}
	return a.Store.ID
}

func (a *App) turnContext(contrib string) llm.Message {
	parts := []string{fmt.Sprintf("[harness turn context]\nTool mode: %s.", a.ToolMode())}
	a.mu.RLock()
	reminder := a.pendingReminder
	a.mu.RUnlock()
	if reminder != "" {
		parts = append(parts, reminder)
	}
	if contrib != "" {
		parts = append(parts, contrib)
	}
	return llm.Message{Role: "user", Kind: "turn_context", Content: strings.Join(parts, "\n")}
}

func (a *App) fireSessionEvents(oldID, newID string) {
	ctx := context.Background()
	if reg := a.PluginRegistry(); reg != nil {
		reg.RunSessionStartHooks(ctx, newID)
		if oldID != "" && oldID != newID {
			reg.RunSessionSwitchHooks(ctx, newID, oldID)
		}
	}
	if a.Hooks != nil {
		if _, err := a.Hooks.Run(ctx, hooks.Payload{
			Event:     hooks.EventSessionStart,
			SessionID: newID,
			Workspace: a.Root,
		}); err != nil {
			fmt.Fprintf(os.Stderr, "warning: hook SessionStart: %v\n", err)
		}
	}
}

// activateSession installs store as the active session, resets per-session state,
// releases the previous store when distinct, and optionally fires lifecycle hooks.
func (a *App) activateSession(old, store *session.Store, history []llm.Message, resumedMsg string, fire bool) {
	oldID := ""
	if old != nil {
		oldID = old.ID
	}
	a.orphansMu.Lock()
	a.Store = store
	delete(a.retainedStores, store)
	a.orphansMu.Unlock()

	a.clearImageCache()
	a.hydrateImages(history)
	a.History = history
	a.PendingImages = nil
	a.PendingFiles = nil
	a.ResumedMessage = resumedMsg
	a.resetToolMode()
	if a.Cfg != nil {
		a.Cfg.Session = store
		a.Cfg.ResetSessionState()
		if a.Cfg.Client != nil {
			a.Cfg.Client.PromptCacheKey = store.ID
		}
		if a.Cfg.Exec != nil {
			a.Cfg.Exec.SetAudit(func(e tools.AuditEntry) { _ = store.Audit(e) })
			a.Cfg.Exec.OutputDir = store.OutputDir()
			a.Cfg.Exec.OutputID = store.OutputID()
			a.Cfg.Exec.SwitchSession(store.ID)
		}
	}
	if old != store {
		a.releasePreviousSession(old, store.ID)
	}
	if fire {
		a.fireSessionEvents(oldID, store.ID)
	}
}

// NewSession starts a fresh transcript while retaining stores with outstanding jobs.
func (a *App) NewSession() (*session.Store, error) {
	return a.newSession(true)
}

func (a *App) newSession(fire bool) (*session.Store, error) {
	store, err := session.Open("", session.OpenOptions{Workspace: a.Root})
	if err != nil {
		return nil, err
	}
	a.orphansMu.Lock()
	old := a.Store
	a.orphansMu.Unlock()
	a.activateSession(old, store, nil, "", fire)
	return store, nil
}

// LoadSession switches to an existing session: its history is loaded and the
// store is opened for appending.
func (a *App) LoadSession(id string) ([]llm.Message, error) {
	return a.loadSession(id, false)
}

func (a *App) loadSession(id string, rebind bool) ([]llm.Message, error) {
	if err := session.ValidateSessionID(id); err != nil {
		return nil, err
	}
	a.orphansMu.Lock()
	old := a.Store
	store := old
	reuse := old != nil && old.Owns(id)
	if !reuse {
		for retained := range a.retainedStores {
			if retained.Owns(id) {
				store, reuse = retained, true
				break
			}
		}
	}
	a.orphansMu.Unlock()
	if reuse {
		if err := store.CheckWorkspace(a.Root); err != nil {
			return nil, err
		}
	} else {
		var err error
		store, err = session.Open(id, session.OpenOptions{
			Workspace: a.Root, Existing: true, Rebind: rebind,
		})
		if os.IsNotExist(err) {
			return nil, fmt.Errorf("unknown session %q (see /sessions): %w", id, err)
		}
		if err != nil {
			return nil, err
		}
	}
	history, err := session.Load(store.ID)
	if err != nil {
		if !reuse {
			_ = store.Close()
		}
		return nil, err
	}
	resumedMsg := fmt.Sprintf("Resumed session %s (%d messages).", id, len(history))
	a.activateSession(old, store, history, resumedMsg, true)
	return history, nil
}

// RenameSession keeps the executor and plugin state under the transcript's id.
func (a *App) RenameSession(oldID, newID string) error {
	var err error
	a.orphansMu.Lock()
	current := a.Store != nil && a.Store.Owns(oldID)
	owner := a.Store
	if !current {
		owner = nil
		for retained := range a.retainedStores {
			if retained.Owns(oldID) {
				owner = retained
				break
			}
		}
	}
	a.orphansMu.Unlock()
	if owner != nil {
		oldID = owner.ID
		err = owner.Rename(newID)
	} else {
		err = session.RenameSession(oldID, newID)
	}
	if err != nil {
		return err
	}
	if a.Cfg != nil && a.Cfg.Exec != nil {
		a.Cfg.Exec.RenameSession(oldID, newID)
		if current {
			a.Cfg.Exec.OutputDir = a.Store.OutputDir()
		}
	}
	if current && a.Cfg != nil && a.Cfg.Client != nil {
		a.Cfg.Client.PromptCacheKey = newID
	}
	if reg := a.PluginRegistry(); reg != nil {
		reg.RunSessionRenameHooks(context.Background(), newID, oldID)
	}
	return nil
}
