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
	PendingImages    []llm.Image
	PendingFiles     []llm.TextAttachment
	PendingDocuments []llm.DocumentAttachment
	pendingMu        sync.Mutex
	// pendingGeneration changes whenever an attach path commits or a queue
	// clear runs. Attach operations load/check outside pendingMu against a
	// snapshot, then commit only if the generation is still current.
	pendingGeneration uint64
	// Plugins is the loaded plugin registry (nil = none loaded).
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
	names := make([]string, 0, len(a.Config.Providers))
	if a.Provider != "" {
		names = append(names, a.Provider)
	}
	for _, n := range a.Config.ProviderNames() {
		if n != a.Provider {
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
	if provider == "" {
		provider = a.Provider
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
	apiMode := ""
	if a.Cfg.Client != nil {
		apiMode = a.Cfg.Client.API
	}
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
	if pendingImages := len(a.PendingImagesSnapshot()); !imageInput && pendingImages > 0 {
		return "", "", "", fmt.Errorf("cannot switch to text-only model %q while %d image(s) are pending", mdl.ID, pendingImages)
	}
	if check != nil {
		if err := check(mdl); err != nil {
			return "", "", "", err
		}
	}
	contextLimit := resolveContextLimit(a.contextLimitOverride, mdl, cfg)
	// Build the target client before vetting pending attachments so the
	// precheck uses the target model's output reservation; it is only
	// installed after every check passes.
	targetClient := buildLLMClient(provName, mdl, apiMode, baseURL, apiKey, headers, cfg, contextLimit, a.sessionID())
	// Pending documents were vetted against the old window; switching to a
	// smaller one must not wedge every later turn on the budget check. (Files
	// and images keep the historical switch-then-recheck-at-turn behaviour;
	// documents are the queue that could grow to 512 KiB of prompt text.)
	if pending := a.snapshotPendingAttachments(); len(pending.documents) > 0 {
		if err := a.checkAttachmentContextWithLimit(llm.Message{
			Role: "user", Kind: "task",
			Images: pending.images, Files: pending.files, Documents: pending.documents,
		}, contextLimit, targetClient.OutputTokenLimit()); err != nil {
			return "", "", "", fmt.Errorf("cannot switch to model %q: %w (clear pending attachments first)", mdl.ID, err)
		}
	}
	a.Cfg.Client = targetClient
	if a.Cfg.Exec != nil {
		a.Cfg.Exec.ImageInput = imageInput
	}
	a.Model = mdl
	a.Provider = provName
	a.ContextLimit = contextLimit
	a.Cfg.ContextLimit = contextLimit
	a.Cfg.ResetPromptTokenState()
	if _, ok := cfg.Providers[provName]; ok {
		a.Cfg.ProviderName = provName
	} else {
		a.Cfg.ProviderName = ""
	}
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
	a.contextLimitOverride = n
	contextLimit := resolveContextLimit(n, a.Model, a.Config)
	prev := a.ContextLimit
	a.ContextLimit = contextLimit
	a.Cfg.ContextLimit = contextLimit
	if a.Cfg.Client != nil {
		a.Cfg.Client.MaxTokens = resolveMaxTokens(a.Model, a.Config, contextLimit)
	}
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
	if a == nil || a.toolMode == "" {
		return agent.ToolModeDefault
	}
	return a.toolMode
}

// TeamMode reports whether opt-in team coordination tools are currently loaded.
func (a *App) TeamMode() bool {
	return a != nil && a.teamMode.Load()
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
	if a == nil || a.teamMode.Load() == enabled {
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
		a.Cfg.Tools = a.allTools
	}
}

// SetToolMode switches the loop's tool policy between turns while keeping Cfg.Tools immutable.
func (a *App) SetToolMode(m agent.ToolMode) error {
	if !m.Valid() {
		return fmt.Errorf("unknown tool mode %q (want default or plan)", string(m))
	}
	if m == a.ToolMode() {
		return nil
	}
	a.toolMode = m
	if a.Cfg != nil {
		a.Cfg.SetToolMode(m)
	}
	a.pendingReminder = agent.ReminderFor(m)
	return nil
}

func (a *App) resetToolMode() {
	a.toolMode = agent.ToolModeDefault
	a.pendingReminder = ""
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
	if a.pendingReminder != "" {
		parts = append(parts, a.pendingReminder)
	}
	if contrib != "" {
		parts = append(parts, contrib)
	}
	return llm.Message{Role: "user", Kind: "turn_context", Content: strings.Join(parts, "\n")}
}

func (a *App) fireSessionEvents(oldID, newID string) {
	ctx := context.Background()
	if a.Plugins != nil {
		a.Plugins.RunSessionStartHooks(ctx, newID)
		if oldID != "" && oldID != newID {
			a.Plugins.RunSessionSwitchHooks(ctx, newID, oldID)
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
	a.clearPendingAttachments()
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
	if a.Plugins != nil {
		a.Plugins.RunSessionRenameHooks(context.Background(), newID, oldID)
	}
	return nil
}
