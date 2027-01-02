package app

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"slices"
	"strings"
	"sync"
	"time"

	"nook/internal/agent"
	"nook/internal/approvalmode"
	"nook/internal/config"
	"nook/internal/guidance"
	"nook/internal/hooks"
	"nook/internal/llm"
	"nook/internal/lsp"
	"nook/internal/mcp"
	"nook/internal/memory"
	"nook/internal/plugins"
	"nook/internal/session"
	"nook/internal/skills"
	"nook/internal/subagents"
	"nook/internal/tools"
	"nook/internal/workspace"
)

// StartupInterruptContext handles Ctrl-C during CLI or TUI setup. The first
// interrupt restores normal signal handling before cancelling startup, so a
// second can terminate the process even if setup is blocked in synchronous I/O.
// The caller must stop the handler when setup returns normally as well.
func StartupInterruptContext() (context.Context, context.CancelFunc) {
	ctx, cancel := context.WithCancel(context.Background())
	interrupts := make(chan os.Signal, 1)
	signal.Notify(interrupts, os.Interrupt)
	stop := sync.OnceFunc(func() {
		signal.Stop(interrupts)
		cancel()
	})
	go func() {
		select {
		case <-interrupts:
			stop()
		case <-ctx.Done():
		}
	}()
	return ctx, stop
}

// Setup builds the client, session and agent config. The caller sets
// Cfg.OnEvent (the event renderer) before running anything.
func Setup(p Params) (*App, error) {
	return SetupContext(context.Background(), p)
}

type resolvedProvider struct {
	key     string
	name    string
	model   config.Model
	apiMode string
	baseURL string
	apiKey  string
	headers map[string]string
	mode    string
}

func resolveEndpointCredentials(provName string, prov config.Provider, mdl config.Model) (baseURL, apiKey string, headers map[string]string, err error) {
	baseURL = os.Getenv("OPENAI_BASE_URL")
	if baseURL == "" {
		baseURL = mdl.BaseURL
	}
	if baseURL == "" {
		return "", "", nil, fmt.Errorf("provider %q: baseUrl is required", provName)
	}
	apiKey, headers, err = prov.ResolveCredentials(mdl, baseURL, os.Getenv("OPENAI_BASE_URL") != "")
	if err != nil {
		return "", "", nil, fmt.Errorf("provider %q: %w", provName, err)
	}
	return baseURL, apiKey, headers, nil
}

func buildLLMClient(provName string, mdl config.Model, apiMode, baseURL, apiKey string, headers map[string]string, cfg *config.File, contextLimit int, sessionID string) *llm.Client {
	timeout, idle := clientTimeouts(mdl)
	retention, disableCache := resolvePromptCacheConfig(mdl, cfg)
	return &llm.Client{
		BaseURL:              baseURL,
		APIKey:               apiKey,
		Provider:             provName,
		Model:                mdl.ID,
		API:                  apiMode,
		MaxTokens:            resolveMaxTokens(mdl, cfg, contextLimit),
		SamplingParams:       mdl.SamplingParams,
		Headers:              headers,
		Effort:               mdl.Effort,
		Thinking:             mdl.Thinking,
		PromptCacheKey:       sessionID,
		PromptCacheRetention: retention,
		DisablePromptCache:   disableCache,
		Timeout:              timeout,
		IdleTimeout:          idle,
	}
}

func resolveProviderSettings(p Params, cfg *config.File) (resolvedProvider, error) {
	prov, ok := cfg.Select(p.Provider)
	if !ok {
		return resolvedProvider{}, fmt.Errorf("unknown provider %q (configured: %s)", p.Provider, strings.Join(cfg.ProviderNames(), ", "))
	}
	providerKey := cfg.SelectedName(p.Provider)
	provName := providerKey
	if provName == "" {
		provName = "default"
	}
	if !cfg.HasProviders() {
		global, _ := config.GlobalPath()
		return resolvedProvider{}, fmt.Errorf("no providers configured: add a provider to %s; project config requires a trusted workspace (--workspace-trust trust)", global)
	}
	modelID := p.Model
	if modelID == "" {
		modelID = os.Getenv("OPENAI_MODEL")
	}
	if modelID == "" && (p.Provider == "" || p.Provider == cfg.DefaultProvider) {
		modelID = cfg.DefaultModel
	}
	mdl, ok := prov.ResolveModel(modelID)
	if !ok {
		return resolvedProvider{}, fmt.Errorf("unknown model %q for provider %q (models: %s)", modelID, provName, modelIDs(prov))
	}
	if mdl.ID == "" {
		return resolvedProvider{}, fmt.Errorf("provider %q: no model configured (set \"model\" or add a \"models\" entry)", provName)
	}
	rawAPI := p.API
	if rawAPI == "" {
		rawAPI = os.Getenv("OPENAI_API_MODE")
	}
	if rawAPI == "" {
		rawAPI = mdl.API
	}
	if rawAPI == "" {
		return resolvedProvider{}, fmt.Errorf("provider %q: api is required (chat/openai-completions, responses/openai-responses, anthropic/anthropic-messages, or gemini/google-generative-ai)", provName)
	}
	apiMode, err := config.NormalizeAPI(rawAPI)
	if err != nil {
		return resolvedProvider{}, fmt.Errorf("invalid -api: %w", err)
	}
	baseURL, apiKey, headers, err := resolveEndpointCredentials(provName, prov, mdl)
	if err != nil {
		return resolvedProvider{}, err
	}
	mode := p.Mode
	if mode == "" {
		mode = cfg.Mode
	}
	if mode == "" {
		mode = approvalmode.Suggest
	}
	if err := approvalmode.Validate(mode); err != nil {
		return resolvedProvider{}, err
	}
	return resolvedProvider{
		key: providerKey, name: provName, model: mdl, apiMode: apiMode,
		baseURL: baseURL, apiKey: apiKey, headers: headers, mode: mode,
	}, nil
}

func configureExecutor(a *App, p Params, cfg *config.File, identity workspace.Identity, trusted bool, mdl config.Model, store *session.Store, pluginReg *plugins.Registry, memStore *memory.Store, wantSandbox bool, sandboxBin string) (*tools.Executor, error) {
	absRoot := identity.Path
	hookRunner, err := hooks.NewRunner(absRoot, cfg.Hooks)
	if err != nil {
		return nil, fmt.Errorf("compile hooks: %w", err)
	}
	a.Hooks = hookRunner
	undoStack := &tools.UndoStack{}
	a.Undo = undoStack
	executor := &tools.Executor{
		Root: absRoot, UntrustedWorkspace: !trusted,
		ImageInput: slices.Contains(mdl.Input, "image"),
		Plugins:    pluginReg, Hooks: hookRunner, Memory: memStore,
		WebSearchConfig: cfg.WebSearch, Undo: undoStack,
		BashEnv: cfg.BashEnv, OutputDir: store.OutputDir(), OutputID: store.OutputID(),
	}
	if trusted {
		executor.Guidance = guidance.ForWorkspace(identity)
	}
	executor.SwitchSession(store.ID)
	if p.BashTimeoutSeconds > 0 && int64(p.BashTimeoutSeconds) <= maxDurationSeconds {
		executor.BashTimeout = time.Duration(p.BashTimeoutSeconds) * time.Second
	} else if secs, ok := parsePositiveEnvInt("OPENAI_BASH_TIMEOUT_SECONDS"); ok && int64(secs) <= maxDurationSeconds {
		executor.BashTimeout = time.Duration(secs) * time.Second
	} else if cfg.BashTimeoutSeconds != nil && *cfg.BashTimeoutSeconds > 0 && int64(*cfg.BashTimeoutSeconds) <= maxDurationSeconds {
		executor.BashTimeout = time.Duration(*cfg.BashTimeoutSeconds) * time.Second
	}
	if cfg.BashOutputInlineMaxBytes != nil && *cfg.BashOutputInlineMaxBytes > 0 {
		executor.BashOutputInlineMaxBytes = *cfg.BashOutputInlineMaxBytes
	}
	if cfg.BashOutputHeadLines != nil && *cfg.BashOutputHeadLines > 0 {
		executor.BashOutputHeadLines = *cfg.BashOutputHeadLines
	}
	if cfg.BashOutputTailLines != nil && *cfg.BashOutputTailLines > 0 {
		executor.BashOutputTailLines = *cfg.BashOutputTailLines
	}
	executor.SetAudit(func(e tools.AuditEntry) { _ = store.Audit(e) })

	bgThreshold := resolveSecondsSetting(p.BackgroundThresholdSeconds, true, "OPENAI_BG_THRESHOLD_SECONDS", cfg.BgThresholdSeconds, tools.DefaultBackgroundThreshold, 0)
	if p.DisableBackground {
		bgThreshold = 0
	}
	executor.BackgroundThreshold = bgThreshold
	executor.BackgroundMaxLifetime = resolveSecondsSetting(p.BackgroundMaxLifetimeSeconds, false, "OPENAI_BACKGROUND_MAX_LIFETIME_SECONDS", cfg.BackgroundMaxLifetimeSeconds, 0, -1)

	if wantSandbox {
		executor.Sandbox = true
		executor.BwrapPath = sandboxBin
	}
	if trusted {
		a.LSP = lsp.NewManager(absRoot, cfg.LSPServers)
		executor.LSP = a.LSP
	}
	return executor, nil
}

// SetupContext uses the caller's context for plugin discovery and MCP startup.
// Cancelling or failing startup closes all opened resources (LSP, MCP, jobs, store).
func SetupContext(ctx context.Context, p Params) (*App, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if p.RebindSession && p.Resume == "" {
		return nil, fmt.Errorf("--rebind-session requires --resume")
	}
	identity, err := workspace.Identify(p.Root)
	if err != nil {
		return nil, err
	}
	absRoot := identity.Path
	if p.WorkspaceTrust != "" {
		if err := workspace.Decide(identity, p.WorkspaceTrust); err != nil {
			return nil, err
		}
	}
	trusted, err := workspace.Trusted(identity)
	if err != nil {
		return nil, err
	}

	var cfg *config.File
	if p.ConfigPath != "" {
		cfg, err = config.LoadExplicit(p.ConfigPath)
	} else {
		cfg, err = config.LoadForTrust(absRoot, trusted)
	}
	if err != nil {
		return nil, err
	}
	rp, err := resolveProviderSettings(p, cfg)
	if err != nil {
		return nil, err
	}

	id := p.SessionID
	if p.Resume != "" {
		id = p.Resume
	}
	a := &App{Root: absRoot, WorkspaceTrusted: trusted}
	store, err := session.Open(id, session.OpenOptions{
		Workspace: absRoot, Rebind: p.RebindSession, Existing: p.Resume != "",
	})
	if err != nil {
		if p.Resume != "" {
			return nil, fmt.Errorf("cannot resume session %q: %w", p.Resume, err)
		}
		return nil, err
	}
	setupComplete := false
	defer func() {
		if !setupComplete {
			_ = a.Close()
			if a.Store != nil {
				_ = a.Store.Close()
			}
		}
	}()
	a.Store = store
	if p.Resume != "" {
		history, err := session.Load(store.ID)
		if err != nil {
			return nil, err
		}
		a.History = history
		a.ResumedMessage = fmt.Sprintf("Resumed session %s (%d messages).", p.Resume, len(history))
	}

	// Run independent cold-start I/O tasks concurrently with deterministic result assembly.
	disabled := []string{}
	if cfg.Plugins != nil {
		disabled = cfg.Plugins.Disabled
	}
	wantMemoryIdx := !agent.IsToolDisabled(tools.MemoryTool, cfg.DisabledTools)
	wantSandbox := resolveBoolSetting(p.Sandbox, "NOOK_SANDBOX", cfg.Sandbox)
	wantMCP := len(cfg.MCPServers) > 0

	var (
		skillList  []skills.Skill
		memStore   *memory.Store
		memIdx     string
		pluginReg  *plugins.Registry
		pluginErrs []error
		sandboxBin string
		sandboxErr error
		mcpMgr     *mcp.Manager
		wg         sync.WaitGroup
	)
	wg.Add(3)
	go func() {
		defer wg.Done()
		skillList = skills.DiscoverForTrust(absRoot, trusted)
	}()
	go func() {
		defer wg.Done()
		memStore = memory.Open(absRoot)
		if wantMemoryIdx {
			memIdx = memStore.PromptIndexForTrust(4096, trusted)
		}
	}()
	go func() {
		defer wg.Done()
		pluginReg, pluginErrs = plugins.Discover(ctx, absRoot, disabled, trusted)
	}()
	if wantSandbox {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sandboxBin, sandboxErr = tools.LocateAndProbeSandbox()
		}()
	}
	if wantMCP {
		lazyMount := true
		if cfg.MCPLazyMount != nil {
			lazyMount = *cfg.MCPLazyMount
		}
		idleTimeout := mcp.DefaultIdleTimeout
		if cfg.MCPIdleMinutes != nil {
			idleTimeout = time.Duration(*cfg.MCPIdleMinutes) * time.Minute
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			mcpMgr = mcp.ConnectWithOptions(ctx, cfg.MCPServers, absRoot, mcp.Options{
				LazyMount:   lazyMount,
				IdleTimeout: idleTimeout,
			})
		}()
	}
	wg.Wait()

	// Attach MCP immediately so defer a.Close() shuts down started servers on any failure below.
	a.MCP = mcpMgr
	a.Skills = skillList
	a.Memory = memStore
	a.Plugins = pluginReg

	for _, perr := range pluginErrs {
		fmt.Fprintf(os.Stderr, "warning: plugin: %v\n", perr)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if sandboxErr != nil {
		return nil, sandboxErr
	}

	system := agent.SystemPrompt
	if cfg.DisableSkillListing == nil || !*cfg.DisableSkillListing {
		system += skills.Listing(skillList)
	}
	agentTypes, agentTypeErrs := subagents.DiscoverForTrust(absRoot, trusted)
	for _, err := range agentTypeErrs {
		fmt.Fprintf(os.Stderr, "warning: %v\n", err)
	}
	if agent.IsToolDisabled(tools.DelegateTool, cfg.DisabledTools) {
		agentTypes = nil
	}
	system += subagents.Listing(agentTypes)
	if memIdx != "" {
		system += "\n\n" + memIdx
	}

	pluginReg.ModeSetter = func(name string) error { return a.SetToolMode(agent.ToolMode(name)) }
	pluginReg.ModeGetter = func() string { return string(a.ToolMode()) }
	pluginReg.SessionGetter = a.sessionID

	executor, err := configureExecutor(a, p, cfg, identity, trusted, rp.model, store, pluginReg, memStore, wantSandbox, sandboxBin)
	if err != nil {
		return nil, err
	}

	var mcpTools []llm.ToolDef
	if mcpMgr != nil {
		for _, merr := range mcpMgr.Errors() {
			fmt.Fprintf(os.Stderr, "warning: %v\n", merr)
		}
		executor.MCP = mcpMgr
		mcpTools = mcpMgr.ToolDefs()
	}

	a.Model = rp.model
	a.Config = cfg
	a.Provider = rp.name
	a.toolMode = agent.ToolModeDefault
	a.allTools = append(append(agent.ToolDefs(), pluginReg.ToolDefs()...), mcpTools...)
	if !trusted {
		a.allTools = slices.DeleteFunc(a.allTools, func(d llm.ToolDef) bool {
			return d.Function.Name == tools.GuidanceTool || d.Function.Name == tools.GitStatusTool || d.Function.Name == tools.LSPTool
		})
	}
	if cfg.WebSearch == nil && os.Getenv("BRAVE_API_KEY") == "" && os.Getenv("TAVILY_API_KEY") == "" && os.Getenv("SEARXNG_URL") == "" {
		a.allTools = slices.DeleteFunc(a.allTools, func(d llm.ToolDef) bool {
			return d.Function.Name == tools.WebSearchTool
		})
	}
	if len(cfg.DisabledTools) > 0 {
		a.allTools = agent.FilterDisabledTools(a.allTools, cfg.DisabledTools)
	}
	deferTools := len(mcpTools) > 0
	if cfg.DeferredTools != nil {
		deferTools = *cfg.DeferredTools
	}
	a.baseSystem = system
	var deferredTools []llm.ToolDef
	if deferTools {
		a.allTools, deferredTools = agent.PartitionDeferredToolsWithCore(a.allTools, cfg.CoreTools, cfg.EagerTools)
		system += agent.BuildDeferredDirectory(deferredTools)
	}
	if p.Team {
		a.teamMode.Store(true)
		a.allTools = append(a.allTools, tools.TeamToolDefs()...)
	}
	a.contextLimitOverride = p.ContextLimit
	contextLimit := resolveContextLimit(p.ContextLimit, rp.model, cfg)
	a.ContextLimit = contextLimit
	a.Cfg = &agent.Config{
		Client:                buildLLMClient(rp.name, rp.model, rp.apiMode, rp.baseURL, rp.apiKey, rp.headers, cfg, contextLimit, a.sessionID()),
		ProviderName:          rp.key,
		ConfigPath:            p.ConfigPath,
		Exec:                  executor,
		Tools:                 a.allTools,
		DeferredTools:         deferredTools,
		ToolMode:              agent.ToolModeDefault,
		System:                system,
		TraceRequests:         true,
		Mode:                  rp.mode,
		MaxSteps:              resolveMaxSteps(p.MaxSteps, cfg.MaxSteps),
		MaxFailedFixAttempts:  resolveMaxFailedFixAttempts(cfg.MaxFailedFixAttempts),
		MaxLLMAttempts:        resolveMaxLLMAttempts(cfg.MaxLLMAttempts),
		EmptyReplyRetries:     cfg.EmptyReplyRetries,
		MaxBackgroundSubtasks: resolveMaxBackgroundSubtasks(cfg.MaxBackgroundSubtasks),
		SubtaskMaxSteps:       resolveSubtaskMaxSteps(cfg.SubtaskMaxSteps),
		SubtaskTimeout:        resolveSubtaskTimeout(cfg.SubtaskTimeoutSeconds),
		SubagentTypes:         agentTypes,
		Session:               store,
		Verification:          cfg.Verification,
		DenyInsteadOfPrompt:   resolveBoolSetting(p.DenyInsteadOfPrompt, "OPENAI_DENY_INSTEAD_OF_PROMPT", cfg.DenyInsteadOfPrompt),
		Headless:              p.Headless,
		ContextLimit:          contextLimit,
	}
	a.TUITheme = os.Getenv("NOOK_TUI_THEME")
	if a.TUITheme == "" {
		a.TUITheme = cfg.TUITheme
	}

	a.hydrateImages(a.History)
	for _, imgPath := range p.Images {
		if _, err := a.AttachImage(imgPath); err != nil {
			return nil, fmt.Errorf("-image %s: %w", imgPath, err)
		}
	}
	for _, path := range p.Files {
		if _, err := a.AttachFile(path); err != nil {
			return nil, fmt.Errorf("-attach %q: %w", path, err)
		}
	}
	if err := ctx.Err(); err != nil {
		setupComplete = true
		return nil, errors.Join(err, a.Close())
	}
	setupComplete = true
	if a.Hooks != nil {
		if _, err := a.Hooks.Run(ctx, hooks.Payload{
			Event: hooks.EventSessionStart, SessionID: store.ID, Workspace: absRoot,
		}); err != nil {
			fmt.Fprintf(os.Stderr, "warning: hook SessionStart: %v\n", err)
		}
	}
	return a, nil
}
