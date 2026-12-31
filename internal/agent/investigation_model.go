package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"time"

	"nook/internal/config"
	"nook/internal/endpoint"
	"nook/internal/llm"
	"nook/internal/plugins"
	"nook/internal/session"
	"nook/internal/textutil"
	"nook/internal/tools"
)

const (
	reasonModelUnavailable = "model_unavailable"
	// inheritModel asks for the parent model explicitly.
	inheritModel = "inherit"
)

// investigationChoice is the model selected for one investigation.
// inherit uses the active parent client without copying it.
type investigationChoice struct {
	inherit                         bool
	client                          *llm.Client
	contextLimit                    int
	imageInput                      bool
	provider, model, reason, detail string
}

// resolveInvestigation picks the child model. requested is a model named by the
// caller or agent definition; empty falls back to the provider's
// investigationModel, and inheritModel keeps the parent model.
func (c *Config) resolveInvestigation(requested string) (investigationChoice, error) {
	inherit := investigationChoice{inherit: true}
	requested = strings.TrimSpace(requested)
	if requested == inheritModel {
		return inherit, nil
	}
	if c == nil || c.Client == nil || c.Exec == nil || c.ProviderName == "" {
		if requested != "" {
			return investigationChoice{
				model: requested, reason: reasonModelUnavailable,
				detail: fmt.Sprintf("model %q cannot be selected without a configured provider", requested),
			}, nil
		}
		return inherit, nil
	}
	var cfg *config.File
	var err error
	if c.ConfigPath != "" {
		cfg, err = config.LoadExplicit(c.ConfigPath)
	} else {
		cfg, err = config.LoadForTrust(c.Exec.Root, !c.Exec.UntrustedWorkspace)
	}
	if err != nil {
		return investigationChoice{}, err
	}
	prov, ok := cfg.Select(c.ProviderName)
	provName := cfg.SelectedName(c.ProviderName)
	if provName == "" {
		provName = c.ProviderName
	}
	if !ok {
		return investigationChoice{
			provider: provName,
			reason:   reasonModelUnavailable,
			detail:   fmt.Sprintf("provider %q is not in the effective configuration", provName),
		}, nil
	}
	id := requested
	if id == "" {
		id = prov.InvestigationModel
	}
	if id == "" {
		return inherit, nil
	}
	if !prov.ConfiguredModel(id) {
		return investigationChoice{
			provider: provName, model: id, reason: reasonModelUnavailable,
			detail: fmt.Sprintf("model %q is not configured on provider %q; configured: %s", id, provName, strings.Join(configuredModels(prov), ", ")),
		}, nil
	}
	mdl, found := prov.ResolveModel(id)
	if !found || mdl.ID == "" {
		return investigationChoice{
			provider: provName, model: id, reason: reasonModelUnavailable,
			detail: fmt.Sprintf("model %q is not configured on provider %q", id, provName),
		}, nil
	}
	explicit := os.Getenv("OPENAI_BASE_URL") != ""
	baseURL := mdl.BaseURL
	if explicit {
		baseURL = os.Getenv("OPENAI_BASE_URL")
	}
	if endpoint.Key(baseURL) == "" || endpoint.Key(baseURL) != endpoint.Key(c.Client.BaseURL) {
		return investigationChoice{
			provider: provName, model: mdl.ID, reason: reasonModelUnavailable,
			detail: fmt.Sprintf("model %q on provider %q does not use the parent's endpoint", mdl.ID, provName),
		}, nil
	}
	apiKey, headers, err := prov.ResolveCredentials(mdl, baseURL, explicit)
	if err != nil {
		return investigationChoice{
			provider: provName, model: mdl.ID, reason: reasonModelUnavailable,
			detail: fmt.Sprintf("model %q on provider %q: %s", mdl.ID, provName, err.Error()),
		}, nil
	}
	api, err := config.NormalizeAPI(mdl.API)
	if err != nil {
		return investigationChoice{
			provider: provName, model: mdl.ID, reason: reasonModelUnavailable,
			detail: fmt.Sprintf("model %q on provider %q: %s", mdl.ID, provName, err.Error()),
		}, nil
	}
	contextLimit := contextLimit(mdl, cfg)
	maxTokens := ClampOutputLimit(outputLimit(mdl, cfg), contextLimit)
	timeout, idle := modelTimeouts(mdl)
	promptCacheRetention, disablePromptCache := resolveInvestigationPromptCache(mdl, cfg)
	client := &llm.Client{
		BaseURL: baseURL, APIKey: apiKey, Provider: provName, Model: mdl.ID, API: api,
		MaxTokens: maxTokens, SamplingParams: cloneParams(mdl.SamplingParams), Headers: headers,
		Effort: mdl.Effort, Thinking: mdl.Thinking, PromptCacheKey: c.Client.PromptCacheKey,
		PromptCacheRetention: promptCacheRetention, DisablePromptCache: disablePromptCache,
		Timeout: timeout, IdleTimeout: idle,
	}
	if c.Client.HTTP != nil {
		copied := *c.Client.HTTP
		client.HTTP = &copied
	}
	return investigationChoice{
		client: client, contextLimit: contextLimit,
		imageInput: slices.Contains(mdl.Input, "image"), provider: provName, model: mdl.ID,
	}, nil
}

// configuredModels lists the model IDs a child may use on this provider.
func configuredModels(p config.Provider) []string {
	var ids []string
	if p.Model != "" {
		ids = append(ids, p.Model)
	}
	for _, m := range p.Models {
		if !slices.Contains(ids, m.ID) {
			ids = append(ids, m.ID)
		}
	}
	return ids
}

func outputLimit(mdl config.Model, cfg *config.File) int {
	requested := 0
	if v := os.Getenv("ANTHROPIC_MAX_TOKENS"); v != "" {
		fmt.Sscanf(v, "%d", &requested)
	} else if cfg != nil && cfg.AnthropicMaxTokens != nil {
		requested = *cfg.AnthropicMaxTokens
	}
	return ceiling(requested, declaredInt(mdl.MaxTokens), config.DefaultMaxTokens)
}

func contextLimit(mdl config.Model, cfg *config.File) int {
	requested := 0
	if v := os.Getenv("OPENAI_CONTEXT_LIMIT"); v != "" {
		fmt.Sscanf(v, "%d", &requested)
	}
	// A present but non-positive environment value does not hide the
	// configured window. The model declaration is applied afterwards
	// as a ceiling.
	if requested <= 0 && cfg != nil && cfg.ContextLimit != nil {
		requested = *cfg.ContextLimit
	}
	return ceiling(requested, declaredInt(mdl.ContextWindow), config.DefaultContextWindow)
}

func declaredInt(v *int) int {
	if v == nil || *v <= 0 {
		return 0
	}
	return *v
}

// ceiling keeps a declared model limit from being raised by process
// environment or global config. A smaller request still applies.
func ceiling(requested, declared, fallback int) int {
	limit := requested
	if limit <= 0 {
		limit = declared
	}
	if limit <= 0 {
		limit = fallback
	}
	if declared > 0 && limit > declared {
		return declared
	}
	return limit
}

func modelTimeouts(mdl config.Model) (timeout, idle time.Duration) {
	if mdl.TimeoutSeconds != nil {
		timeout = time.Duration(*mdl.TimeoutSeconds) * time.Second
	}
	if mdl.IdleTimeoutSeconds != nil {
		idle = time.Duration(*mdl.IdleTimeoutSeconds) * time.Second
	}
	return timeout, idle
}

func cloneParams(in map[string]any) map[string]any {
	if len(in) == 0 {
		return nil
	}
	out := make(map[string]any, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}

func resolveInvestigationPromptCache(mdl config.Model, cfg *config.File) (retention string, disable bool) {
	retention = mdl.PromptCacheRetention
	if strings.TrimSpace(retention) == "" && cfg != nil {
		retention = cfg.PromptCacheRetention
	}
	if norm, err := config.NormalizePromptCacheRetention(retention); err == nil {
		retention = norm
	}
	if mdl.DisablePromptCache != nil {
		disable = *mdl.DisablePromptCache
	} else if cfg != nil && cfg.DisablePromptCache != nil {
		disable = *cfg.DisablePromptCache
	}
	return retention, disable
}

func applyInvestigation(s *investigationSpec, parent *Config, choice investigationChoice) *Config {
	if choice.inherit || s == nil {
		return parent
	}
	parentKey := ""
	if parent != nil && parent.Client != nil {
		parentKey = parent.Client.PromptCacheKey
	}
	s.Client = choice.client.CloneWithCacheKey(subtaskCacheKey(parentKey, s.TranscriptID))
	if parent != nil && parent.Client != nil {
		s.Reviewer = parent.Client.CloneWithCacheKey(approvalReviewCacheKey(parentKey))
	} else {
		s.Reviewer = nil
	}
	s.SelectedModel = true
	s.ContextLimit = choice.contextLimit
	s.ImageInput = choice.imageInput
	s.HTTPTimeout = nil
	if s.Client != nil && s.Client.HTTP != nil {
		timeout := s.Client.HTTP.Timeout
		s.HTTPTimeout = &timeout
	}
	s.ReviewTimeout = nil
	if parent != nil && parent.Client != nil && parent.Client.HTTP != nil {
		timeout := parent.Client.HTTP.Timeout
		s.ReviewTimeout = &timeout
	}
	return &Config{Client: s.Client}
}

func (c *Config) finishUnavailable(ctx context.Context, store *session.Store, inv llm.ToolInvocation, argsJSON string, choice investigationChoice, resolveErr error) (tools.ToolResult, error, error) {
	reason, detail := choice.reason, choice.detail
	if resolveErr != nil {
		reason, detail = "error", resolveErr.Error()
	}
	detail = strings.ToValidUTF8(detail, "\uFFFD")
	if c.Exec != nil && c.Exec.Plugins != nil {
		hookErr := errors.New(reason)
		if detail != "" {
			hookErr = errors.New(detail)
		}
		detail = strings.ToValidUTF8(c.Exec.Plugins.RunToolResultHooks(ctx, tools.DelegateTool, argsJSON, detail, hookErr), "\uFFFD")
	}
	report := session.SubtaskResult{
		Status: "failed", Reason: reason, Provider: choice.provider, Model: choice.model,
		Result: textutil.Prefix(detail, session.MaxSubtaskResultBytes),
	}
	report.Truncated = len(report.Result) < len(detail)
	res, stop, toolErr := c.settleInvestigation(store, inv, report)
	return res, stop, toolErr
}

func (c *Config) settleInvestigation(store *session.Store, inv llm.ToolInvocation, report session.SubtaskResult) (tools.ToolResult, error, error) {
	if err := c.Session.RecordSubtaskStart(inv, store.Path); err != nil {
		err = fmt.Errorf("save subtask reference: %w", err)
		return tools.ToolResult{}, errors.Join(err, store.Close()), err
	}
	report.InvocationID, report.Transcript = inv.ID, store.Path
	finalErr := store.FinalizeSubtask(report)
	closeErr := store.Close()
	if finalErr != nil || closeErr != nil {
		stop := errors.Join(finalErr, closeErr)
		c.noteStorageErr(stop)
		return tools.ToolResult{OutputFile: store.Path}, stop, stop
	}
	return tools.ToolResult{Text: report.Text(), OutputFile: report.Transcript, Truncated: report.Truncated}, nil, nil
}

func (c *Config) selectedModelRejection(err error) bool {
	return c != nil && c.selectedModel && modelRejected(err)
}

func modelRejected(err error) bool {
	var api *llm.APIError
	if errors.As(err, &api) {
		return structuredModelRejection(api.Body)
	}
	var stream *llm.StreamError
	if errors.As(err, &stream) {
		if modelRejectionCode(stream.Code) || modelRejectionCode(stream.Type) || strings.EqualFold(strings.TrimSpace(stream.Param), "model") {
			return true
		}
		if strings.TrimSpace(stream.Param) != "" {
			return false
		}
		return messageNamesModel(stream.Message)
	}
	return false
}

func modelRejectionCode(code string) bool {
	switch strings.ToLower(strings.Trim(code, "\" ")) {
	case "model_not_found", "unsupported_model", "model_not_available", "invalid_model", "model_not_supported":
		return true
	default:
		return false
	}
}

func messageNamesModel(message string) bool {
	message = strings.ToLower(strings.TrimSpace(message))
	if strings.HasPrefix(message, "model:") {
		return true
	}
	for _, phrase := range []string{
		"unknown model", "unsupported model", "model not found", "invalid model", "no such model",
		"model_not_found", "unsupported_model",
	} {
		if strings.Contains(message, phrase) {
			return true
		}
	}
	return false
}

// structuredModelRejection accepts a provider payload only when a field
// identifies the model. A generic not_found_error or a numeric 400 does not.
func structuredModelRejection(body string) bool {
	body = strings.TrimSpace(body)
	if body == "" || (body[0] != '{' && body[0] != '[') {
		return false
	}
	var payload any
	if json.Unmarshal([]byte(body), &payload) != nil {
		return false
	}
	return walkModelRejection(payload)
}

type modelSignals struct {
	code, paramModel, paramOther, message bool
}

func (s modelSignals) rejected() bool {
	if s.code || s.paramModel {
		return true
	}
	return s.message && !s.paramOther
}

func walkModelRejection(v any) bool {
	var signals modelSignals
	collectModelSignals(v, &signals)
	return signals.rejected()
}

func collectModelSignals(v any, signals *modelSignals) {
	switch n := v.(type) {
	case map[string]any:
		for key, child := range n {
			if text, ok := child.(string); ok {
				switch strings.ToLower(key) {
				case "code", "type":
					signals.code = signals.code || modelRejectionCode(text)
				case "param", "parameter":
					if strings.EqualFold(strings.TrimSpace(text), "model") {
						signals.paramModel = true
					} else if strings.TrimSpace(text) != "" {
						signals.paramOther = true
					}
				case "message":
					signals.message = signals.message || messageNamesModel(text)
				}
			}
			collectModelSignals(child, signals)
		}
	case []any:
		for _, child := range n {
			collectModelSignals(child, signals)
		}
	}
}

// investigationPluginHooks returns the plugin hooks a child process can run.
func (c *Config) investigationPluginHooks() (plugins.InvestigationHooks, error) {
	if c.Exec == nil || c.Exec.Plugins == nil {
		return plugins.InvestigationHooks{}, nil
	}
	reg, ok := c.Exec.Plugins.(*plugins.Registry)
	if !ok {
		return plugins.InvestigationHooks{}, errors.New("cannot isolate the configured in-process plugin runner")
	}
	hooks, err := reg.InvestigationHooks()
	if err != nil {
		return plugins.InvestigationHooks{}, err
	}
	if c.Exec.UntrustedWorkspace && len(hooks.Programs) != 0 {
		return plugins.InvestigationHooks{}, errors.New("cannot activate workspace plugins in an untrusted investigation")
	}
	return hooks, nil
}
