package config

import (
	"fmt"
	"net/url"
	"slices"
	"sort"
	"strings"

	"nook/internal/approvalmode"
	"nook/internal/hooks"
)

type intBound struct {
	name  string
	val   *int
	min   int64
	max   int64 // 0 means no upper bound
	extra string
}

func validateIntBounds(prefix string, bounds []intBound) error {
	for _, b := range bounds {
		if b.val == nil {
			continue
		}
		v := int64(*b.val)
		if b.max > 0 {
			if v < b.min || v > b.max {
				return fmt.Errorf("%s%s must be between %d and %d%s", prefix, b.name, b.min, b.max, b.extra)
			}
		} else if v < b.min {
			if b.min == 1 && b.extra == "" && b.name != "maxFailedFixAttempts" {
				return fmt.Errorf("%s%s must be > 0", prefix, b.name)
			}
			return fmt.Errorf("%s%s must be >= %d%s", prefix, b.name, b.min, b.extra)
		}
	}
	return nil
}

func validateHTTPURL(raw string) bool {
	u, err := url.Parse(raw)
	return err == nil && (u.Scheme == "http" || u.Scheme == "https") && u.Hostname() != ""
}

func hasControlChars(s string) bool {
	for _, r := range s {
		if r < 0x20 || r == 0x7f {
			return true
		}
	}
	return false
}

// validPluginName reports whether a plugin name uses the plugin name
// pattern: lowercase letters, digits and underscores, starting with
// a letter (^[a-z][a-z0-9_]*$). Matches plugins.validToolName.
func validPluginName(name string) bool {
	if len(name) == 0 {
		return false
	}
	c0 := name[0]
	if c0 < 'a' || c0 > 'z' {
		return false
	}
	for i := 1; i < len(name); i++ {
		c := name[i]
		if (c < 'a' || c > 'z') && (c < '0' || c > '9') && c != '_' {
			return false
		}
	}
	return true
}

func validEnvName(name string) bool {
	if len(name) == 0 {
		return false
	}
	for i := 0; i < len(name); i++ {
		c := name[i]
		ok := c == '_' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (i > 0 && c >= '0' && c <= '9')
		if !ok {
			return false
		}
	}
	return true
}

// Validate checks the values a file may carry. Unknown fields are
// already rejected at decode time. Presence (a provider must define
// a baseUrl and an api, a model must be resolvable) is checked by
// the caller after flag/env overrides, not here.
func Validate(f *File) error {
	if f == nil {
		return nil
	}
	if f.DefaultProvider != "" {
		if _, ok := f.Providers[f.DefaultProvider]; !ok {
			return fmt.Errorf("defaultProvider %q is not defined in providers (%s)", f.DefaultProvider, strings.Join(f.ProviderNames(), ", "))
		}
	}
	if f.DefaultModel != "" {
		if len(f.Providers) > 1 && f.DefaultProvider == "" {
			return fmt.Errorf("defaultModel %q requires defaultProvider when multiple providers are configured (%s)", f.DefaultModel, strings.Join(f.ProviderNames(), ", "))
		}
		prov, ok := f.Select(f.DefaultProvider)
		if !ok {
			return fmt.Errorf("defaultModel %q: default provider %q is not defined", f.DefaultModel, f.DefaultProvider)
		}
		if len(prov.Models) > 0 && !prov.hasModel(f.DefaultModel) {
			return fmt.Errorf("defaultModel %q is not a model of provider %q", f.DefaultModel, f.SelectedName(""))
		}
	}
	for _, name := range f.ProviderNames() {
		if err := validateProvider(name, f.Providers[name]); err != nil {
			return err
		}
		provider := f.Providers[name]
		for i := range provider.Models {
			efforts, err := NormalizeEfforts(provider.Models[i].Efforts)
			if err != nil {
				return fmt.Errorf("provider %q model %q: %w", name, provider.Models[i].ID, err)
			}
			provider.Models[i].Efforts = efforts
		}
	}
	if err := validateProvider("default", Provider{BaseURL: f.BaseURL, API: f.API, Model: f.Model}); err != nil {
		return err
	}
	if f.Mode != "" {
		if err := approvalmode.Validate(f.Mode); err != nil {
			return err
		}
	}
	if err := validateIntBounds("", []intBound{
		{"maxSteps", f.MaxSteps, 0, 0, " (0 disables the step cap)"},
		{"maxBackgroundSubtasks", f.MaxBackgroundSubtasks, 0, 16, " (0 uses the default of 2)"},
		{"subtaskTimeoutSeconds", f.SubtaskTimeoutSeconds, 30, MaxDurationSeconds, ""},
		{"maxFailedFixAttempts", f.MaxFailedFixAttempts, 1, 0, ""},
		{"bashTimeoutSeconds", f.BashTimeoutSeconds, 1, MaxDurationSeconds, ""},
		{"bashOutputInlineMaxBytes", f.BashOutputInlineMaxBytes, 1024, 65536, ""},
		{"bashOutputHeadLines", f.BashOutputHeadLines, 1, 100, ""},
		{"bashOutputTailLines", f.BashOutputTailLines, 1, 200, ""},
		{"approvalTimeoutSeconds", f.ApprovalTimeoutSeconds, 0, MaxApprovalTimeoutSeconds, " (0 disables timeout)"},
		{"bgThresholdSeconds", f.BgThresholdSeconds, 0, MaxDurationSeconds, " (0 disables backgrounding)"},
		{"backgroundMaxLifetimeSeconds", f.BackgroundMaxLifetimeSeconds, 0, MaxDurationSeconds, " (0 disables the lifetime cap)"},
		{"contextLimit", f.ContextLimit, 1, 0, ""},
		{"anthropicMaxTokens", f.AnthropicMaxTokens, 1, 0, ""},
		{"mcpIdleMinutes", f.MCPIdleMinutes, 0, MaxDurationSeconds / 60, " (0 disables idle unloading)"},
	}); err != nil {
		return err
	}
	if steps := f.SubtaskMaxSteps; steps != nil {
		if err := validateIntBounds("subtaskMaxSteps.", []intBound{
			{"explore", steps.Explore, 1, MaxSubtaskSteps, ""},
			{"reviewer", steps.Reviewer, 1, MaxSubtaskSteps, ""},
			{"coder", steps.Coder, 1, MaxSubtaskSteps, ""},
		}); err != nil {
			return err
		}
	}
	if err := f.Verification.Validate(); err != nil {
		return err
	}
	for _, name := range f.BashEnv {
		if !validEnvName(name) {
			return fmt.Errorf("bashEnv entries must be environment variable names")
		}
	}
	if f.PromptCacheRetention != "" {
		if _, err := NormalizePromptCacheRetention(f.PromptCacheRetention); err != nil {
			return err
		}
	}
	if f.TUITheme != "" && f.TUITheme != "default" && f.TUITheme != "terminal" && f.TUITheme != "catppuccin-mocha" {
		return fmt.Errorf("tuiTheme %q: use default, terminal or catppuccin-mocha", f.TUITheme)
	}
	if f.Plugins != nil {
		for _, name := range f.Plugins.Disabled {
			if !validPluginName(name) {
				return fmt.Errorf("plugins.disabled %q: use lowercase letters, digits and underscores, starting with a letter", name)
			}
		}
	}
	if len(f.Hooks) > 0 {
		if _, err := hooks.NewRunner("", f.Hooks); err != nil {
			return err
		}
	}
	if len(f.MCPServers) > 0 {
		names := make([]string, 0, len(f.MCPServers))
		for name := range f.MCPServers {
			names = append(names, name)
		}
		sort.Strings(names)
		for _, name := range names {
			sc := f.MCPServers[name]
			if sc.Disabled {
				continue
			}
			if _, err := sc.ResolveTransport(); err != nil {
				return fmt.Errorf("mcpServers.%s: %w", name, err)
			}
		}
	}
	if f.WebSearch != nil {
		if p := strings.ToLower(strings.TrimSpace(f.WebSearch.Provider)); p != "" {
			switch p {
			case "brave", "tavily", "searxng", "exa", "duckduckgo":
			default:
				return fmt.Errorf("webSearch.provider %q is not supported (use brave, tavily, searxng, exa, or duckduckgo)", f.WebSearch.Provider)
			}
		}
		if err := validateAPIKeyForm(f.WebSearch.APIKey); err != nil {
			return fmt.Errorf("webSearch: %w", err)
		}
		if raw := strings.TrimSpace(f.WebSearch.BaseURL); raw != "" && !validateHTTPURL(raw) {
			return fmt.Errorf("webSearch.baseUrl %q is not an http(s) URL", f.WebSearch.BaseURL)
		}
	}
	return nil
}

func validateProvider(name string, p Provider) error {
	if p.BaseURL != "" && !validateHTTPURL(p.BaseURL) {
		return fmt.Errorf("provider %q: baseUrl %q is not an http(s) URL", name, p.BaseURL)
	}
	if p.API != "" {
		if _, err := NormalizeAPI(p.API); err != nil {
			return fmt.Errorf("provider %q: %w", name, err)
		}
	}
	if p.InvestigationModel != "" {
		if strings.TrimSpace(p.InvestigationModel) == "" || hasControlChars(p.InvestigationModel) {
			return fmt.Errorf("provider %q: investigationModel must not be whitespace-only or contain control characters", name)
		}
	}
	if err := validateAPIKeyForm(p.APIKey); err != nil {
		return fmt.Errorf("provider %q: %w", name, err)
	}
	if p.PromptCacheRetention != "" {
		if _, err := NormalizePromptCacheRetention(p.PromptCacheRetention); err != nil {
			return fmt.Errorf("provider %q: %w", name, err)
		}
	}
	seen := make(map[string]bool, len(p.Models))
	for _, m := range p.Models {
		if err := validateModel(name, m); err != nil {
			return err
		}
		if seen[m.ID] {
			return fmt.Errorf("provider %q: duplicate model id %q", name, m.ID)
		}
		seen[m.ID] = true
	}
	return nil
}

func validateModel(provider string, m Model) error {
	if m.ID == "" {
		return fmt.Errorf("provider %q: a models entry needs an id", provider)
	}
	prefix := fmt.Sprintf("provider %q model %q: ", provider, m.ID)
	if m.API != "" {
		if _, err := NormalizeAPI(m.API); err != nil {
			return fmt.Errorf("%s%w", prefix, err)
		}
	}
	if m.BaseURL != "" && !validateHTTPURL(m.BaseURL) {
		return fmt.Errorf("%sbaseUrl %q is not an http(s) URL", prefix, m.BaseURL)
	}
	if m.Thinking != "" && m.Thinking != "adaptive" && m.Thinking != "enabled" {
		return fmt.Errorf("%sthinking must be adaptive or enabled", prefix)
	}
	if _, err := normalizeEffort(m.Effort); err != nil {
		return fmt.Errorf("%s%w", prefix, err)
	}
	if _, err := NormalizeEfforts(m.Efforts); err != nil {
		return fmt.Errorf("%s%w", prefix, err)
	}
	if m.PromptCacheRetention != "" {
		if _, err := NormalizePromptCacheRetention(m.PromptCacheRetention); err != nil {
			return fmt.Errorf("%s%w", prefix, err)
		}
	}
	if err := validateIntBounds(prefix, []intBound{
		{"contextWindow", m.ContextWindow, 1, 0, ""},
		{"maxTokens", m.MaxTokens, 1, 0, ""},
		{"timeoutSeconds", m.TimeoutSeconds, 1, MaxDurationSeconds, ""},
		{"idleTimeoutSeconds", m.IdleTimeoutSeconds, 1, MaxDurationSeconds, ""},
	}); err != nil {
		return err
	}
	for _, in := range m.Input {
		if in != "text" && in != "image" {
			return fmt.Errorf("%sinput %q: use text or image", prefix, in)
		}
	}
	return nil
}

// validateAPIKeyForm accepts a literal key or an environment reference.
// Never include the value in errors: it may be a credential.
func validateAPIKeyForm(ref string) error {
	if ref == "" {
		return nil
	}
	if hasControlChars(ref) {
		return fmt.Errorf("apiKey must not contain control characters")
	}
	if _, ok := envRefName(ref); ok {
		return nil
	}
	trimmed := strings.TrimSpace(ref)
	if trimmed == "" || strings.HasPrefix(trimmed, "$") || strings.HasPrefix(trimmed, "!") {
		return fmt.Errorf(`apiKey must be a literal key or a valid "$NAME" / "${NAME}" environment reference; "!command" is not supported`)
	}
	return nil
}

// NormalizeEfforts validates a model's explicit effort list, removes duplicates,
// and returns it ordered low, medium, high. An empty list means any valid effort.
func NormalizeEfforts(efforts []string) ([]string, error) {
	if len(efforts) == 0 {
		return nil, nil
	}
	seen := make(map[string]bool, len(efforts))
	normalized := make([]string, 0, len(efforts))
	for _, value := range efforts {
		effort, err := normalizeEffort(value)
		if err != nil || effort == "" {
			return nil, fmt.Errorf("efforts %q: use low, medium, or high", value)
		}
		if !seen[effort] {
			seen[effort] = true
			normalized = append(normalized, effort)
		}
	}
	rank := map[string]int{"low": 0, "medium": 1, "high": 2}
	slices.SortFunc(normalized, func(a, b string) int { return rank[a] - rank[b] })
	return normalized, nil
}
