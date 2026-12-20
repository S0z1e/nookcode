package config

import (
	"fmt"
	"os"
	"slices"
	"strings"
)

// ProviderNames returns the configured provider names, sorted.
func (f *File) ProviderNames() []string {
	names := make([]string, 0, len(f.Providers))
	for name := range f.Providers {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}

func (f *File) applyFileDefaults(p Provider) Provider {
	if strings.TrimSpace(p.PromptCacheRetention) == "" && strings.TrimSpace(f.PromptCacheRetention) != "" {
		p.PromptCacheRetention = f.PromptCacheRetention
	}
	if p.DisablePromptCache == nil && f.DisablePromptCache != nil {
		p.DisablePromptCache = f.DisablePromptCache
	}
	return p
}

// Select returns the provider entry to use: the named provider, or
// the defaultProvider, or the single configured provider, or the
// top-level shorthand as a synthetic provider, or an empty Provider
// when nothing is configured at all. ok is false when a named
// provider does not exist.
func (f *File) Select(name string) (Provider, bool) {
	if name == "" {
		name = f.DefaultProvider
	}
	if name != "" {
		p, ok := f.Providers[name]
		if !ok {
			return Provider{}, false
		}
		return f.applyFileDefaults(p), true
	}
	if len(f.Providers) == 1 {
		for _, p := range f.Providers {
			return f.applyFileDefaults(p), true
		}
	}
	if f.BaseURL != "" || f.API != "" || f.Model != "" {
		return f.applyFileDefaults(Provider{BaseURL: f.BaseURL, API: f.API, Model: f.Model, credentials: f.shorthandCredentials}), true
	}
	return Provider{}, true
}

// SelectedName returns the name of the provider Select would pick
// for the requested name: the request itself, the defaultProvider,
// the single configured provider, or "" for the shorthand.
func (f *File) SelectedName(requested string) string {
	if requested != "" {
		return requested
	}
	if f.DefaultProvider != "" {
		return f.DefaultProvider
	}
	if len(f.Providers) == 1 {
		for name := range f.Providers {
			return name
		}
	}
	return ""
}

// HasProviders reports whether any provider is configured, either
// in the providers map or via the top-level shorthand.
func (f *File) HasProviders() bool {
	return len(f.Providers) > 0 || f.BaseURL != "" || f.API != "" || f.Model != ""
}

// NormalizeAPI maps an api spelling ("openai-completions",
// "openai-responses", "anthropic-messages", "google-generative-ai") or a
// short name ("chat", "responses", "anthropic", "gemini") to the canonical
// short name. An empty value normalises to "chat".
func NormalizeAPI(api string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(api)) {
	case "", "chat", "openai-completions":
		return "chat", nil
	case "responses", "openai-responses":
		return "responses", nil
	case "anthropic", "anthropic-messages":
		return "anthropic", nil
	case "gemini", "google-generative-ai":
		return "gemini", nil
	}
	return "", fmt.Errorf("api %q is not supported: use chat/openai-completions, responses/openai-responses, anthropic/anthropic-messages, or gemini/google-generative-ai", api)
}

// normalizeEffort lowercases a reasoning-effort level and rejects
// anything outside low/medium/high ("": unset, the provider
// default).
func normalizeEffort(effort string) (string, error) {
	norm := strings.ToLower(strings.TrimSpace(effort))
	switch norm {
	case "", "low", "medium", "high":
		return norm, nil
	}
	return "", fmt.Errorf("effort %q: use low, medium or high", effort)
}

// NormalizePromptCacheRetention lowercases a prompt-cache retention policy and
// rejects anything outside in_memory/5m/1h/24h ("": unset, provider default).
func NormalizePromptCacheRetention(retention string) (string, error) {
	norm := strings.ToLower(strings.TrimSpace(retention))
	switch norm {
	case "", "in_memory", "5m", "1h", "24h":
		return norm, nil
	}
	return "", fmt.Errorf("promptCacheRetention %q: use in_memory, 5m, 1h or 24h", retention)
}

// ResolveModel picks the model for a provider and merges the entry
// over the provider's flat fields. id "" means "the default": the
// provider's flat model, else the first models entry. When the
// provider declares a models list, id must match an entry or the
// flat model; ok is false otherwise. With no list, any id is fine.
// Input defaults to ["text"]; ContextWindow/MaxTokens stay nil
// when unset so the caller can fall back to the config global and
// then the defaults.
func (p Provider) ResolveModel(id string) (Model, bool) {
	api, _ := NormalizeAPI(p.API)
	retention := p.PromptCacheRetention
	if norm, err := NormalizePromptCacheRetention(p.PromptCacheRetention); err == nil {
		retention = norm
	}
	if id == "" {
		id = p.Model
		if id == "" && len(p.Models) > 0 {
			id = p.Models[0].ID
		}
	}
	base := Model{
		ID:                   id,
		API:                  api,
		BaseURL:              p.BaseURL,
		PromptCacheRetention: retention,
		DisablePromptCache:   p.DisablePromptCache,
	}
	if len(p.Models) == 0 {
		base.Input = []string{"text"}
		return base, true
	}
	for _, e := range p.Models {
		if e.ID != id {
			continue
		}
		m := e
		if m.API == "" {
			m.API = api
		} else if norm, err := NormalizeAPI(m.API); err == nil {
			m.API = norm
		}
		if m.BaseURL == "" {
			m.BaseURL = p.BaseURL
		}
		if eff, err := normalizeEffort(m.Effort); err == nil {
			m.Effort = eff
		}
		if strings.TrimSpace(m.PromptCacheRetention) == "" {
			m.PromptCacheRetention = retention
		} else if norm, err := NormalizePromptCacheRetention(m.PromptCacheRetention); err == nil {
			m.PromptCacheRetention = norm
		}
		if m.DisablePromptCache == nil {
			m.DisablePromptCache = p.DisablePromptCache
		}
		if len(m.Input) == 0 {
			m.Input = []string{"text"}
		}
		return m, true
	}
	if id != "" && id == p.Model {
		base.Input = []string{"text"}
		return base, true
	}
	return base, false
}

// ConfiguredModel reports whether id is this provider's flat model or a
// models entry. An empty models list does not accept an arbitrary id;
// ResolveModel still does, for an explicit startup or /model override.
func (p Provider) ConfiguredModel(id string) bool {
	return id != "" && p.hasModel(id)
}

// hasModel reports whether id is the provider's flat model or one
// of its models entries.
func (p Provider) hasModel(id string) bool {
	if id == p.Model {
		return true
	}
	for _, m := range p.Models {
		if m.ID == id {
			return true
		}
	}
	return false
}

// ResolveAPIKey returns a literal key unchanged or reads its environment
// reference. An unset variable is an error rather than an empty key.
func ResolveAPIKey(ref string) (string, error) {
	if err := validateAPIKeyForm(ref); err != nil {
		return "", err
	}
	name, ok := envRefName(ref)
	if !ok {
		return ref, nil
	}
	v := os.Getenv(name)
	if v == "" {
		return "", fmt.Errorf("apiKey: environment variable %s is not set", name)
	}
	if hasControlChars(v) {
		return "", fmt.Errorf("apiKey: environment variable %s contains invalid control characters", name)
	}
	return v, nil
}

func hasHeaderInjection(s string) bool {
	return strings.ContainsAny(s, "\r\n\x00")
}

// ResolveValue resolves one header value: a "$NAME" reference reads
// the environment (unset is an error); any other value is used as-is.
// CR, LF, and NUL characters are rejected in both literal and env-resolved
// values to prevent HTTP header injection without echoing the value.
func ResolveValue(v string) (string, error) {
	if hasHeaderInjection(v) {
		return "", fmt.Errorf("header value must not contain CR, LF, or NUL characters")
	}
	name, ok := envRefName(v)
	if !ok {
		return v, nil
	}
	got := os.Getenv(name)
	if got == "" {
		return "", fmt.Errorf("header value %q: environment variable %s is not set", v, name)
	}
	if hasHeaderInjection(got) {
		return "", fmt.Errorf("header value %q: environment variable %s contains invalid control characters", v, name)
	}
	return got, nil
}

// envRefName parses "$NAME" / "${NAME}" and reports the name.
// Anything else is not an environment reference.
func envRefName(ref string) (string, bool) {
	ref = strings.TrimSpace(ref)
	if strings.HasPrefix(ref, "${") && strings.HasSuffix(ref, "}") && len(ref) > 3 {
		name := ref[2 : len(ref)-1]
		if validEnvName(name) {
			return name, true
		}
		return "", false
	}
	if strings.HasPrefix(ref, "$") && len(ref) > 1 {
		name := ref[1:]
		if validEnvName(name) {
			return name, true
		}
	}
	return "", false
}
