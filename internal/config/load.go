package config

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"nook/internal/hooks"
	"nook/internal/lsp"
	"nook/internal/mcp"
)

// GlobalPath returns ~/.nook/config.json.
func GlobalPath() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".nook", GlobalFileName), nil
}

// ProjectPath returns <root>/.nook.json.
func ProjectPath(root string) string {
	return filepath.Join(root, ProjectFileName)
}

// Load reads one config file. A missing file is not an error: it
// yields an empty File, so a fresh install needs no config at all.
func Load(path string) (*File, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return &File{}, nil
		}
		return nil, fmt.Errorf("read config %s: %w", path, err)
	}
	if len(bytes.TrimSpace(data)) == 0 {
		return &File{}, nil
	}
	if err := checkAPIKeyForms(data); err != nil {
		return nil, fmt.Errorf("config %s: %w", path, err)
	}
	var f File
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&f); err != nil {
		return nil, fmt.Errorf("config %s: %w", path, err)
	}
	// Values are validated by the caller on the merged result
	// (LoadForTrust) or the single file (LoadExplicit): a project file
	// may legitimately name a provider only the global file defines.
	return &f, nil
}

// LoadExplicit reads exactly the file named by path. Unlike Load, a
// missing file is an error: the user asked for this file by name.
// The file's values are validated.
func LoadExplicit(path string) (*File, error) {
	if _, err := os.Stat(path); err != nil {
		return nil, fmt.Errorf("config %s: %w", path, err)
	}
	f, err := Load(path)
	if err != nil {
		return nil, err
	}
	if err := Validate(f); err != nil {
		return nil, fmt.Errorf("config %s: %w", path, err)
	}
	f.bindInitialCredentials()
	return f, nil
}

// LoadForTrust merges project settings only after an explicit trust decision.
// Untrusted project files are not parsed, including malformed or hostile files.
func LoadForTrust(root string, trusted bool) (*File, error) {
	global, err := GlobalPath()
	if err != nil {
		return nil, err
	}
	f, err := Load(global)
	if err != nil {
		return nil, err
	}
	f.bindInitialCredentials()
	if trusted {
		project, err := Load(ProjectPath(root))
		if err != nil {
			return nil, err
		}
		Merge(f, project)
	}
	if err := Validate(f); err != nil {
		return nil, err
	}
	return f, nil
}

func overrideString(dst *string, src string) {
	if src != "" {
		*dst = src
	}
}

func clonePtr[T any](src *T) *T {
	if src == nil {
		return nil
	}
	v := *src
	return &v
}

func overridePtrClone[T any](dst **T, src *T) {
	if src != nil {
		*dst = clonePtr(src)
	}
}

func overrideSlice[T any](dst *[]T, src []T) {
	if src != nil {
		*dst = slices.Clone(src)
	}
}

func mergeMapClone[K comparable, V any](dst *map[K]V, src map[K]V, cloneFn func(V) V) {
	if len(src) == 0 {
		return
	}
	if *dst == nil {
		*dst = make(map[K]V, len(src))
	}
	for k, v := range src {
		(*dst)[k] = cloneFn(v)
	}
}

func cloneMCPServer(s mcp.ServerConfig) mcp.ServerConfig {
	s.Args = slices.Clone(s.Args)
	s.Env = maps.Clone(s.Env)
	s.Headers = maps.Clone(s.Headers)
	return s
}

func cloneLSPServer(s lsp.ServerConfig) lsp.ServerConfig {
	s.Args = slices.Clone(s.Args)
	s.Extensions = slices.Clone(s.Extensions)
	s.Env = maps.Clone(s.Env)
	return s
}

func cloneAny(v any) any {
	switch x := v.(type) {
	case map[string]any:
		return cloneAnyMap(x)
	case []any:
		cp := make([]any, len(x))
		for i, elem := range x {
			cp[i] = cloneAny(elem)
		}
		return cp
	default:
		return v
	}
}

func cloneAnyMap(m map[string]any) map[string]any {
	if m == nil {
		return nil
	}
	cp := make(map[string]any, len(m))
	for k, v := range m {
		cp[k] = cloneAny(v)
	}
	return cp
}

func cloneModel(m Model) Model {
	m.ContextWindow = clonePtr(m.ContextWindow)
	m.MaxTokens = clonePtr(m.MaxTokens)
	m.TimeoutSeconds = clonePtr(m.TimeoutSeconds)
	m.IdleTimeoutSeconds = clonePtr(m.IdleTimeoutSeconds)
	m.DisablePromptCache = clonePtr(m.DisablePromptCache)
	m.SamplingParams = cloneAnyMap(m.SamplingParams)
	m.Headers = maps.Clone(m.Headers)
	m.Input = slices.Clone(m.Input)
	return m
}

// Merge applies src on top of dst, field by field. A source field
// only wins when it is set; provider entries merge per field too.
// All mutable pointers, slices, and maps copied from src are deep-cloned
// so mutating src after Merge never aliases dst.
// A non-nil source models slice replaces the provider's whole list;
// a baseUrl/headers-only override (Models == nil) keeps dst's models.
func Merge(dst, src *File) {
	if dst == nil {
		return
	}
	dst.bindInitialCredentials()
	if src == nil || dst == src {
		return
	}

	overrideString(&dst.Schema, src.Schema)
	overrideString(&dst.DefaultProvider, src.DefaultProvider)
	overrideString(&dst.DefaultModel, src.DefaultModel)
	overrideString(&dst.BaseURL, src.BaseURL)
	overrideString(&dst.API, src.API)
	overrideString(&dst.Model, src.Model)
	overrideString(&dst.Mode, src.Mode)
	overrideString(&dst.PromptCacheRetention, src.PromptCacheRetention)
	overrideString(&dst.TUITheme, src.TUITheme)

	overridePtrClone(&dst.MaxSteps, src.MaxSteps)
	overridePtrClone(&dst.MaxBackgroundSubtasks, src.MaxBackgroundSubtasks)
	overridePtrClone(&dst.SubtaskTimeoutSeconds, src.SubtaskTimeoutSeconds)
	if src.SubtaskMaxSteps != nil {
		// Per-profile fields merge individually, like other pointer settings.
		merged := SubtaskMaxSteps{}
		if dst.SubtaskMaxSteps != nil {
			merged = SubtaskMaxSteps{Explore: clonePtr(dst.SubtaskMaxSteps.Explore), Reviewer: clonePtr(dst.SubtaskMaxSteps.Reviewer), Coder: clonePtr(dst.SubtaskMaxSteps.Coder)}
		}
		overridePtrClone(&merged.Explore, src.SubtaskMaxSteps.Explore)
		overridePtrClone(&merged.Reviewer, src.SubtaskMaxSteps.Reviewer)
		overridePtrClone(&merged.Coder, src.SubtaskMaxSteps.Coder)
		dst.SubtaskMaxSteps = &merged
	}
	overridePtrClone(&dst.MaxFailedFixAttempts, src.MaxFailedFixAttempts)
	overridePtrClone(&dst.BashTimeoutSeconds, src.BashTimeoutSeconds)
	overridePtrClone(&dst.BashOutputInlineMaxBytes, src.BashOutputInlineMaxBytes)
	overridePtrClone(&dst.BashOutputHeadLines, src.BashOutputHeadLines)
	overridePtrClone(&dst.BashOutputTailLines, src.BashOutputTailLines)
	overridePtrClone(&dst.ApprovalTimeoutSeconds, src.ApprovalTimeoutSeconds)
	overridePtrClone(&dst.BgThresholdSeconds, src.BgThresholdSeconds)
	overridePtrClone(&dst.BackgroundMaxLifetimeSeconds, src.BackgroundMaxLifetimeSeconds)
	overridePtrClone(&dst.DenyInsteadOfPrompt, src.DenyInsteadOfPrompt)
	overridePtrClone(&dst.Sandbox, src.Sandbox)
	overridePtrClone(&dst.ContextLimit, src.ContextLimit)
	overridePtrClone(&dst.MaxLLMAttempts, src.MaxLLMAttempts)
	overridePtrClone(&dst.EmptyReplyRetries, src.EmptyReplyRetries)
	overridePtrClone(&dst.AnthropicMaxTokens, src.AnthropicMaxTokens)
	overridePtrClone(&dst.DisablePromptCache, src.DisablePromptCache)
	overridePtrClone(&dst.WebSearch, src.WebSearch)
	overridePtrClone(&dst.DeferredTools, src.DeferredTools)
	overridePtrClone(&dst.DisableSkillListing, src.DisableSkillListing)
	overridePtrClone(&dst.MCPLazyMount, src.MCPLazyMount)
	overridePtrClone(&dst.MCPIdleMinutes, src.MCPIdleMinutes)

	overrideSlice(&dst.DisabledTools, src.DisabledTools)
	overrideSlice(&dst.EagerTools, src.EagerTools)
	overrideSlice(&dst.CoreTools, src.CoreTools)
	overrideSlice(&dst.BashEnv, src.BashEnv)

	if src.Plugins != nil {
		if dst.Plugins == nil {
			dst.Plugins = &PluginsConfig{Disabled: slices.Clone(src.Plugins.Disabled)}
		} else {
			seen := make(map[string]bool, len(dst.Plugins.Disabled))
			merged := make([]string, 0, len(dst.Plugins.Disabled)+len(src.Plugins.Disabled))
			for _, name := range dst.Plugins.Disabled {
				if !seen[name] {
					seen[name] = true
					merged = append(merged, name)
				}
			}
			for _, name := range src.Plugins.Disabled {
				if !seen[name] {
					seen[name] = true
					merged = append(merged, name)
				}
			}
			dst.Plugins = &PluginsConfig{Disabled: merged}
		}
	}
	if src.Verification != nil {
		policy := *src.Verification
		policy.Required = slices.Clone(src.Verification.Required)
		policy.Exclude = slices.Clone(src.Verification.Exclude)
		dst.Verification = &policy
	}
	mergeMapClone(&dst.MCPServers, src.MCPServers, cloneMCPServer)
	mergeMapClone(&dst.LSPServers, src.LSPServers, cloneLSPServer)
	if len(src.Hooks) > 0 {
		if dst.Hooks == nil {
			dst.Hooks = make(hooks.Config, len(src.Hooks))
		}
		for event, rules := range src.Hooks {
			if len(rules) > 0 {
				dst.Hooks[event] = append(dst.Hooks[event], rules...)
			}
		}
	}
	for name, sp := range src.Providers {
		if dst.Providers == nil {
			dst.Providers = map[string]Provider{}
		}
		dp := dst.Providers[name]
		if dp.credentials == nil {
			dp.credentials = credentialBindings{}
		}
		overrideString(&dp.BaseURL, sp.BaseURL)
		overrideString(&dp.API, sp.API)
		overrideString(&dp.Model, sp.Model)
		overrideString(&dp.InvestigationModel, sp.InvestigationModel)
		overrideString(&dp.APIKey, sp.APIKey)
		overrideString(&dp.PromptCacheRetention, sp.PromptCacheRetention)
		overridePtrClone(&dp.DisablePromptCache, sp.DisablePromptCache)
		if len(sp.Headers) > 0 {
			merged := make(map[string]string, len(dp.Headers)+len(sp.Headers))
			for k, v := range dp.Headers {
				merged[http.CanonicalHeaderKey(k)] = v
			}
			for k, v := range sp.Headers {
				merged[http.CanonicalHeaderKey(k)] = v
			}
			dp.Headers = merged
		}
		if sp.Models != nil {
			models := make([]Model, len(sp.Models))
			for i, m := range sp.Models {
				models[i] = cloneModel(m)
			}
			dp.Models = models
		}
		dp.bindExplicit(sp)
		dst.Providers[name] = dp
	}
}

type discardJSON struct{}

func (discardJSON) UnmarshalJSON([]byte) error { return nil }

func isAPIKeyField(k string) bool {
	return strings.EqualFold(k, "apiKey") || strings.EqualFold(k, "api_key")
}

const errInvalidAPIKeyForm = `apiKey must be a literal key or a valid "$NAME" / "${NAME}" environment reference; "!command" and control characters are not supported`

// checkAPIKeyForms scans JSON in a single streaming pass before strict decoding,
// inspecting apiKey/api_key ONLY at schema credential paths (["apiKey"],
// ["webSearch", "apiKey"], and ["providers", <name>, "apiKey"]) without echoing
// credentials in errors. Misplaced top-level apiKey fields are rejected later
// as unknown fields by the strict decoder; unrelated nested keys (e.g. inside
// mcpServers, headers, or samplingParams) are ignored.
func checkAPIKeyForms(data []byte) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	var discard discardJSON
	checkObj := func() error {
		return scanJSONObject(dec, func(key string) error {
			if isAPIKeyField(key) {
				return checkAPIKeyToken(dec)
			}
			return dec.Decode(&discard)
		})
	}
	err := scanJSONObject(dec, func(key string) error {
		switch {
		case isAPIKeyField(key):
			return checkAPIKeyToken(dec)
		case strings.EqualFold(key, "webSearch"):
			return checkObj()
		case strings.EqualFold(key, "providers"):
			return scanJSONObject(dec, func(string) error { return checkObj() })
		default:
			return dec.Decode(&discard)
		}
	})
	if err != nil {
		return err
	}
	if _, err := dec.Token(); err != io.EOF {
		if err != nil {
			return err
		}
		return fmt.Errorf("unexpected trailing JSON token")
	}
	return nil
}

func checkAPIKeyToken(dec *json.Decoder) error {
	tok, err := dec.Token()
	if err != nil {
		return err
	}
	s, ok := tok.(string)
	if !ok || validateAPIKeyForm(s) != nil {
		return fmt.Errorf("%s", errInvalidAPIKeyForm)
	}
	return nil
}

func scanJSONObject(dec *json.Decoder, onField func(key string) error) error {
	tok, err := dec.Token()
	if err != nil {
		return err
	}
	d, ok := tok.(json.Delim)
	if !ok {
		return nil // null or primitive; strict decoder handles type mismatch
	}
	if d != '{' {
		return skipDelimited(dec)
	}
	for dec.More() {
		keyTok, err := dec.Token()
		if err != nil {
			return err
		}
		key, ok := keyTok.(string)
		if !ok {
			return fmt.Errorf("unexpected JSON token")
		}
		if err := onField(key); err != nil {
			return err
		}
	}
	_, err = dec.Token() // closing '}'
	return err
}

func skipDelimited(dec *json.Decoder) error {
	for depth := 1; depth > 0; {
		tok, err := dec.Token()
		if err != nil {
			return err
		}
		if d, ok := tok.(json.Delim); ok {
			switch d {
			case '{', '[':
				depth++
			case '}', ']':
				depth--
			}
		}
	}
	return nil
}
