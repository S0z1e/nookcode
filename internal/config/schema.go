// Package config loads the harness JSON configuration file:
// a global file plus a project file that overrides it. The model setup
// follows the models.json shape:
// each provider carries a models array; a model entry's only required
// field is id, the rest have defaults or are unset.
//
// Files:
//   - global:  ~/.nook/config.json
//   - project: <root>/.nook.json (wins where it sets a value)
//
// A provider must be configured by the user: there is no built-in
// default provider. A config with no providers is a setup error.
// A project file's models array replaces the provider's whole list;
// a baseUrl/headers-only override keeps the models.
//
// The top-level baseUrl/api/model fields are a shorthand for a single
// provider without the providers map. Precedence everywhere is:
// flag > environment variable > project file > global file > default
// (contextWindow 128000, maxTokens 16384, timeoutSeconds 600,
// idleTimeoutSeconds 60). Provider apiKey accepts a literal key or a
// "$NAME" / "${NAME}" environment reference.
package config

import (
	"math"
	"time"

	"nook/internal/hooks"
	"nook/internal/lsp"
	"nook/internal/mcp"
	"nook/internal/tools"
	"nook/internal/verification"
)

// Defaults and bounds for optional config fields. A model that omits contextWindow/maxTokens gets these.
const (
	DefaultContextWindow          = 128000
	DefaultMaxTokens              = 16384
	DefaultApprovalTimeoutSeconds = 300
	MaxApprovalTimeoutSeconds     = math.MaxInt64 / int64(time.Second)
	MaxDurationSeconds            = MaxApprovalTimeoutSeconds
)

// GlobalFileName is the config file name under ~/.nook/.
// ProjectFileName is the config file name under the workspace root.
const (
	GlobalFileName  = "config.json"
	ProjectFileName = ".nook.json"
)

// PluginsConfig is the optional plugins section of the config file:
// which discovered plugins are not loaded at all. A disabled plugin
// is skipped entirely at load (its entry is never compiled, no
// runtime is created); it still shows in /plugins and list_plugins
// as disabled. A name that matches no plugin warns at load.
type PluginsConfig struct {
	Disabled []string `json:"disabled"`
}

// Model is one model on a provider, in the models-entry shape. Only ID
// is required. ContextWindow/MaxTokens are pointers so "unset" (the
// default) is distinguishable from an explicit value.
type Model struct {
	ID      string `json:"id"`
	Name    string `json:"name"`
	API     string `json:"api"`
	BaseURL string `json:"baseUrl"`
	// Reasoning reports whether the model supports thinking
	// (default false). The harness already handles reasoning
	// content generically; beyond that it only lets RPC set_effort
	// override the effort of a model that configures none.
	Reasoning bool `json:"reasoning"`
	// Effort is how hard a reasoning model thinks: low, medium or
	// high ("": the provider default). It is sent per API shape —
	// chat: reasoning_effort, responses: reasoning.effort,
	// anthropic: thinking with a budget of maxTokens/16, /4 or /2
	// (at least 1024 tokens, always below maxTokens). A model that
	// does not reason ignores it; a non-reasoning model should
	// leave it unset.
	Thinking      string `json:"thinking"` // anthropic: "", "adaptive", or "enabled"
	Effort        string `json:"effort"`
	ContextWindow *int   `json:"contextWindow"`
	MaxTokens     *int   `json:"maxTokens"`
	// TimeoutSeconds is the total per-request cap in seconds (nil =
	// 600): a backstop for a request that never finishes at all.
	// IdleTimeoutSeconds is the silence cap in seconds while
	// streaming (nil = 60): if no SSE line arrives for this long,
	// the stream is treated as stalled — the partial reply is
	// discarded and the call retried as a cut-off. Any line counts
	// as activity, including thinking deltas.
	TimeoutSeconds     *int              `json:"timeoutSeconds"`
	IdleTimeoutSeconds *int              `json:"idleTimeoutSeconds"`
	SamplingParams     map[string]any    `json:"samplingParams"`
	Headers            map[string]string `json:"headers"`
	// PromptCacheRetention is an optional retention policy hint for
	// prefix caching ("in_memory", "5m", "1h", or "24h"; "" = provider
	// default). Inherits from Provider and top-level File when unset.
	PromptCacheRetention string `json:"promptCacheRetention,omitempty"`
	// DisablePromptCache opts out of explicit prompt-caching breakpoints
	// (such as Anthropic cache_control). Pointer so an explicit false on
	// a model overrides true on its provider or top-level config.
	DisablePromptCache *bool `json:"disablePromptCache,omitempty"`
	// Input lists the modalities the model accepts ("text", "image").
	// Default ["text"].
	Input []string `json:"input"`
}

// Provider is one model provider: where to reach it, which API shape
// to speak, how to authenticate, and which models it offers. The flat
// Model/API/BaseURL fields are the provider default; a Models entry
// overrides them where it sets a value. A provider needs a baseUrl
// and an api at provider or model level.
type Provider struct {
	credentials credentialBindings
	BaseURL     string `json:"baseUrl"`
	API         string `json:"api"`
	Model       string `json:"model"`
	// InvestigationModel is the default model ID for delegated children.
	// Empty inherits the active parent model. A delegate call or agent
	// definition may name another configured model.
	InvestigationModel string `json:"investigationModel,omitempty"`
	// APIKey is a literal key or a "$NAME" / "${NAME}" environment reference.
	// "!command" is not supported.
	APIKey               string            `json:"apiKey"`
	Headers              map[string]string `json:"headers"`
	PromptCacheRetention string            `json:"promptCacheRetention,omitempty"`
	DisablePromptCache   *bool             `json:"disablePromptCache,omitempty"`
	Models               []Model           `json:"models"`
}

// SubtaskMaxSteps overrides the per-profile step caps of delegated
// subtasks. A nil field keeps that profile's default (explore 8,
// reviewer 12, coder 20). The parent's own step cap still bounds them.
type SubtaskMaxSteps struct {
	Explore  *int `json:"explore,omitempty"`
	Reviewer *int `json:"reviewer,omitempty"`
	Coder    *int `json:"coder,omitempty"`
}

// MaxSubtaskSteps is the largest per-profile subtask step cap.
const MaxSubtaskSteps = 500

// File is the on-disk shape. Pointer fields distinguish "not set"
// (inherit from the other file, the environment, or the default)
// from an explicitly set value, including 0 and false.
type File struct {
	shorthandCredentials credentialBindings
	// Schema is accepted and ignored: config files may carry
	// "$schema": "https://example.com/schemas/models.schema.json"
	// for editor validation.
	Schema          string              `json:"$schema"`
	DefaultProvider string              `json:"defaultProvider"`
	DefaultModel    string              `json:"defaultModel"`
	Providers       map[string]Provider `json:"providers"`
	// Shorthand for a single provider without the providers map.
	// A selected provider entry wins over these.
	BaseURL string `json:"baseUrl"`
	API     string `json:"api"`
	Model   string `json:"model"`

	Mode                         string               `json:"mode"`
	MaxSteps                     *int                 `json:"maxSteps"`
	MaxBackgroundSubtasks        *int                 `json:"maxBackgroundSubtasks,omitempty"`
	SubtaskMaxSteps              *SubtaskMaxSteps     `json:"subtaskMaxSteps,omitempty"`
	SubtaskTimeoutSeconds        *int                 `json:"subtaskTimeoutSeconds,omitempty"`
	MaxFailedFixAttempts         *int                 `json:"maxFailedFixAttempts"`
	BashTimeoutSeconds           *int                 `json:"bashTimeoutSeconds"`
	BashOutputInlineMaxBytes     *int                 `json:"bashOutputInlineMaxBytes,omitempty"`
	BashOutputHeadLines          *int                 `json:"bashOutputHeadLines,omitempty"`
	BashOutputTailLines          *int                 `json:"bashOutputTailLines,omitempty"`
	ApprovalTimeoutSeconds       *int                 `json:"approvalTimeoutSeconds"`
	BashEnv                      []string             `json:"bashEnv"`
	Verification                 *verification.Policy `json:"verification"`
	BgThresholdSeconds           *int                 `json:"bgThresholdSeconds"`
	BackgroundMaxLifetimeSeconds *int                 `json:"backgroundMaxLifetimeSeconds"`
	DenyInsteadOfPrompt          *bool                `json:"denyInsteadOfPrompt"`
	Sandbox                      *bool                `json:"sandbox"`
	ContextLimit                 *int                 `json:"contextLimit"`
	AnthropicMaxTokens           *int                 `json:"anthropicMaxTokens"`
	PromptCacheRetention         string               `json:"promptCacheRetention,omitempty"`
	DisablePromptCache           *bool                `json:"disablePromptCache,omitempty"`
	TUITheme                     string               `json:"tuiTheme"`
	// Plugins is the optional plugins section (nil = unset: nothing
	// is disabled). A project file's section replaces the global
	// one, like a provider's models list.
	Plugins *PluginsConfig `json:"plugins"`
	// MCPServers configures external Model Context Protocol servers
	// (stdio subprocesses or Streamable HTTP endpoints).
	MCPServers map[string]mcp.ServerConfig `json:"mcpServers"`
	// MCPLazyMount enables lazy MCP server mounting using the cached tool
	// catalog (nil = default true; false restores eager startup).
	MCPLazyMount *bool `json:"mcpLazyMount,omitempty"`
	// MCPIdleMinutes is the idle timeout in minutes before unloading an unused
	// non-keep MCP client (nil = default 15; 0 = never unload).
	MCPIdleMinutes *int `json:"mcpIdleMinutes,omitempty"`
	// LSPServers configures or overrides Language Server Protocol servers
	// used by the lsp tool.
	LSPServers map[string]lsp.ServerConfig `json:"lspServers"`
	// Hooks configures optional declarative shell hooks (PreToolUse,
	// PostToolUse, Stop, SessionStart) that coexist with JS plugins.
	Hooks hooks.Config `json:"hooks"`
	// WebSearch configures the optional websearch tool backend (brave, tavily, searxng).
	WebSearch *tools.WebSearchConfig `json:"webSearch"`
	// DisabledTools omits matching tools (exact name or prefix ending with "*")
	// from wire registration and execution.
	DisabledTools []string `json:"disabledTools,omitempty"`
	// MaxLLMAttempts caps attempts per LLM call (nil/0 = default 4, 1 = no retry).
	MaxLLMAttempts *int `json:"maxLLMAttempts,omitempty"`
	// EmptyReplyRetries bounds empty non-refusal reply re-prompts (nil = 3, 0 = off).
	EmptyReplyRetries *int `json:"emptyReplyRetries,omitempty"`
	// DeferredTools moves non-core built-in tools and external MCP tools into a
	// static deferred registry accessed via tool_search and tool_call.
	DeferredTools *bool `json:"deferredTools,omitempty"`
	// EagerTools keeps matching tools (exact name or prefix ending with "*")
	// registered directly on the wire even when deferredTools is enabled.
	EagerTools []string `json:"eagerTools,omitempty"`
	// CoreTools overrides the default eager built-in tool set when deferredTools
	// is enabled (e.g. ["read", "bash", "load_skill"] for minimal chat roles).
	CoreTools []string `json:"coreTools,omitempty"`
	// DisableSkillListing omits the auto-injected skills listing from the system
	// prompt (useful when a host app injects its own skill list).
	DisableSkillListing *bool `json:"disableSkillListing,omitempty"`
}
