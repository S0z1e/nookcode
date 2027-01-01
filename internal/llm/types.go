package llm

import "encoding/json"

type Message struct {
	Kind         string     `json:"kind,omitempty"`
	ToolError    bool       `json:"tool_error,omitempty"`
	FinishReason string     `json:"finish_reason,omitempty"`
	Refusal      string     `json:"refusal,omitempty"`
	Role         string     `json:"role"`
	Content      string     `json:"content,omitempty"`
	ToolCalls    []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID   string     `json:"tool_call_id,omitempty"`

	// Execution provenance is stored in sessions, never sent to providers.
	ToolInvocations []ToolInvocation `json:"tool_invocations,omitempty"`
	InvocationID    string           `json:"invocation_id,omitempty"`
	Observation     *ToolObservation `json:"observation,omitempty"`

	// Only harness messages in the current turn can grant a continuation.
	GuidanceOffers []GuidanceCursor `json:"-"`

	// Images are attached images (user messages only). The session
	// file stores their path and media type, never the bytes; the
	// bytes are re-read from disk on --resume.
	Images    []Image              `json:"images,omitempty"`
	Files     []TextAttachment     `json:"files,omitempty"`
	Documents []DocumentAttachment `json:"documents,omitempty"`
	// AnthropicContent preserves provider blocks and signatures for exact replay.
	AnthropicContent []AnthropicContentBlock `json:"anthropic_content,omitempty"`
	// GeminiThoughtSignatures preserves opaque Gemini 2.5/3.0 thoughtSignature
	// tokens keyed by ToolCall.ID so multi-turn functionCall replay stays valid.
	// Never sent to OpenAI or Anthropic wire endpoints.
	GeminiThoughtSignatures map[string]string `json:"gemini_thought_signatures,omitempty"`

	// Retained marks a tool batch kept verbatim across a compaction. The
	// preceding checkpoint already holds its facts. Never sent to providers.
	Retained bool `json:"retained,omitempty"`
	// Compaction holds the parts of a compaction message. Never sent to providers.
	Compaction *CompactionBody `json:"compaction,omitempty"`
}

// CompactionBody keeps what a later compaction carries forward, so it never
// has to parse the rendered text (which includes untrusted tool output).
type CompactionBody struct {
	Summary string   `json:"summary,omitempty"`
	Ledger  []string `json:"ledger,omitempty"`
	Steps   int      `json:"steps,omitempty"` // last ledger step number
	Files   []string `json:"files,omitempty"`
	Skills  []string `json:"skills,omitempty"`
	// Archive names the pre-compaction transcript by its suffix after the
	// session ID, so rollback can restore the turns this message replaced.
	Archive string `json:"archive,omitempty"`
}

// GuidanceCursor identifies an exact continuation the harness showed to the model.
type GuidanceCursor struct {
	Target string `json:"target"`
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
	Offset int    `json:"offset"`
}

type ToolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function FunctionCall `json:"function"`
}

type FunctionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type ToolDef struct {
	Type     string `json:"type"`
	Function struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters"`
	} `json:"function"`
}

func Tool(name, description, parameters string) ToolDef {
	var t ToolDef
	t.Type = "function"
	t.Function.Name = name
	t.Function.Description = description
	t.Function.Parameters = json.RawMessage(parameters)
	return t
}

type Usage struct {
	Invalid          bool `json:"invalid,omitempty"`
	PromptTokens     int  `json:"prompt_tokens"`
	CompletionTokens int  `json:"completion_tokens"`
	TotalTokens      int  `json:"total_tokens"`
	// ReasoningTokens is the thinking part of the completion tokens:
	// a subset of CompletionTokens, never an extra charge. Filled
	// from completion_tokens_details.reasoning_tokens (chat) or
	// output_tokens_details.reasoning_tokens (responses); Anthropic
	// does not report it separately, so it stays 0 there.
	ReasoningTokens int `json:"reasoning_tokens,omitempty"`
	// CachedTokens is filled from whichever field the provider returns:
	// top-level cached_tokens, prompt_cache_hit_tokens, or
	// prompt_tokens_details.cached_tokens. See Usage.normalize.
	CachedTokens              int    `json:"cached_tokens"`
	CacheWriteTokens          int    `json:"cache_write_tokens,omitempty"`
	CacheWriteReported        bool   `json:"cache_write_reported,omitempty"`
	CacheUsageReported        bool   `json:"cache_usage_reported"`
	CacheUsageSource          string `json:"cache_usage_source,omitempty"`
	CacheReportedPromptTokens int    `json:"cache_reported_prompt_tokens"`
	PromptCacheHitTokens      int    `json:"prompt_cache_hit_tokens"`
	PromptTokensDetails       struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"completion_tokens_details"`
}
