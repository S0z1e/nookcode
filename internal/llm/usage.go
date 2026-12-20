package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
)

type usageDecodeError struct{ error }

func (e *usageDecodeError) Unwrap() error { return e.error }

// UnmarshalJSON preserves explicit zero separately from absent/null cache
// counters. It also accepts our own serialized Usage without losing unknowns.
func (u *Usage) UnmarshalJSON(data []byte) error {
	type plain Usage
	var decoded plain
	if err := json.Unmarshal(data, &decoded); err != nil {
		return &usageDecodeError{err}
	}
	*u = Usage(decoded)
	u.Invalid = u.Invalid || !u.Valid()
	var fields struct {
		Cached  *int `json:"cached_tokens"`
		Hit     *int `json:"prompt_cache_hit_tokens"`
		Details struct {
			Cached *int `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
		Reported *bool `json:"cache_usage_reported"`
	}
	if err := json.Unmarshal(data, &fields); err != nil {
		return &usageDecodeError{err}
	}
	if fields.Reported == nil {
		u.CachedTokens = 0
		for _, field := range []struct {
			source string
			value  *int
		}{
			{"cached_tokens", fields.Cached}, {"prompt_cache_hit_tokens", fields.Hit}, {"prompt_tokens_details.cached_tokens", fields.Details.Cached},
		} {
			if field.value != nil && (!u.CacheUsageReported || *field.value > u.CachedTokens) {
				u.CacheUsageReported = true
				u.CacheUsageSource = field.source
				u.CachedTokens = *field.value
			}
		}
	}
	u.Invalid = u.Invalid || !u.Valid()
	u.normalize()
	return nil
}

func (u *responsesUsage) UnmarshalJSON(data []byte) error {
	type plain responsesUsage
	var decoded plain
	if err := json.Unmarshal(data, &decoded); err != nil {
		return &usageDecodeError{err}
	}
	*u = responsesUsage(decoded)
	var fields struct {
		Details struct {
			Cached *int `json:"cached_tokens"`
		} `json:"input_tokens_details"`
	}
	if err := json.Unmarshal(data, &fields); err != nil {
		return &usageDecodeError{err}
	}
	u.CacheUsageReported = fields.Details.Cached != nil
	u.invalid = !validTokenSum(u.InputTokens, u.OutputTokens) || u.TotalTokens < 0 || u.InputTokensDetails.CachedTokens < 0 || u.OutputTokensDetails.ReasoningTokens < 0
	return nil
}

func (u responsesUsage) sharedUsage() Usage {
	usage := Usage{Invalid: u.invalid, PromptTokens: u.InputTokens, CompletionTokens: u.OutputTokens, TotalTokens: u.TotalTokens, CachedTokens: u.InputTokensDetails.CachedTokens, ReasoningTokens: u.OutputTokensDetails.ReasoningTokens, CacheUsageReported: u.CacheUsageReported}
	if usage.TotalTokens == 0 && validTokenSum(usage.PromptTokens, usage.CompletionTokens) {
		usage.TotalTokens = usage.PromptTokens + usage.CompletionTokens
	}
	if usage.CacheUsageReported {
		usage.CacheUsageSource = "input_tokens_details.cached_tokens"
	}
	usage.normalize()
	return usage
}

func (u *anthropicUsage) UnmarshalJSON(data []byte) error {
	type plain anthropicUsage
	var decoded plain
	if err := json.Unmarshal(data, &decoded); err != nil {
		return &usageDecodeError{err}
	}
	*u = anthropicUsage(decoded)
	var fields struct {
		Cached   *int `json:"cache_read_input_tokens"`
		Input    *int `json:"input_tokens"`
		Output   *int `json:"output_tokens"`
		Creation *int `json:"cache_creation_input_tokens"`
	}
	if err := json.Unmarshal(data, &fields); err != nil {
		return &usageDecodeError{err}
	}
	u.CacheUsageReported = fields.Cached != nil
	u.hasInput = fields.Input != nil
	u.hasOutput = fields.Output != nil
	u.hasCreation = fields.Creation != nil
	u.invalid = !validTokenSum(u.InputTokens, u.OutputTokens, u.CacheCreationInputTokens, u.CacheReadInputTokens)
	return nil
}

// normalize picks the cached-token count from whichever field the
// provider actually returned. Different providers put it in different
// places; they never disagree, so the max is the right one.
func (u *Usage) normalize() {
	if u.PromptCacheHitTokens > u.CachedTokens {
		u.CachedTokens = u.PromptCacheHitTokens
	}
	if u.PromptTokensDetails.CachedTokens > u.CachedTokens {
		u.CachedTokens = u.PromptTokensDetails.CachedTokens
	}
	if u.CompletionTokensDetails.ReasoningTokens > u.ReasoningTokens {
		u.ReasoningTokens = u.CompletionTokensDetails.ReasoningTokens
	}
	// Programmatically supplied counters predate presence metadata. Positive
	// counts are evidence, except an explicitly partial aggregate.
	if u.CachedTokens > 0 && u.CacheUsageSource != "partial" {
		u.CacheUsageReported = true
	}
	if u.CacheUsageReported {
		u.CacheReportedPromptTokens = u.PromptTokens
	}
}

// Add accumulates another Usage into this one (session totals).
func (u *Usage) Add(o Usage) {
	u.Invalid = u.Invalid || o.Invalid
	o.normalize()
	if o.PromptTokens != 0 || o.CompletionTokens != 0 || o.TotalTokens != 0 {
		if u.PromptTokens == 0 && u.CompletionTokens == 0 && u.TotalTokens == 0 {
			u.CacheUsageReported = o.CacheUsageReported
			u.CacheUsageSource = o.CacheUsageSource
		} else if !u.CacheUsageReported || !o.CacheUsageReported {
			if u.CacheUsageReported || o.CacheUsageReported || u.CacheUsageSource == "partial" || o.CacheUsageSource == "partial" {
				u.CacheUsageSource = "partial"
			}
			u.CacheUsageReported = false
		} else if u.CacheUsageSource != o.CacheUsageSource {
			u.CacheUsageSource = "mixed"
		}
	}
	u.PromptTokens += o.PromptTokens
	u.CacheReportedPromptTokens += o.CacheReportedPromptTokens
	u.CompletionTokens += o.CompletionTokens
	u.TotalTokens += o.TotalTokens
	u.CachedTokens += o.CachedTokens
	u.CacheWriteTokens += o.CacheWriteTokens
	u.ReasoningTokens += o.ReasoningTokens
}

// String renders usage the way the CLI prints it. Reasoning tokens
// are a subset of completion, so they are shown as an extra figure
// (only when non-zero) and never added to any total.
func (u Usage) String() string {
	u.normalize()
	cached := fmt.Sprint(u.CachedTokens)
	if !u.CacheUsageReported {
		cached = "unknown"
		if u.CachedTokens > 0 {
			cached = fmt.Sprintf("%d+unknown", u.CachedTokens)
		}
	}
	s := fmt.Sprintf("prompt=%d (cached=%s) completion=%d total=%d",
		u.PromptTokens, cached, u.CompletionTokens, u.TotalTokens)
	if u.ReasoningTokens > 0 {
		s += fmt.Sprintf(" reasoning=%d", u.ReasoningTokens)
	}
	return s
}

// mergeUsage merges a streaming usage snapshot into dst without allowing an
// empty trailing usage object to zero out earlier tokens or erase sticky
// invalid metering evidence. Returns false when incoming carried no evidence.
func mergeUsage(dst *Usage, incoming Usage) bool {
	wasInvalid := dst.Invalid
	incomingInvalid := incoming.Invalid || !incoming.Valid()
	incomingEmpty := !incomingInvalid &&
		incoming.PromptTokens == 0 &&
		incoming.CompletionTokens == 0 &&
		incoming.TotalTokens == 0 &&
		incoming.CachedTokens == 0 &&
		incoming.CacheWriteTokens == 0 &&
		incoming.ReasoningTokens == 0 &&
		!incoming.CacheUsageReported &&
		!incoming.CacheWriteReported &&
		incoming.PromptCacheHitTokens == 0 &&
		incoming.PromptTokensDetails.CachedTokens == 0 &&
		incoming.CompletionTokensDetails.ReasoningTokens == 0
	if incomingEmpty {
		dst.Invalid = wasInvalid
		return false
	}
	if incoming.PromptTokens != 0 {
		dst.PromptTokens = incoming.PromptTokens
	}
	if incoming.CompletionTokens != 0 {
		dst.CompletionTokens = incoming.CompletionTokens
	}
	if incoming.TotalTokens != 0 {
		dst.TotalTokens = incoming.TotalTokens
	}
	if incoming.ReasoningTokens != 0 {
		dst.ReasoningTokens = incoming.ReasoningTokens
	}
	if incoming.CompletionTokensDetails.ReasoningTokens != 0 {
		dst.CompletionTokensDetails.ReasoningTokens = incoming.CompletionTokensDetails.ReasoningTokens
	}
	if incoming.CacheUsageReported {
		dst.CacheUsageReported = true
		dst.CacheUsageSource = incoming.CacheUsageSource
		dst.CachedTokens = incoming.CachedTokens
		dst.PromptCacheHitTokens = incoming.PromptCacheHitTokens
		dst.PromptTokensDetails = incoming.PromptTokensDetails
	} else {
		if incoming.CachedTokens != 0 {
			dst.CachedTokens = incoming.CachedTokens
		}
		if incoming.PromptCacheHitTokens != 0 {
			dst.PromptCacheHitTokens = incoming.PromptCacheHitTokens
		}
		if incoming.PromptTokensDetails.CachedTokens != 0 {
			dst.PromptTokensDetails.CachedTokens = incoming.PromptTokensDetails.CachedTokens
		}
	}
	if incoming.CacheWriteReported {
		dst.CacheWriteReported = true
		dst.CacheWriteTokens = incoming.CacheWriteTokens
	}
	dst.Invalid = wasInvalid || incomingInvalid || !dst.Valid()
	if !dst.Invalid && validTokenSum(dst.PromptTokens, dst.CompletionTokens) {
		if sum := dst.PromptTokens + dst.CompletionTokens; dst.TotalTokens == 0 || (dst.TotalTokens >= 0 && sum > dst.TotalTokens) {
			dst.TotalTokens = sum
		}
	}
	dst.normalize()
	return true
}

func isEmptyJSONObject(raw []byte) bool {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) < 2 || trimmed[0] != '{' || trimmed[len(trimmed)-1] != '}' {
		return len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null"))
	}
	return len(bytes.TrimSpace(trimmed[1:len(trimmed)-1])) == 0
}

// traceWireUsage preserves missing/null scalar counters separately from zero.
// A reported total can establish tokens even when the price breakdown is absent.
func traceWireUsage(ctx context.Context, usage Usage, data string, responses bool) {
	traceWireUsageBytes(ctx, usage, []byte(data), responses)
}

func traceWireUsageBytes(ctx context.Context, usage Usage, data []byte, responses bool) {
	observer, _ := ctx.Value(traceKey{}).(*requestObservation)
	if observer == nil {
		return
	}
	var envelope struct {
		Type     string          `json:"type"`
		Usage    json.RawMessage `json:"usage"`
		Response struct {
			Usage json.RawMessage `json:"usage"`
		} `json:"response"`
	}
	_ = json.Unmarshal(data, &envelope)
	raw := envelope.Usage
	if responses {
		raw = envelope.Response.Usage
	}
	// Empty usage objects contain no metering evidence. Preserve earlier
	// snapshots when a later empty object arrives, and never invent a zero.
	if isEmptyJSONObject(raw) {
		return
	}
	var counts struct {
		Prompt     *int `json:"prompt_tokens"`
		Completion *int `json:"completion_tokens"`
		Input      *int `json:"input_tokens"`
		Output     *int `json:"output_tokens"`
		Total      *int `json:"total_tokens"`
	}
	_ = json.Unmarshal(raw, &counts)
	input, output := counts.Prompt, counts.Completion
	if responses {
		input, output = counts.Input, counts.Output
	}
	if !usage.Invalid && input == nil && output == nil && counts.Total == nil && !usage.CacheUsageReported && usage.ReasoningTokens == 0 && observer.trace.Usage == nil {
		return
	}
	complete := input != nil && output != nil
	// Usage objects are cumulative snapshots, not deltas. Missing counters do
	// not erase earlier evidence, while explicit zeros replace previous values.
	// Completeness still depends on the current final wire object below.
	if previous := observer.trace.Usage; previous != nil {
		if input == nil {
			usage.PromptTokens = previous.PromptTokens
		}
		if output == nil {
			usage.CompletionTokens = previous.CompletionTokens
		}
	}
	if counts.Total != nil && (*counts.Total != 0 || observer.wireTotal == nil) {
		observer.wireTotal = counts.Total
	}
	usage.TotalTokens = 0
	if observer.wireTotal != nil {
		usage.TotalTokens = *observer.wireTotal
	}
	if validTokenSum(usage.PromptTokens, usage.CompletionTokens) {
		if sum := usage.PromptTokens + usage.CompletionTokens; usage.TotalTokens >= 0 && sum > usage.TotalTokens {
			usage.TotalTokens = sum
		}
	}
	usage.normalize()
	final := !responses || envelope.Type == "response.completed" || envelope.Type == "response.incomplete"
	traceUsage(ctx, usage, final && (counts.Total != nil || complete), final && complete)
}

// Valid reports whether counters can safely participate in accounting. A wire
// total may exceed the input/output sum, but counters must never be negative
// and the sum must be representable.
func (u Usage) Valid() bool {
	if u.Invalid {
		return false
	}
	for _, n := range []int{u.PromptTokens, u.CompletionTokens, u.TotalTokens, u.CachedTokens, u.CacheWriteTokens, u.ReasoningTokens, u.CacheReportedPromptTokens, u.PromptCacheHitTokens, u.PromptTokensDetails.CachedTokens, u.CompletionTokensDetails.ReasoningTokens} {
		if n < 0 {
			return false
		}
	}
	return u.CompletionTokens <= math.MaxInt-u.PromptTokens
}

// CanAdd checks the arithmetic used by Add without modifying either operand.
func (u Usage) CanAdd(o Usage) bool {
	o.normalize()
	if !u.Valid() || !o.Valid() {
		return false
	}
	a := []int{u.PromptTokens, u.CompletionTokens, u.TotalTokens, u.CachedTokens, u.CacheWriteTokens, u.ReasoningTokens, u.CacheReportedPromptTokens}
	b := []int{o.PromptTokens, o.CompletionTokens, o.TotalTokens, o.CachedTokens, o.CacheWriteTokens, o.ReasoningTokens, o.CacheReportedPromptTokens}
	for i, n := range a {
		if b[i] > math.MaxInt-n {
			return false
		}
	}
	combined := u
	combined.Add(o)
	return combined.Valid()
}

func validTokenSum(values ...int) bool {
	total := 0
	for _, v := range values {
		if v < 0 || v > math.MaxInt-total {
			return false
		}
		total += v
	}
	return true
}
