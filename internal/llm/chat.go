package llm

import (
	"context"
	"slices"
	"strings"
)

type chatRequest struct {
	Model         string            `json:"model"`
	Messages      []chatWireMessage `json:"messages"`
	Tools         []ToolDef         `json:"tools,omitempty"`
	Stream        bool              `json:"stream"`
	StreamOptions *streamOptions    `json:"stream_options,omitempty"`
	// MaxTokens caps the reply (max_tokens). 0 omits the field.
	MaxTokens *int `json:"max_tokens,omitempty"`
	// ReasoningEffort is how hard a reasoning model thinks
	// (low/medium/high). Empty omits the field.
	ReasoningEffort string `json:"reasoning_effort,omitempty"`
	// PromptCacheKey is the stable per-session routing hint for
	// prefix caching (OpenAI chat completions). Empty omits it.
	PromptCacheKey string `json:"prompt_cache_key,omitempty"`
	// PromptCacheRetention is an optional retention policy hint for
	// prefix caching (e.g. "in_memory" or "24h"). Empty omits it.
	PromptCacheRetention string `json:"prompt_cache_retention,omitempty"`
}

// streamOptions requests token usage in the final SSE chunk. Without
// include_usage, a spec-compliant provider (e.g. Intern-Discovery)
// sends no usage object at all in a streaming Chat Completions
// response, and the turn reports 0 tokens. Providers that include
// usage by default (e.g. OpenConsole/deepseek) are unaffected.
type streamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

// streamChunk is the wire shape for one Chat Completions SSE delta.
type streamChunk struct {
	Choices []struct {
		Index int `json:"index"`
		Delta struct {
			Content string `json:"content"`
			Refusal string `json:"refusal"`
			// ReasoningContent is the model's thinking for this delta
			// (DeepSeek / OpenConsole). It is not the answer and must
			// never enter msg.Content; it goes to onThinking instead.
			ReasoningContent string `json:"reasoning_content"`
			ToolCalls        []struct {
				Index    *int   `json:"index"`
				ID       string `json:"id"`
				Type     string `json:"type"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"delta"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *Usage `json:"usage"`
}

func (c *Client) streamChat(ctx context.Context, messages []Message, tools []ToolDef, onText func(string), onDone func(Message, Usage), onThinking func(string)) error {
	req := chatRequest{
		Model:                c.Model,
		Messages:             toChatWireMessages(messages),
		Tools:                tools,
		Stream:               true,
		StreamOptions:        &streamOptions{IncludeUsage: true},
		PromptCacheKey:       c.PromptCacheKey,
		PromptCacheRetention: c.PromptCacheRetention,
	}
	maxTokens, effort := c.generationFor(ctx)
	if maxTokens > 0 {
		req.MaxTokens = &maxTokens
	}
	if effort != "" {
		req.ReasoningEffort = effort
	}
	resp, cancel, err := c.postStreamRequest(ctx, req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	defer cancel()

	var msg Message
	msg.Role = "assistant"
	var contentBuf, refusalBuf strings.Builder
	var usage Usage
	type acc struct {
		id   string
		name string
		args strings.Builder
	}
	accs := map[int]*acc{}
	order := []int{}
	runaway := newRunawayToolGuard()

	var chunk streamChunk
	hasUsage := false
	sawDone, err := c.scanSSE(resp.Body, "chat", func(data []byte) error {
		clear(chunk.Choices[:cap(chunk.Choices)])
		chunk.Choices = chunk.Choices[:0]
		chunk.Usage = nil
		if err := decodeStreamJSONBytes(ctx, "chat", data, &chunk); err != nil {
			return err
		}
		if chunk.Usage != nil {
			if mergeUsage(&usage, *chunk.Usage) {
				hasUsage = true
				traceWireUsageBytes(ctx, usage, data, false)
			} else if !hasUsage {
				traceWireUsageBytes(ctx, usage, data, false)
			}
		}
		for _, ch := range chunk.Choices {
			if ch.Index != 0 {
				return protocolError("chat", "unexpected choice index %d", ch.Index)
			}
			if msg.FinishReason != "" && (ch.Delta.Content != "" || len(ch.Delta.ToolCalls) > 0 || ch.Delta.Refusal != "" || ch.Delta.ReasoningContent != "" || ch.FinishReason != "" && ch.FinishReason != msg.FinishReason) {
				return protocolError("chat", "delta after choice finished")
			}
			if ch.Delta.Refusal != "" {
				refusalBuf.WriteString(ch.Delta.Refusal)
			}
			if ch.FinishReason != "" {
				msg.FinishReason = ch.FinishReason
			}
			if ch.Delta.Content != "" {
				contentBuf.WriteString(ch.Delta.Content)
				if onText != nil {
					onText(ch.Delta.Content)
				}
			}
			// Thinking is display-only: forward it, never add it
			// to the answer.
			if ch.Delta.ReasoningContent != "" && onThinking != nil {
				onThinking(ch.Delta.ReasoningContent)
			}
			for _, tc := range ch.Delta.ToolCalls {
				if tc.Index == nil || *tc.Index < 0 || tc.Type != "" && tc.Type != "function" {
					return protocolError("chat", "invalid tool call index or type")
				}
				idx := *tc.Index
				a, ok := accs[idx]
				if !ok {
					if tc.ID == "" || tc.Function.Name == "" {
						return protocolError("chat", "arguments arrived before tool identity")
					}
					a = &acc{}
					accs[idx] = a
					order = append(order, idx)
				}
				if tc.ID != "" {
					if a.id != "" && a.id != tc.ID {
						return protocolError("chat", "tool id changed at index %d", idx)
					}
					a.id = tc.ID
				}
				if tc.Function.Name != "" {
					if a.name != "" && a.name != tc.Function.Name {
						return protocolError("chat", "tool name changed at index %d", idx)
					}
					a.name = tc.Function.Name
				}
				a.args.WriteString(tc.Function.Arguments)
				if err := runaway.feed(a.id, a.name, tc.Function.Arguments); err != nil {
					return err
				}
			}
		}
		return nil
	})
	if err != nil {
		return err
	}
	// A stream that ends without [DONE] was cut off mid-reply; a
	// half-accumulated tool call would otherwise run as if it were
	// complete. Fail loudly instead of returning partial text.
	if !sawDone {
		return protocolError("chat", "stream ended without [DONE]")
	}
	msg.Content = contentBuf.String()
	msg.Refusal = refusalBuf.String()
	slices.Sort(order)
	truncated := isTruncatedFinishReason(msg.FinishReason)
	for _, idx := range order {
		a := accs[idx]
		args := a.args.String()
		if args == "" && !truncated {
			args = "{}"
		}
		msg.ToolCalls = append(msg.ToolCalls, ToolCall{
			ID:       a.id,
			Type:     "function",
			Function: FunctionCall{Name: a.name, Arguments: args},
		})
	}
	return completeStream("chat", msg, usage, onDone)
}
