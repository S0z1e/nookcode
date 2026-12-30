package llm

import (
	"context"
	"encoding/json"
	"strings"
)

// --- Responses API wire shapes ---

var responsesAllowedEvents = map[string]bool{
	"response.created": true, "response.in_progress": true,
	"response.refusal.delta": true, "response.output_text.delta": true,
	"response.reasoning_summary_text.delta": true, "response.reasoning_text.delta": true,
	"response.output_item.added": true, "response.function_call_arguments.delta": true,
	"response.function_call_arguments.done": true, "response.output_item.done": true,
	"response.incomplete": true, "response.completed": true,
}

type responsesTool struct {
	// Keep optional tool arguments optional; Responses otherwise attempts
	// to normalize schemas into strict mode, changing their contract.
	Strict      bool            `json:"strict"`
	Type        string          `json:"type"`
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
}

type responsesRequest struct {
	Model        string          `json:"model"`
	Instructions string          `json:"instructions,omitempty"`
	Input        []any           `json:"input"`
	Tools        []responsesTool `json:"tools,omitempty"`
	Stream       bool            `json:"stream"`
	Store        bool            `json:"store"` // false: stateless, we resend full input (JSONL is the store)
	// MaxOutputTokens caps the reply. 0 omits the field.
	MaxOutputTokens *int `json:"max_output_tokens,omitempty"`
	// Reasoning carries the effort level for a reasoning model.
	// Nil omits the field.
	Reasoning *reasoningParams `json:"reasoning,omitempty"`
	// PromptCacheKey is the stable per-session routing hint for
	// prefix caching (OpenAI Responses API). Empty omits it.
	PromptCacheKey string `json:"prompt_cache_key,omitempty"`
	// PromptCacheRetention is an optional retention policy hint for
	// prefix caching (e.g. "in_memory" or "24h"). Empty omits it.
	PromptCacheRetention string `json:"prompt_cache_retention,omitempty"`
}

// reasoningParams is the Responses API's reasoning object: only
// the effort level, nothing else.
type reasoningParams struct {
	Effort string `json:"effort,omitempty"`
}

type responsesUsage struct {
	invalid            bool
	CacheUsageReported bool `json:"-"`
	InputTokens        int  `json:"input_tokens"`
	OutputTokens       int  `json:"output_tokens"`
	TotalTokens        int  `json:"total_tokens"`
	InputTokensDetails struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"input_tokens_details"`
	OutputTokensDetails struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
}

type responsesContentPart struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type responsesOutputItem struct {
	Type      string                 `json:"type"`
	ID        string                 `json:"id"`
	CallID    string                 `json:"call_id"`
	Name      string                 `json:"name"`
	Arguments string                 `json:"arguments"`
	Content   []responsesContentPart `json:"content"`
}

// responsesEvent is the common envelope for Responses SSE events.
type responsesEvent struct {
	Type      string              `json:"type"`
	Delta     string              `json:"delta"`
	ItemID    string              `json:"item_id"`
	Arguments string              `json:"arguments"`
	Item      responsesOutputItem `json:"item"`
	Response  struct {
		Status string                `json:"status"`
		Output []responsesOutputItem `json:"output"`
		Usage  *responsesUsage       `json:"usage"`
	} `json:"response"`
}

type responsesInputTextPart struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type responsesInputImagePart struct {
	Type     string `json:"type"`
	ImageURL string `json:"image_url"`
}

type responsesInputMessage struct {
	Role    string `json:"role"`
	Content []any  `json:"content"`
}

type responsesInputFunctionCall struct {
	Type      string `json:"type"`
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type responsesInputFunctionCallOutput struct {
	Type   string `json:"type"`
	CallID string `json:"call_id"`
	Output string `json:"output"`
}

// reasoningForEffort builds the Responses API's reasoning object
// for an effort level, or nil when no effort is set.
func reasoningForEffort(effort string) *reasoningParams {
	if effort == "" {
		return nil
	}
	return &reasoningParams{Effort: effort}
}

// maxOutputTokensPtr returns nil for 0 so the field is omitted.
func maxOutputTokensPtr(n int) *int {
	if n <= 0 {
		return nil
	}
	return &n
}

// toResponsesInput converts the shared Message history into Responses
// instructions + input items. System becomes instructions; everything
// else becomes typed items (message / function_call / function_call_output).
func toResponsesInput(messages []Message) (string, []any) {
	var instructions []string
	var input []any
	for _, m := range messages {
		switch m.Role {
		case "system":
			instructions = append(instructions, m.Content)
		case "user":
			var parts []any
			if m.Content != "" {
				parts = append(parts, responsesInputTextPart{Type: "input_text", Text: m.Content})
			}
			for _, f := range m.Files {
				parts = append(parts, responsesInputTextPart{Type: "input_text", Text: f.PromptText()})
			}
			for _, doc := range m.Documents {
				parts = append(parts, responsesInputTextPart{Type: "input_text", Text: doc.PromptText()})
			}
			if text := unavailableImageText(m); text != "" {
				parts = append(parts, responsesInputTextPart{Type: "input_text", Text: text})
			}
			for _, img := range imageParts(m) {
				parts = append(parts, responsesInputImagePart{Type: "input_image", ImageURL: img.DataURL()})
			}
			if len(parts) == 0 {
				parts = append(parts, responsesInputTextPart{Type: "input_text", Text: ""})
			}
			input = append(input, responsesInputMessage{Role: "user", Content: parts})
		case "assistant":
			if m.Content != "" {
				input = append(input, responsesInputMessage{
					Role:    "assistant",
					Content: []any{responsesInputTextPart{Type: "output_text", Text: m.Content}},
				})
			}
			for _, tc := range m.ToolCalls {
				input = append(input, responsesInputFunctionCall{
					Type:      "function_call",
					CallID:    tc.ID,
					Name:      tc.Function.Name,
					Arguments: tc.Function.Arguments,
				})
			}
		case "tool":
			input = append(input, responsesInputFunctionCallOutput{
				Type:   "function_call_output",
				CallID: m.ToolCallID,
				Output: m.Content,
			})
		}
	}
	return strings.Join(instructions, "\n"), input
}

// backfillReasoning forwards a reasoning item's readable text parts once when
// its summary never arrived via deltas. encrypted_content is opaque and is
// never among the text parts.
func backfillReasoning(seen map[string]bool, id string, parts []responsesContentPart, onThinking func(string)) {
	if seen[id] {
		return
	}
	var texts []string
	for _, p := range parts {
		if p.Text != "" {
			texts = append(texts, p.Text)
		}
	}
	if len(texts) == 0 {
		return
	}
	seen[id] = true
	if onThinking != nil {
		onThinking(strings.Join(texts, "\n"))
	}
}

func (u responsesUsage) wireUsage() Usage {
	usage := Usage{
		Invalid:            u.invalid,
		PromptTokens:       u.InputTokens,
		CompletionTokens:   u.OutputTokens,
		TotalTokens:        u.TotalTokens,
		CachedTokens:       u.InputTokensDetails.CachedTokens,
		ReasoningTokens:    u.OutputTokensDetails.ReasoningTokens,
		CacheUsageReported: u.CacheUsageReported,
	}
	if usage.CacheUsageReported {
		usage.CacheUsageSource = "input_tokens_details.cached_tokens"
	}
	return usage
}

func (c *Client) streamResponses(ctx context.Context, messages []Message, tools []ToolDef, onText func(string), onDone func(Message, Usage), onThinking func(string)) error {
	instructions, input := toResponsesInput(messages)
	var rtools []responsesTool
	for _, t := range tools {
		rtools = append(rtools, responsesTool{
			Type:        "function",
			Name:        t.Function.Name,
			Description: t.Function.Description,
			Parameters:  t.Function.Parameters,
		})
	}
	maxTokens, effort := c.generationFor(ctx)
	resp, cancel, err := c.postStreamRequest(ctx, responsesRequest{
		Model: c.Model, Instructions: instructions, Input: input,
		Tools: rtools, Stream: true, Store: false,
		MaxOutputTokens:      maxOutputTokensPtr(maxTokens),
		Reasoning:            reasoningForEffort(effort),
		PromptCacheKey:       c.PromptCacheKey,
		PromptCacheRetention: c.PromptCacheRetention,
	})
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
		callID       string
		name         string
		args         strings.Builder
		argsDone     bool
		done         bool
		argsConflict bool
	}
	accs := map[string]*acc{} // keyed by item_id
	order := []string{}
	runaway := newRunawayToolGuard()
	reasoningSeen := map[string]bool{}
	sawTextDelta := false
	appendMessageText := func(parts []responsesContentPart) {
		for _, part := range parts {
			if part.Text != "" {
				contentBuf.WriteString(part.Text)
				if onText != nil {
					onText(part.Text)
				}
			}
		}
	}
	// OpenConsole's Responses stream ends with response.completed and
	// no [DONE] (verified live), so completion — not [DONE] — is the
	// terminal marker here.
	sawCompleted := false
	hasUsage := false
	var ev responsesEvent
	if _, err := c.scanSSE(resp.Body, "responses", func(data []byte) error {
		ev = responsesEvent{}
		ok, err := decodeTypedEvent(ctx, "responses", data, responsesAllowedEvents, &ev, &ev.Type)
		if err != nil || !ok {
			return err
		}
		if u := ev.Response.Usage; u != nil {
			if mergeUsage(&usage, u.wireUsage()) {
				hasUsage = true
				traceWireUsageBytes(ctx, usage, data, true)
			} else if !hasUsage {
				traceWireUsageBytes(ctx, usage, data, true)
			}
		}
		switch ev.Type {
		case "response.refusal.delta":
			if ev.Delta != "" {
				refusalBuf.WriteString(ev.Delta)
			}
		case "response.output_text.delta":
			if ev.Delta != "" {
				sawTextDelta = true
				contentBuf.WriteString(ev.Delta)
				if onText != nil {
					onText(ev.Delta)
				}
			}
		case "response.reasoning_summary_text.delta", "response.reasoning_text.delta":
			// Reasoning summary/text deltas are thinking, not the
			// answer: forward them, never add them to msg.Content.
			if ev.Delta != "" {
				reasoningSeen[ev.ItemID] = true
				if onThinking != nil {
					onThinking(ev.Delta)
				}
			}
		case "response.output_item.added":
			if ev.Item.Type == "function_call" {
				id := ev.Item.ID
				if id == "" {
					id = ev.Item.CallID
				}
				if id == "" || ev.Item.CallID == "" || ev.Item.Name == "" {
					return protocolError("responses", "function call missing identity")
				}
				if _, ok := accs[id]; ok {
					return protocolError("responses", "duplicate added item %q", id)
				}
				accs[id] = &acc{callID: ev.Item.CallID, name: ev.Item.Name}
				accs[id].args.WriteString(ev.Item.Arguments)
				order = append(order, id)
			}
		case "response.function_call_arguments.delta":
			id := ev.ItemID
			a, ok := accs[id]
			if !ok || a.done || a.argsDone {
				return protocolError("responses", "arguments delta outside open item %q", id)
			}
			a.args.WriteString(ev.Delta)
			if err := runaway.feed(a.callID, a.name, ev.Delta); err != nil {
				return err
			}
		case "response.function_call_arguments.done":
			id := ev.ItemID
			a, ok := accs[id]
			if !ok || a.done || a.argsDone {
				return protocolError("responses", "arguments done outside open item %q", id)
			}
			if ev.Arguments != "" {
				if a.args.Len() > 0 && !sameJSON(a.args.String(), ev.Arguments) {
					a.argsConflict = true
				}
				// done carries the full arguments; prefer it over fragments.
				a.args.Reset()
				a.args.WriteString(ev.Arguments)
			}
			a.argsDone = true
			runaway.finish(a.callID)
		case "response.output_item.done":
			switch ev.Item.Type {
			case "reasoning":
				id := ev.Item.ID
				if id == "" {
					id = ev.ItemID
				}
				backfillReasoning(reasoningSeen, id, ev.Item.Content, onThinking)
			case "function_call":
				id := ev.Item.ID
				if id == "" {
					id = ev.Item.CallID
				}
				a, ok := accs[id]
				if !ok {
					if id == "" {
						return protocolError("responses", "done item missing identity")
					}
					a = &acc{}
					accs[id] = a
					order = append(order, id)
				}
				if a.done {
					return protocolError("responses", "duplicate done item %q", id)
				}
				if a.callID != "" && ev.Item.CallID != "" && a.callID != ev.Item.CallID || a.name != "" && ev.Item.Name != "" && a.name != ev.Item.Name {
					return protocolError("responses", "done item identity changed")
				}
				if ev.Item.Arguments != "" && a.args.Len() > 0 && !sameJSON(a.args.String(), ev.Item.Arguments) {
					a.argsConflict = true
				}
				if ev.Item.CallID != "" {
					a.callID = ev.Item.CallID
				}
				if ev.Item.Name != "" {
					a.name = ev.Item.Name
				}
				if ev.Item.Arguments != "" && a.args.Len() == 0 {
					a.args.WriteString(ev.Item.Arguments)
				}
				a.done = true
			case "message":
				if !sawTextDelta {
					appendMessageText(ev.Item.Content)
				}
			}
		case "response.incomplete":
			sawCompleted = true
			msg.FinishReason = "incomplete"
		case "response.completed":
			if ev.Response.Status == "incomplete" {
				msg.FinishReason = "incomplete"
			} else {
				msg.FinishReason = "stop"
			}
			sawCompleted = true
			needTextBackfill := contentBuf.Len() == 0
			for _, out := range ev.Response.Output {
				switch out.Type {
				case "reasoning":
					id := out.ID
					if id == "" {
						id = out.CallID
					}
					backfillReasoning(reasoningSeen, id, out.Content, onThinking)
				case "function_call":
					msg.ToolCalls = append(msg.ToolCalls, ToolCall{ID: out.CallID, Type: "function", Function: FunctionCall{Name: out.Name, Arguments: out.Arguments}})
				case "message":
					if needTextBackfill {
						appendMessageText(out.Content)
					}
				}
			}
		}
		if sawCompleted {
			return errStopSSE
		}
		return nil
	}); err != nil {
		return err
	}
	// A stream that ends without response.completed was cut off
	// mid-reply; fail loudly instead of running a half-accumulated
	// tool call as if it were complete.
	if !sawCompleted {
		return protocolError("responses", "stream ended without response.completed")
	}
	truncated := isTruncatedFinishReason(msg.FinishReason)
	// Merge any call the completed event did not already list, from
	// the accumulated fragments — a partial completed list must not
	// drop a call the stream actually carried.
	have := map[string]ToolCall{}
	for _, tc := range msg.ToolCalls {
		if _, exists := have[tc.ID]; exists {
			return protocolError("responses", "duplicate completed call id %q", tc.ID)
		}
		have[tc.ID] = tc
	}
	streamIDs := map[string]bool{}
	for _, id := range order {
		a := accs[id]
		if !truncated && a.argsConflict {
			return protocolError("responses", "terminal call arguments conflict with streamed fragments")
		}
		if streamIDs[a.callID] {
			return protocolError("responses", "duplicate streamed call id %q", a.callID)
		}
		streamIDs[a.callID] = true
		if tc, exists := have[a.callID]; exists {
			tcArgs := tc.Function.Arguments
			if tcArgs == "" && !truncated {
				tcArgs = "{}"
			}
			if tc.Function.Name != a.name || a.args.Len() > 0 && !sameJSON(tcArgs, a.args.String()) {
				return protocolError("responses", "completed call conflicts with streamed call %q", a.callID)
			}
			continue
		}
		msg.ToolCalls = append(msg.ToolCalls, ToolCall{ID: a.callID, Type: "function", Function: FunctionCall{Name: a.name, Arguments: a.args.String()}})
	}
	if !truncated {
		for i := range msg.ToolCalls {
			if msg.ToolCalls[i].Function.Arguments == "" {
				msg.ToolCalls[i].Function.Arguments = "{}"
			}
		}
	}
	msg.Content = contentBuf.String()
	msg.Refusal = refusalBuf.String()
	return completeStream("responses", msg, usage, onDone)
}
