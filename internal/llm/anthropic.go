// Anthropic Messages API support (third mode, "anthropic").
//
// POST <base>/v1/messages with stream:true. The wire format differs
// from the two OpenAI modes in three ways the loop never sees:
//   - auth: the Anthropic spec reads x-api-key, but Discovery's
//     Anthropic route reads Bearer and ignores x-api-key (verified
//     live 2026-11-09: Bearer 200, x-api-key 401). Worse, sending
//     both breaks Discovery: the gateway prefers x-api-key, and a
//     vault surrogate in that header is never exchanged for the
//     real key, so the request 401s even though the Bearer header
//     is valid (verified live 2026-11-09). The client therefore
//     picks one header by host: x-api-key only for api.anthropic.com,
//     Bearer only everywhere else. A gateway that reads the other
//     header will 401 with a clear error, not silently.
//   - history: system is top-level structured text blocks (for prompt
//     caching via cache_control); assistant tool calls are tool_use
//     content blocks; tool results are tool_result blocks inside a user
//     message. Consecutive same-role messages merge into one, because
//     Anthropic requires strict user/assistant alternation.
//   - reasoning: Agents-A1 emits thinking blocks before its answer.
//     They are displayed separately and preserved as blocks for replay.
//
// The event sequence was probed live against Discovery 2026-11-09:
// message_start, content_block_start (thinking, then text or
// tool_use), content_block_delta (text_delta / input_json_delta /
// thinking_delta), content_block_stop, message_delta (stop_reason
// and output_tokens), message_stop, and no [DONE].
package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"net/url"
	"slices"
	"strconv"
	"strings"
)

// defaultAnthropicMaxTokens is the per-response output budget.
// Anthropic requires max_tokens; the default is 16384.
const defaultAnthropicMaxTokens = 16384

var anthropicAllowedEvents = map[string]bool{
	"message_start": true, "content_block_start": true,
	"content_block_delta": true, "content_block_stop": true,
	"message_delta": true, "message_stop": true,
}

// Known Claude 4.6+ models use adaptive thinking. Unknown compatible gateway
// model IDs retain the manual format; config can override aliases explicitly.
func anthropicThinkingMode(model string) string {
	parts := strings.Split(strings.TrimPrefix(strings.ToLower(model), "claude-"), "-")
	if strings.HasPrefix(strings.ToLower(model), "claude-") && len(parts) > 1 {
		if parts[0] == "mythos" || parts[0] == "fable" {
			return "adaptive"
		}
		version := parts[1:]
		if _, err := strconv.Atoi(parts[0]); err == nil {
			version = parts
		}
		major, err := strconv.Atoi(version[0])
		minor := 0
		if len(version) > 1 {
			minor, _ = strconv.Atoi(version[1])
		}
		if err == nil && (major >= 5 || (major == 4 && minor >= 6 && minor < 100)) {
			return "adaptive"
		}
	}
	return "enabled"
}

// maxAnthropicCacheBreakpoints is Anthropic's hard per-request cap on
// cache_control markers across tools, system blocks, and messages.
const maxAnthropicCacheBreakpoints = 4

// anthropicCacheControl marks a prompt caching breakpoint on an Anthropic
// Messages API tool, system block, or message content block.
type anthropicCacheControl struct {
	Type string `json:"type"`
	TTL  string `json:"ttl,omitempty"`
}

// anthropicSystemBlock is one structured text block in Anthropic's top-level
// system array.
type anthropicSystemBlock struct {
	Type         string                 `json:"type"`
	Text         string                 `json:"text"`
	CacheControl *anthropicCacheControl `json:"cache_control,omitempty"`
}

type anthropicTool struct {
	Name         string                 `json:"name"`
	Description  string                 `json:"description"`
	InputSchema  json.RawMessage        `json:"input_schema"`
	CacheControl *anthropicCacheControl `json:"cache_control,omitempty"`
}

// AnthropicContentBlock is a replayable Messages API block. Signatures and
// redacted data are opaque; never render them as answer or thinking text.
type AnthropicContentBlock struct {
	Thinking  string          `json:"thinking,omitempty"`
	Signature string          `json:"signature,omitempty"`
	Data      string          `json:"data,omitempty"`
	Type      string          `json:"type"`
	Text      string          `json:"text,omitempty"`
	ID        string          `json:"id,omitempty"`
	Name      string          `json:"name,omitempty"`
	Input     json.RawMessage `json:"input,omitempty"`
	ToolUseID string          `json:"tool_use_id,omitempty"`
	Content   string          `json:"content,omitempty"`
	IsError   bool            `json:"is_error,omitempty"`
	// Source carries an image block's base64 payload.
	Source       *anthropicImageSource  `json:"source,omitempty"`
	CacheControl *anthropicCacheControl `json:"cache_control,omitempty"`
}

func (b AnthropicContentBlock) MarshalJSON() ([]byte, error) {
	type plain AnthropicContentBlock
	if b.Type == "thinking" {
		return json.Marshal(struct {
			plain
			Thinking string `json:"thinking"`
		}{plain(b), b.Thinking})
	}
	return json.Marshal(plain(b))
}

type anthropicImageSource struct {
	Type      string `json:"type"` // "base64"
	MediaType string `json:"media_type"`
	Data      string `json:"data"`
}

type anthropicMessage struct {
	Role    string                  `json:"role"`
	Content []AnthropicContentBlock `json:"content"`
}

type anthropicRequest struct {
	Model     string                 `json:"model"`
	MaxTokens int                    `json:"max_tokens"`
	System    []anthropicSystemBlock `json:"system,omitempty"`
	Messages  []anthropicMessage     `json:"messages"`
	Tools     []anthropicTool        `json:"tools,omitempty"`
	Stream    bool                   `json:"stream"`
	// Thinking enables extended thinking with a token budget.
	// Nil omits the field (the provider default).
	Thinking     *anthropicThinking `json:"thinking,omitempty"`
	OutputConfig *struct {
		Effort string `json:"effort"`
	} `json:"output_config,omitempty"`
}

// anthropicThinking is the Messages API's thinking object.
type anthropicThinking struct {
	Type         string `json:"type"` // "enabled"
	BudgetTokens int    `json:"budget_tokens,omitempty"`
}

// effortThinkingBudget maps a reasoning-effort level to an
// Anthropic thinking budget: a share of the output budget — low
// 1/16, medium 1/4, high 1/2 — because Anthropic has no
// low/medium/high knob, only a token budget, and the budget must
// stay below max_tokens (Anthropic's own rule). The floor is
// Anthropic's minimum of 1024 thinking tokens. With the default
// maxTokens of 16384 that is low 1024, medium 4096, high 8192.
// A maxTokens at or below 1024 cannot satisfy both the floor and
// the below-maxTokens rule; the budget then lands just under
// maxTokens and the provider returns a clear error.
func effortThinkingBudget(effort string, maxTokens int) int {
	var share int
	switch effort {
	case "low":
		share = maxTokens / 16
	case "medium":
		share = maxTokens / 4
	case "high":
		share = maxTokens / 2
	default:
		return 0
	}
	if share < 1024 {
		share = 1024
	}
	if share >= maxTokens {
		share = maxTokens - 1
	}
	return share
}

// anthropicEvent is the common envelope for Messages SSE events.
type anthropicEvent struct {
	Type  string `json:"type"`
	Index *int   `json:"index"`
	Delta struct {
		Type string `json:"type"`
		Text string `json:"text"`
		// Thinking is the text of a thinking_delta. Signature is
		// the opaque replay data of a signature_delta: never text,
		// never forwarded to onThinking.
		Thinking    string `json:"thinking"`
		Signature   string `json:"signature"`
		PartialJSON string `json:"partial_json"`
		StopReason  string `json:"stop_reason"`
	} `json:"delta"`
	ContentBlock AnthropicContentBlock `json:"content_block"`
	Message      struct {
		Usage *anthropicUsage `json:"usage"`
	} `json:"message"`
	Usage *anthropicUsage `json:"usage"`
}

type anthropicUsage struct {
	invalid                          bool
	hasInput, hasOutput, hasCreation bool
	CacheCreationInputTokens         int  `json:"cache_creation_input_tokens"`
	CacheUsageReported               bool `json:"-"`
	InputTokens                      int  `json:"input_tokens"`
	OutputTokens                     int  `json:"output_tokens"`
	CacheReadInputTokens             int  `json:"cache_read_input_tokens"`
}

// toAnthropicMessages converts the shared Message history into structured
// Anthropic system text blocks plus messages. Each non-empty system message
// becomes one system text block; assistant tool calls become tool_use blocks;
// tool results become tool_result blocks in a user message. Consecutive
// messages with the same role merge into one, because Anthropic requires
// strict user/assistant alternation. An empty tool result becomes
// "(no output)": a tool_result block needs content, and the placeholder says
// exactly what happened.
func toAnthropicMessages(messages []Message) ([]anthropicSystemBlock, []anthropicMessage) {
	var system []anthropicSystemBlock
	var msgs []anthropicMessage
	appendBlock := func(role string, b AnthropicContentBlock) {
		if len(msgs) > 0 && msgs[len(msgs)-1].Role == role {
			msgs[len(msgs)-1].Content = append(msgs[len(msgs)-1].Content, b)
			return
		}
		msgs = append(msgs, anthropicMessage{Role: role, Content: []AnthropicContentBlock{b}})
	}
	for _, m := range messages {
		switch m.Role {
		case "system":
			if m.Content != "" {
				system = append(system, anthropicSystemBlock{Type: "text", Text: m.Content})
			}
		case "user":
			// Images first, then the text: the same order as the
			// direct probe that verified Agents-A1 image input.
			for _, img := range imageParts(m) {
				appendBlock("user", AnthropicContentBlock{Type: "image", Source: &anthropicImageSource{Type: "base64", MediaType: img.MediaType, Data: img.Data}})
			}
			if m.Content != "" {
				appendBlock("user", AnthropicContentBlock{Type: "text", Text: m.Content})
			}
			for _, f := range m.Files {
				appendBlock("user", AnthropicContentBlock{Type: "text", Text: f.PromptText()})
			}
			for _, doc := range m.Documents {
				appendBlock("user", AnthropicContentBlock{Type: "text", Text: doc.PromptText()})
			}
			if text := unavailableImageText(m); text != "" {
				appendBlock("user", AnthropicContentBlock{Type: "text", Text: text})
			}
		case "assistant":
			if len(m.AnthropicContent) > 0 {
				for _, block := range anthropicReplayBlocks(m) {
					if block.Type == "text" && block.Text == "" {
						continue
					}
					appendBlock("assistant", block)
				}
				continue
			}
			if m.Content != "" {
				appendBlock("assistant", AnthropicContentBlock{Type: "text", Text: m.Content})
			}
			for _, tc := range m.ToolCalls {
				input := json.RawMessage(tc.Function.Arguments)
				if len(input) == 0 || !json.Valid(input) {
					input = json.RawMessage("{}")
				}
				appendBlock("assistant", AnthropicContentBlock{
					Type: "tool_use", ID: tc.ID, Name: tc.Function.Name, Input: input,
				})
			}
		case "tool":
			content := m.Content
			if content == "" {
				content = "(no output)"
			}
			appendBlock("user", AnthropicContentBlock{
				Type: "tool_result", ToolUseID: m.ToolCallID, Content: content, IsError: m.ToolError,
			})
		}
	}
	return system, msgs
}

// Context hooks may rewrite shared text/tool fields. Retain opaque thinking
// while reflecting those explicit edits in the otherwise exact block replay.
func anthropicReplayBlocks(m Message) []AnthropicContentBlock {
	var text strings.Builder
	for _, b := range m.AnthropicContent {
		if b.Type == "text" {
			text.WriteString(b.Text)
		}
	}
	changedText := text.String() != m.Content
	textWritten := false
	calls := map[string]ToolCall{}
	for _, tc := range m.ToolCalls {
		calls[tc.ID] = tc
	}
	seen := map[string]bool{}
	var blocks []AnthropicContentBlock
	for _, b := range m.AnthropicContent {
		b.CacheControl = nil
		switch b.Type {
		case "text":
			if changedText {
				if textWritten {
					continue
				}
				b.Text = m.Content
				textWritten = true
			}
			if b.Text == "" {
				continue
			}
		case "tool_use":
			tc, ok := calls[b.ID]
			if !ok {
				continue
			}
			b.Name = tc.Function.Name
			if string(b.Input) != tc.Function.Arguments {
				b.Input = json.RawMessage(tc.Function.Arguments)
			}
			if !json.Valid(b.Input) {
				b.Input = json.RawMessage("{}")
			}
			seen[b.ID] = true
		}
		blocks = append(blocks, b)
	}
	if changedText && !textWritten && m.Content != "" {
		blocks = append(blocks, AnthropicContentBlock{Type: "text", Text: m.Content})
	}
	for _, tc := range m.ToolCalls {
		if !seen[tc.ID] {
			input := json.RawMessage(tc.Function.Arguments)
			if !json.Valid(input) {
				input = json.RawMessage("{}")
			}
			blocks = append(blocks, AnthropicContentBlock{Type: "tool_use", ID: tc.ID, Name: tc.Function.Name, Input: input})
		}
	}
	return blocks
}

// anthropicBearerAuth reports whether the Anthropic call should
// authenticate with a Bearer header. Real Anthropic
// (api.anthropic.com) reads x-api-key instead; every other host
// (including Discovery's compatibility route) reads Bearer.
func anthropicBearerAuth(baseURL string) bool {
	host := strings.TrimSpace(baseURL)
	if u, err := url.Parse(host); err == nil && u.Host != "" {
		host = u.Host
	}
	host = strings.ToLower(strings.TrimSuffix(host, "/"))
	return host != "api.anthropic.com" && !strings.HasSuffix(host, ".anthropic.com")
}

// anthropicCacheControl returns the cache_control payload for this client,
// or nil when prompt caching is disabled. Only "1h" emits ttl; "" / "5m" and
// non-Anthropic values (e.g. "24h", "in_memory") omit ttl to use Anthropic's
// default 5m ephemeral cache without sending an invalid TTL.
func (c *Client) anthropicCacheControl() *anthropicCacheControl {
	if c.DisablePromptCache {
		return nil
	}
	cc := &anthropicCacheControl{Type: "ephemeral"}
	if strings.TrimSpace(c.PromptCacheRetention) == "1h" {
		cc.TTL = "1h"
	}
	return cc
}

func copyAnthropicCacheControl(cc *anthropicCacheControl) *anthropicCacheControl {
	if cc == nil {
		return nil
	}
	cp := *cc
	return &cp
}

// anthropicBlockCacheable reports whether a content block may legally carry
// cache_control. Anthropic rejects cache_control on thinking,
// redacted_thinking, and empty/whitespace-only text blocks.
func anthropicBlockCacheable(b AnthropicContentBlock) bool {
	switch b.Type {
	case "text":
		return strings.TrimSpace(b.Text) != ""
	case "tool_use":
		return true
	case "tool_result":
		return b.Content != ""
	case "image":
		return b.Source != nil && b.Source.Data != ""
	default:
		return false
	}
}

// applyAnthropicCacheControl attaches up to maxAnthropicCacheBreakpoints (4)
// prompt-caching breakpoints across tools, system blocks, and rolling
// conversation messages:
//  1. Last tool definition (caches the static tool catalog).
//  2. Last non-blank system block (caches tools + system prompt).
//  3. Last cacheable block in messages (writes the rolling cache entry).
//  4. Last cacheable block in an earlier user/tool-result message when budget
//     remains (anchors a direct read hit for the previous turn even across
//     large multi-tool turns).
func applyAnthropicCacheControl(req *anthropicRequest, cc *anthropicCacheControl) {
	if req == nil || cc == nil {
		return
	}
	for i := range req.Tools {
		req.Tools[i].CacheControl = nil
	}
	for i := range req.System {
		req.System[i].CacheControl = nil
	}
	for i := range req.Messages {
		for j := range req.Messages[i].Content {
			req.Messages[i].Content[j].CacheControl = nil
		}
	}

	remaining := maxAnthropicCacheBreakpoints

	if len(req.Tools) > 0 && remaining > 0 {
		req.Tools[len(req.Tools)-1].CacheControl = copyAnthropicCacheControl(cc)
		remaining--
	}

	for i := len(req.System) - 1; i >= 0 && remaining > 0; i-- {
		if strings.TrimSpace(req.System[i].Text) != "" {
			req.System[i].CacheControl = copyAnthropicCacheControl(cc)
			remaining--
			break
		}
	}

	if remaining <= 0 || len(req.Messages) == 0 {
		return
	}

	primaryMsg := -1
	for i := len(req.Messages) - 1; i >= 0 && primaryMsg < 0; i-- {
		for j := len(req.Messages[i].Content) - 1; j >= 0; j-- {
			if anthropicBlockCacheable(req.Messages[i].Content[j]) {
				req.Messages[i].Content[j].CacheControl = copyAnthropicCacheControl(cc)
				primaryMsg = i
				remaining--
				break
			}
		}
	}

	if remaining <= 0 || primaryMsg <= 0 {
		return
	}
	for i := primaryMsg - 1; i >= 0; i-- {
		if req.Messages[i].Role != "user" {
			continue
		}
		for j := len(req.Messages[i].Content) - 1; j >= 0; j-- {
			if anthropicBlockCacheable(req.Messages[i].Content[j]) {
				req.Messages[i].Content[j].CacheControl = copyAnthropicCacheControl(cc)
				return
			}
		}
	}
}

func (c *Client) streamAnthropic(ctx context.Context, messages []Message, tools []ToolDef, onText func(string), onDone func(Message, Usage), onThinking func(string)) error {
	system, anthMsgs := toAnthropicMessages(messages)
	var atools []anthropicTool
	for _, t := range tools {
		atools = append(atools, anthropicTool{
			Name:        t.Function.Name,
			Description: t.Function.Description,
			InputSchema: t.Function.Parameters,
		})
	}
	maxTokens, effort := c.generationFor(ctx)
	if maxTokens <= 0 {
		maxTokens = c.OutputTokenLimit()
	}
	anthReq := anthropicRequest{Model: c.Model, MaxTokens: maxTokens, System: system, Messages: anthMsgs, Tools: atools, Stream: true}
	applyAnthropicCacheControl(&anthReq, c.anthropicCacheControl())
	if effort != "" {
		mode := c.Thinking
		if mode == "" {
			mode = anthropicThinkingMode(c.Model)
		}
		anthReq.Thinking = &anthropicThinking{Type: mode}
		if mode == "adaptive" {
			anthReq.OutputConfig = &struct {
				Effort string `json:"effort"`
			}{effort}
		} else {
			if maxTokens <= 1024 {
				return fmt.Errorf("Anthropic enabled thinking requires maxTokens greater than 1024")
			}
			anthReq.Thinking.BudgetTokens = effortThinkingBudget(effort, maxTokens)
		}
	}
	body, err := json.Marshal(anthReq)
	if err != nil {
		return err
	}
	headers := map[string]string{"anthropic-version": "2023-06-01"}
	withBearer := anthropicBearerAuth(c.BaseURL)
	if !withBearer {
		headers["x-api-key"] = c.APIKey
	}
	resp, cancel, err := c.doPostHeaders(ctx, body, headers, withBearer)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	defer cancel()

	var msg Message
	msg.Role = "assistant"
	var usage Usage
	var inputUsage anthropicUsage
	var finalOutputUsage bool
	recordUsage := func(delta *anthropicUsage) {
		if delta == nil {
			return
		}
		if delta.hasInput {
			inputUsage.InputTokens = delta.InputTokens
			inputUsage.hasInput = true
		}
		if delta.hasCreation {
			inputUsage.CacheCreationInputTokens = delta.CacheCreationInputTokens
			inputUsage.hasCreation = true
		}
		if delta.CacheUsageReported {
			inputUsage.CacheReadInputTokens = delta.CacheReadInputTokens
			inputUsage.CacheUsageReported = true
		}
		if delta.hasOutput {
			inputUsage.OutputTokens = delta.OutputTokens
			inputUsage.hasOutput = true
		}
		usage.Invalid = usage.Invalid || delta.invalid || !validTokenSum(inputUsage.InputTokens, inputUsage.CacheReadInputTokens, inputUsage.CacheCreationInputTokens, inputUsage.OutputTokens)
		usage.PromptTokens = inputUsage.InputTokens + inputUsage.CacheReadInputTokens + inputUsage.CacheCreationInputTokens
		usage.CachedTokens = inputUsage.CacheReadInputTokens
		usage.CacheWriteTokens = inputUsage.CacheCreationInputTokens
		usage.CacheWriteReported = inputUsage.hasCreation
		usage.CompletionTokens = inputUsage.OutputTokens
		usage.TotalTokens = usage.PromptTokens + usage.CompletionTokens
		usage.CacheUsageReported = inputUsage.CacheUsageReported
		if usage.CacheUsageReported {
			usage.CacheUsageSource = "cache_read_input_tokens"
		}
		usage.normalize()
		if !inputUsage.hasInput && !inputUsage.hasOutput && !inputUsage.hasCreation && !inputUsage.CacheUsageReported {
			return
		}
		complete := finalOutputUsage && inputUsage.hasInput && inputUsage.hasOutput && inputUsage.hasCreation && inputUsage.CacheUsageReported
		traceUsage(ctx, usage, complete, complete)
	}
	type acc struct {
		id        string
		name      string
		kind      string
		args      strings.Builder
		text      strings.Builder
		thinking  strings.Builder
		signature strings.Builder
		block     AnthropicContentBlock
		done      bool
	}
	var contentBuf strings.Builder
	accs := map[int]*acc{}
	order := []int{}
	runaway := newRunawayToolGuard()

	sawStop := false
	var ev anthropicEvent
	var blockIdx int
	if _, err := c.scanSSE(resp.Body, "anthropic", func(data []byte) error {
		ev = anthropicEvent{}
		blockIdx = -1
		ev.Index = &blockIdx
		ok, err := decodeTypedEvent(ctx, "anthropic", data, anthropicAllowedEvents, &ev, &ev.Type)
		if err != nil || !ok {
			return err
		}
		idx := 0
		if ev.Type == "content_block_start" || ev.Type == "content_block_delta" || ev.Type == "content_block_stop" {
			if ev.Index == nil || *ev.Index < 0 {
				return protocolError("anthropic", "missing or negative block index")
			}
			idx = *ev.Index
		}
		switch ev.Type {
		case "message_start":
			recordUsage(ev.Message.Usage)
		case "content_block_start":
			if _, ok := accs[idx]; ok {
				return protocolError("anthropic", "duplicate content block index %d", idx)
			}
			a := &acc{}
			accs[idx] = a
			order = append(order, idx)
			a.kind = ev.ContentBlock.Type
			a.id = ev.ContentBlock.ID
			a.name = ev.ContentBlock.Name
			a.block = ev.ContentBlock
			if a.kind == "text" && a.block.Text != "" {
				a.text.WriteString(a.block.Text)
				contentBuf.WriteString(a.block.Text)
				if onText != nil {
					onText(a.block.Text)
				}
			}
			if a.kind == "thinking" {
				if a.block.Thinking != "" {
					a.thinking.WriteString(a.block.Thinking)
					if onThinking != nil {
						onThinking(a.block.Thinking)
					}
				}
				if a.block.Signature != "" {
					a.signature.WriteString(a.block.Signature)
				}
			}
		case "content_block_delta":
			current, ok := accs[idx]
			if !ok || current.done {
				return protocolError("anthropic", "delta outside open content block %d", idx)
			}
			switch ev.Delta.Type {
			case "text_delta":
				if current.kind != "text" {
					return protocolError("anthropic", "text delta in non-text block")
				}
				if ev.Delta.Text != "" {
					current.text.WriteString(ev.Delta.Text)
					contentBuf.WriteString(ev.Delta.Text)
					if onText != nil {
						onText(ev.Delta.Text)
					}
				}
			case "thinking_delta":
				if current.kind != "thinking" {
					return protocolError("anthropic", "thinking delta in non-thinking block")
				}
				if ev.Delta.Thinking != "" {
					current.thinking.WriteString(ev.Delta.Thinking)
					// Thinking is display-only: forward it, never add
					// it to the answer.
					if onThinking != nil {
						onThinking(ev.Delta.Thinking)
					}
				}
			case "signature_delta":
				if current.kind != "thinking" {
					return protocolError("anthropic", "signature delta in non-thinking block")
				}
				// Opaque replay data, not text: accumulate it and
				// never forward it to onThinking.
				if ev.Delta.Signature != "" {
					current.signature.WriteString(ev.Delta.Signature)
				}
			case "input_json_delta":
				if current.kind != "tool_use" && current.kind != "server_tool_use" {
					return protocolError("anthropic", "input JSON delta in non-tool block")
				}
				current.args.WriteString(ev.Delta.PartialJSON)
				if err := runaway.feed(current.id, current.name, ev.Delta.PartialJSON); err != nil {
					return err
				}
				// redacted_thinking has no text: there is nothing
				// to forward, so it is ignored entirely.
			}
		case "content_block_stop":
			a, ok := accs[idx]
			if !ok || a.done {
				return protocolError("anthropic", "stop outside open content block %d", idx)
			}
			a.done = true
			runaway.finish(a.id)
		case "message_delta":
			msg.FinishReason = ev.Delta.StopReason
			if ev.Usage != nil && ev.Usage.hasOutput {
				finalOutputUsage = true
			}
			recordUsage(ev.Usage)
		case "message_stop":
			sawStop = true
		}
		if sawStop {
			return errStopSSE
		}
		return nil
	}); err != nil {
		return err
	}
	// A stream that ends without message_stop was cut off mid-reply;
	// fail loudly instead of running a half-accumulated tool call
	// as if it were complete.
	if !sawStop {
		return protocolError("anthropic", "stream ended without message_stop")
	}
	msg.Content = contentBuf.String()
	if !usage.Invalid && validTokenSum(usage.PromptTokens, usage.CompletionTokens) {
		usage.TotalTokens = usage.PromptTokens + usage.CompletionTokens
	}
	slices.Sort(order)
	for _, idx := range order {
		a := accs[idx]
		if !a.done && msg.FinishReason != "max_tokens" {
			return protocolError("anthropic", "content block %d is unfinished", idx)
		}
		if a.kind == "text" && a.text.Len() > 0 {
			a.block.Text = a.text.String()
		}
		if a.kind == "thinking" {
			if a.thinking.Len() > 0 {
				a.block.Thinking = a.thinking.String()
			}
			if a.signature.Len() > 0 {
				a.block.Signature = a.signature.String()
			}
		}
		if a.kind == "tool_use" && (a.id == "" || a.name == "") {
			return protocolError("anthropic", "tool_use is missing its id or name")
		}
		if a.kind == "tool_use" && a.args.Len() > 0 {
			a.block.Input = json.RawMessage(a.args.String())
		}
		if a.kind == "tool_use" && !json.Valid(a.block.Input) {
			// Truncated tool input is never dispatched or replayed as a block.
			if msg.FinishReason == "max_tokens" {
				continue
			}
			return protocolError("anthropic", "tool_use %q returned invalid JSON input", a.id)
		}
		if a.block.Type != "" {
			msg.AnthropicContent = append(msg.AnthropicContent, a.block)
		}
		if a.kind != "tool_use" || a.name == "" || a.id == "" {
			continue
		}
		args := a.args.String()
		if args == "" {
			args = string(a.block.Input)
			if args == "" {
				args = "{}"
			}
		}
		msg.ToolCalls = append(msg.ToolCalls, ToolCall{
			ID: a.id, Type: "function",
			Function: FunctionCall{Name: a.name, Arguments: args},
		})
	}
	return completeStream("anthropic", msg, usage, onDone)
}
