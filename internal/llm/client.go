// Package llm is a tiny LLM client, stdlib only.
// Four API modes, selected with Client.API ("chat", "responses", "anthropic"
// or "gemini"):
//   - chat:      POST /v1/chat/completions, messages[], choices[0].message
//   - responses: POST /v1/responses, instructions + input[], output[]
//   - anthropic: POST /v1/messages, system + messages[], content blocks
//   - gemini:    POST /v1beta/models/<model>:streamGenerateContent?alt=sse
//
// All four support SSE streaming and accumulate partial tool-call
// arguments, which is the part a non-streaming client gets wrong.
// The agent loop only sees the shared Message / ToolCall types; the
// translation to either wire format lives here.
package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"nook/internal/buildinfo"
	"nook/internal/endpoint"
)

type Client struct {
	traceMu       sync.Mutex
	previousTrace *RequestTrace
	BaseURL       string // may be with or without /v1
	APIKey        string
	Provider      string // configured provider ID for accounting and diagnostics
	Model         string
	API           string // "chat" (default), "responses", "anthropic" or "gemini"
	// MaxTokens is the per-response output budget, sent by all modes
	// (chat: max_tokens, responses: max_output_tokens, anthropic: max_tokens,
	// gemini: maxOutputTokens). 0 leaves OpenAI modes unspecified and uses
	// defaultAnthropicMaxTokens for Anthropic.
	MaxTokens int
	// SamplingParams (e.g. temperature, top_p) is merged into every
	// request body of the two OpenAI modes. Anthropic ignores it.
	// Structural keys (model, messages, tools, stream, ...) are never
	// overridden by it.
	SamplingParams map[string]any
	// Effort is how hard a reasoning model thinks: low, medium or
	// high ("": the provider default). Chat sends it as
	// reasoning_effort, responses as reasoning.effort, anthropic as
	// a thinking budget derived from MaxTokens (see
	// effortThinkingBudget). A model that does not reason ignores
	// it.
	Thinking string // empty selects a format from the model ID; enabled/adaptive override it
	Effort   string
	// Timeout is the total per-request cap (http.Client.Timeout):
	// 0 = DefaultTotalTimeout. It is a backstop for a request that
	// never finishes at all; a slow-but-alive stream is governed
	// by IdleTimeout instead, so a larger total is safe.
	Timeout time.Duration
	// IdleTimeout is the silence cap while streaming: if no SSE
	// data line arrives for this long, the stream is treated as stalled
	// and aborted with ErrIdleTimeout (retryable, like a cut-off).
	// 0 = DefaultIdleTimeout.
	IdleTimeout time.Duration
	// PromptCacheKey is a stable per-session routing hint for prefix
	// caching: chat completions and Responses requests send it as
	// prompt_cache_key, the session id, the same value on every
	// request of the session. Empty omits the field.
	PromptCacheKey string
	// PromptCacheRetention is an optional retention policy hint for
	// prefix caching (e.g. "in_memory" or "24h" for OpenAI; "1h" for
	// Anthropic). Empty omits the field.
	PromptCacheRetention string
	// DisablePromptCache opts out of Anthropic explicit cache_control
	// prompt-caching breakpoints (enabled by default in Anthropic mode).
	DisablePromptCache bool
	// Headers are extra request headers from the config file
	// (provider + model). Authorization, Content-Type, Accept and
	// x-api-key are never taken from here: auth is the client's job.
	Headers map[string]string
	HTTP    *http.Client `json:"-"`
}

// Clone returns an independent copy of c with all configuration fields copied
// and fresh request-trace state (zero traceMu, nil previousTrace). It avoids
// copying sync.Mutex by value so derived clients (approval review, subagents)
// never share or overwrite the parent's previousTrace.
func (c *Client) Clone() *Client {
	if c == nil {
		return nil
	}
	out := &Client{
		BaseURL:              c.BaseURL,
		APIKey:               c.APIKey,
		Provider:             c.Provider,
		Model:                c.Model,
		API:                  c.API,
		MaxTokens:            c.MaxTokens,
		Thinking:             c.Thinking,
		Effort:               c.Effort,
		Timeout:              c.Timeout,
		IdleTimeout:          c.IdleTimeout,
		PromptCacheKey:       c.PromptCacheKey,
		PromptCacheRetention: c.PromptCacheRetention,
		DisablePromptCache:   c.DisablePromptCache,
	}
	if len(c.SamplingParams) > 0 {
		out.SamplingParams = make(map[string]any, len(c.SamplingParams))
		for k, v := range c.SamplingParams {
			out.SamplingParams[k] = v
		}
	}
	if len(c.Headers) > 0 {
		out.Headers = make(map[string]string, len(c.Headers))
		for k, v := range c.Headers {
			out.Headers[k] = v
		}
	}
	if c.HTTP != nil {
		copied := *c.HTTP
		out.HTTP = &copied
	}
	return out
}

// CloneWithCacheKey returns an independent copy of c with PromptCacheKey set
// to key and fresh request-trace state.
func (c *Client) CloneWithCacheKey(key string) *Client {
	out := c.Clone()
	if out != nil {
		out.PromptCacheKey = key
	}
	return out
}

// OutputTokenLimit reports the output reservation actually sent by this client.
// Zero means the provider chooses its own limit.
func (c *Client) OutputTokenLimit() int {
	if c.MaxTokens > 0 {
		return c.MaxTokens
	}
	if c.Mode() == "anthropic" {
		return defaultAnthropicMaxTokens
	}
	return 0
}

// Mode returns the normalised API mode.
func (c *Client) Mode() string {
	switch strings.ToLower(strings.TrimSpace(c.API)) {
	case "responses":
		return "responses"
	case "anthropic":
		return "anthropic"
	case "gemini", "google-generative-ai":
		return "gemini"
	}
	return "chat"
}

// ProviderName returns a short display name for the base URL host,
// used in the "real price unverified" label. Unknown hosts are shown
// as-is.
func (c *Client) ProviderName() string {
	host := strings.TrimSpace(c.BaseURL)
	if u, err := url.Parse(host); err == nil && u.Host != "" {
		host = u.Host
	}
	switch {
	case strings.Contains(host, "openconsole"):
		return "OpenConsole"
	case strings.Contains(host, "intern-ai"):
		return "Discovery"
	case strings.Contains(host, "generativelanguage.googleapis.com"):
		return "Google Gemini"
	default:
		return host
	}
}

// endpoint normalises baseURL to .../v1/chat/completions,
// .../v1/responses, .../v1/messages, or Gemini streamGenerateContent.
func (c *Client) endpoint() string {
	if c.Mode() == "gemini" {
		return geminiEndpoint(c.BaseURL, c.Model)
	}
	base := endpoint.Base(c.BaseURL)
	switch c.Mode() {
	case "responses":
		return base + "/responses"
	case "anthropic":
		return base + "/messages"
	}
	return base + "/chat/completions"
}

func (c *Client) httpClient() *http.Client {
	client := &http.Client{Timeout: c.totalTimeout()}
	if c.HTTP != nil {
		copied := *c.HTTP
		client = &copied
	}
	// Redirects can move custom credential headers to another destination.
	// Require the configured API endpoint to answer directly.
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	return client
}

// PostProvider sends an already prepared investigation request through this
// client's transport and cookie jar, with the same endpoint and redirect policy.
func (c *Client) PostProvider(ctx context.Context, header http.Header, body []byte) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint(), bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	if header != nil {
		req.Header = header.Clone()
	}
	req.Header.Set("User-Agent", buildinfo.UserAgent())
	return c.httpClient().Do(req)
}

// DefaultTotalTimeout is the per-request backstop when the model
// sets no timeoutSeconds. The idle guard catches a truly stuck stream
// within 60s, so a larger total is safe — it only fires on a request
// that never finishes at all.
const DefaultTotalTimeout = 1800 * time.Second

// DefaultIdleTimeout is the silence cap when the model sets no
// idleTimeoutSeconds: 60s with no SSE data means the stream stalled.
const DefaultIdleTimeout = 60 * time.Second

func (c *Client) totalTimeout() time.Duration {
	if c.Timeout <= 0 {
		return DefaultTotalTimeout
	}
	return c.Timeout
}

func (c *Client) idleTimeout() time.Duration {
	if c.IdleTimeout <= 0 {
		return DefaultIdleTimeout
	}
	return c.IdleTimeout
}

// ErrIdleTimeout is returned by Stream when a streaming response
// produces no SSE data for the idle timeout: the model stopped
// sending data mid-reply. It is a cut-off, not a cancellation:
// IsRetryable reports true, so streamStep discards the partial
// reply and replays the call. It is distinct from
// context.DeadlineExceeded (the total-timeout backstop, and the
// user aborting), which stays non-retryable.
var ErrIdleTimeout = errors.New("llm stream idle timeout")

func (c *Client) doPost(ctx context.Context, body []byte) (*http.Response, context.CancelFunc, error) {
	return c.doPostHeaders(ctx, body, nil, true)
}

// doPostHeaders is doPost plus extra headers and an auth switch.
// withBearer sets the Authorization header; the Anthropic mode
// passes false for api.anthropic.com, which reads x-api-key instead.
// It returns the request context's cancel func: the caller owns cancel
// and must run it before closing the body, after consuming the stream.
// On any error, cancel has already been called and nil is returned.
func (c *Client) doPostHeaders(ctx context.Context, body []byte, headers map[string]string, withBearer bool) (*http.Response, context.CancelFunc, error) {
	// An already-cancelled context cannot dispatch an HTTP request. Check it
	// before creating durable evidence of a potentially billable attempt.
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	// Construct the HTTP request before advancing traceRequest / previousTrace
	// so malformed endpoints never pollute client prefix-tracking state.
	reqCtx, cancel := context.WithCancel(ctx)
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, c.endpoint(), bytes.NewReader(body))
	if err != nil {
		cancel()
		return nil, nil, err
	}
	if err := c.traceRequest(ctx, body); err != nil {
		cancel()
		suppressRequestTrace(ctx)
		abortRequestTrace(ctx)
		return nil, nil, err
	}
	req.Header.Set("User-Agent", buildinfo.UserAgent())
	req.Header.Set("Content-Type", "application/json")
	if withBearer {
		req.Header.Set("Authorization", "Bearer "+c.APIKey)
	}
	for k, v := range c.Headers {
		switch strings.ToLower(k) {
		case "authorization", "content-type", "accept", "x-api-key", "x-goog-api-key":
			continue
		}
		req.Header.Set(k, v)
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	req.Header.Set("Accept", "text/event-stream")

	// Race response headers against the idle timeout using time.AfterFunc
	// and a 3-state CAS (0=waiting, 1=headers received, 2=idle fired) so
	// resp.Body can never leak and parent ctx cancellation always wins over
	// ErrIdleTimeout.
	idle := c.idleTimeout()
	var state atomic.Int32
	idleTimer := time.AfterFunc(idle, func() {
		if state.CompareAndSwap(0, 2) {
			cancel()
		}
	})
	resp, err := c.httpClient().Do(req)
	idleTimer.Stop()
	if err != nil {
		state.CompareAndSwap(0, 1)
		cancel()
		if ctx.Err() != nil {
			return nil, nil, ctx.Err()
		}
		if state.Load() == 2 {
			return nil, nil, fmt.Errorf("%w: no response headers for %s from model %q", ErrIdleTimeout, idle, c.Model)
		}
		return nil, nil, err
	}
	if !state.CompareAndSwap(0, 1) {
		if resp != nil && resp.Body != nil {
			_ = resp.Body.Close()
		}
		cancel()
		if ctx.Err() != nil {
			return nil, nil, ctx.Err()
		}
		return nil, nil, fmt.Errorf("%w: no response headers for %s from model %q", ErrIdleTimeout, idle, c.Model)
	}
	traceResponseHeaders(ctx, resp)
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		defer resp.Body.Close()
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<10))
		cancel()
		return nil, nil, &APIError{
			StatusCode: resp.StatusCode,
			Status:     resp.Status,
			Body:       strings.TrimSpace(string(b)),
			RetryAfter: parseRetryAfter(resp.Header.Get("Retry-After")),
		}
	}
	return resp, cancel, nil
}

// Chat is a non-streaming convenience wrapper around Stream.
func (c *Client) Chat(ctx context.Context, messages []Message, tools []ToolDef, onText func(string)) (Message, Usage, error) {
	var msg Message
	var usage Usage
	err := c.Stream(ctx, messages, tools, func(text string) {
		if onText != nil {
			onText(text)
		}
	}, func(m Message, u Usage) {
		msg = m
		usage = u
	}, nil)
	return msg, usage, err
}

// Stream dispatches to the selected API mode. onThinking, when
// non-nil, receives the model's thinking deltas as they stream
// (reasoning_content in chat, reasoning summary/text deltas in
// Responses, thinking_delta in Anthropic, thought parts in Gemini).
// Thinking is display-only: it is never part of the returned message's
// Content, and signatures / encrypted_content are never passed through it.
func (c *Client) Stream(ctx context.Context, messages []Message, tools []ToolDef, onText func(string), onDone func(Message, Usage), onThinking func(string)) (err error) {
	ctx, finish := startRequestTrace(ctx)
	defer func() { finish(err) }()
	streamCtx, cancelStream := context.WithCancel(ctx)
	defer cancelStream()
	var thinkErr atomic.Pointer[ReasoningLoopError]
	var rg reasoningLoopGuard
	innerThinking := onThinking
	onThinking = func(s string) {
		if thinkErr.Load() != nil {
			return
		}
		if re := rg.feed(s); re != nil {
			thinkErr.Store(re)
			cancelStream()
			return
		}
		if innerThinking != nil {
			innerThinking(s)
		}
	}
	done := onDone
	onDone = func(m Message, u Usage) {
		if thinkErr.Load() != nil {
			return
		}
		u.normalize()
		if done != nil {
			done(m, u)
		}
	}
	if c.APIKey == "" {
		return fmt.Errorf("missing API key: set OPENAI_API_KEY")
	}
	if err := CheckRequestVideoCap(messages); err != nil {
		return err
	}
	if mode := c.Mode(); mode != "chat" {
		for _, m := range messages {
			if len(m.Videos) > 0 {
				return fmt.Errorf("video attachments are not supported with api %q: use api \"chat\" for video input", mode)
			}
		}
	}
	switch c.Mode() {
	case "responses":
		err = c.streamResponses(streamCtx, messages, tools, onText, onDone, onThinking)
	case "anthropic":
		err = c.streamAnthropic(streamCtx, messages, tools, onText, onDone, onThinking)
	case "gemini":
		err = c.streamGemini(streamCtx, messages, tools, onText, onDone, onThinking)
	default:
		err = c.streamChat(streamCtx, messages, tools, onText, onDone, onThinking)
	}
	if re := thinkErr.Load(); re != nil {
		return re
	}
	return err
}

func isStructuralSamplingKey(k string) bool {
	switch strings.ToLower(k) {
	case "model", "messages", "tools", "tool_choice", "stream",
		"stream_options", "max_tokens", "max_completion_tokens",
		"max_output_tokens", "input", "instructions", "store", "system",
		"prompt_cache_key", "prompt_cache_retention",
		"reasoning", "reasoning_effort":
		return true
	default:
		return false
	}
}

// mergeSamplingParams merges free-form sampling parameters
// (temperature, top_p, ...) into an already-marshalled JSON object request body
// by splicing sorted allowed entries directly before the closing '}'.
// Structural keys are never overridden, and existing body bytes (including
// >53-bit integers and multi-megabyte attachments) are never re-parsed.
func mergeSamplingParams(body []byte, params map[string]any) ([]byte, error) {
	if len(params) == 0 {
		return body, nil
	}
	allowed := make([]string, 0, len(params))
	for k := range params {
		if !isStructuralSamplingKey(k) {
			allowed = append(allowed, k)
		}
	}
	if len(allowed) == 0 {
		return body, nil
	}
	trimmed := bytes.TrimSpace(body)
	if len(trimmed) < 2 || trimmed[0] != '{' || trimmed[len(trimmed)-1] != '}' {
		return nil, fmt.Errorf("mergeSamplingParams: request body must be a JSON object")
	}
	slices.Sort(allowed)

	// Serialize allowed entries into a small buffer first so errors never
	// allocate a copy of a multi-megabyte body.
	var suffix bytes.Buffer
	needComma := len(bytes.TrimSpace(trimmed[1:len(trimmed)-1])) > 0
	for _, k := range allowed {
		kb, err := json.Marshal(k)
		if err != nil {
			return nil, err
		}
		vb, err := json.Marshal(params[k])
		if err != nil {
			return nil, err
		}
		if needComma {
			suffix.WriteByte(',')
		}
		suffix.Write(kb)
		suffix.WriteByte(':')
		suffix.Write(vb)
		needComma = true
	}
	suffix.WriteByte('}')

	out := make([]byte, 0, len(trimmed)-1+suffix.Len())
	out = append(out, trimmed[:len(trimmed)-1]...)
	out = append(out, suffix.Bytes()...)
	return out, nil
}

func (c *Client) postStreamRequest(ctx context.Context, payload any) (*http.Response, context.CancelFunc, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, nil, err
	}
	body, err = mergeSamplingParams(body, c.SamplingParams)
	if err != nil {
		return nil, nil, err
	}
	return c.doPost(ctx, body)
}
