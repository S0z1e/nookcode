package agent

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"nook/internal/llm"
)

type streamedStep struct {
	assistant llm.Message
	usage     llm.Usage
	spent     llm.Usage
	attempts  int
}

// maxLLMAttempts returns the per-step LLM attempt budget.
func (c *Config) maxLLMAttempts() int {
	if c.MaxLLMAttempts <= 0 {
		return 4
	}
	return c.MaxLLMAttempts
}

// maxFailedFixAttempts returns the consecutive-failure budget.
func (c *Config) maxFailedFixAttempts() int {
	if c.MaxFailedFixAttempts <= 0 {
		return DefaultMaxFailedFixAttempts
	}
	return c.MaxFailedFixAttempts
}

// retryDelay is the backoff before attempt `attempt+1`, after
// attempt `attempt` failed: exponential 2s, 4s, 8s, capped at 16s.
// A Retry-After delay from the provider replaces the backoff,
// capped at 60s.
func retryDelay(attempt int, retryAfter time.Duration) time.Duration {
	if retryAfter > 0 {
		if retryAfter > 60*time.Second {
			return 60 * time.Second
		}
		return retryAfter
	}
	d := time.Duration(1<<uint(attempt)) * time.Second
	if d > 16*time.Second {
		return 16 * time.Second
	}
	return d
}

// sleepCtx sleeps for d unless the context dies first.
func sleepCtx(ctx context.Context, d time.Duration) bool {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return true
	case <-ctx.Done():
		return false
	}
}

// streamStep wraps Client.Stream with bounded retries of transient
// LLM failures (a flapping gateway's 403/429/5xx, a dropped
// connection, a stream cut off mid-reply): one failed call must not
// end the turn. It returns the number of attempts used and the final
// error (nil on success).
func (c *Config) streamStep(ctx context.Context, operation string, maxAttempts int, apiMsgs []llm.Message, tools []llm.ToolDef, onText func(string), onDone func(llm.Message, llm.Usage), onThinking func(string), onRetry func()) (int, llm.Usage, error) {
	return c.streamStepWithClient(ctx, c.Client, operation, maxAttempts, apiMsgs, tools, onText, onDone, onThinking, onRetry)
}

func (c *Config) streamStepWithClient(ctx context.Context, client *llm.Client, operation string, maxAttempts int, apiMsgs []llm.Message, tools []llm.ToolDef, onText func(string), onDone func(llm.Message, llm.Usage), onThinking func(string), onRetry func()) (int, llm.Usage, error) {
	c.stepID = rand.Text()
	attempts := maxAttempts
	if attempts <= 0 {
		attempts = c.maxLLMAttempts()
	}
	var err error
	var spent llm.Usage
	for attempt := 1; attempt <= attempts; attempt++ {
		requestCtx := c.requestContext(ctx, operation, attempt, &spent)
		outputSeen := false
		doneSeen := false
		wrappedText := func(s string) {
			if onText != nil {
				outputSeen = true
				onText(s)
			}
		}
		wrappedDone := func(m llm.Message, u llm.Usage) {
			outputSeen = true
			doneSeen = true
			if onDone != nil {
				onDone(m, u)
			}
		}
		wrappedThinking := func(s string) {
			if onThinking != nil {
				outputSeen = true
				onThinking(s)
			}
		}
		err = client.Stream(requestCtx, apiMsgs, tools, wrappedText, wrappedDone, wrappedThinking)
		if c.persistErr != nil {
			return attempt, spent, c.persistErr
		}
		if err == nil {
			return attempt, spent, nil
		}
		contextOverflow := llm.IsContextLengthExceeded(err)
		retry := !doneSeen && !contextOverflow && ctx.Err() == nil && llm.IsRetryable(err) && attempt < attempts
		var protocolErr *llm.ProtocolError
		var runawayErr *llm.RunawayToolInputError
		var reasoningErr *llm.ReasoningLoopError
		if !doneSeen && (outputSeen || errors.As(err, &runawayErr) || errors.As(err, &reasoningErr)) && (retry || contextOverflow || errors.As(err, &protocolErr) || errors.As(err, &runawayErr) || errors.As(err, &reasoningErr)) {
			next := 0
			if retry {
				next = attempt + 1
			}
			c.emit(Event{Kind: EventStepDiscard, Text: fmt.Sprintf("LLM stream cut off after partial output (%v); discarding the partial reply", err), RetryAttempt: next})
			if onRetry != nil {
				onRetry()
			}
		}
		if !retry {
			return attempt, spent, err
		}
		delay := retryDelay(attempt, llm.RetryAfter(err))
		c.emit(Event{Kind: EventStepRetry, Text: fmt.Sprintf("%s failed (attempt %d/%d): %v; retrying in %s", operation, attempt, attempts, err, delay), RetryAttempt: attempt + 1})
		if !sleepCtx(ctx, delay) {
			return attempt, spent, err
		}
	}
	return attempts, spent, err
}

func (c *Config) streamVisibleStep(ctx context.Context, request []llm.Message, defs []llm.ToolDef, maxAttempts int) (result streamedStep, err error) {
	// Thinking is display-only and each attempt starts with a clean buffer.
	var thinking strings.Builder
	result.attempts, result.spent, err = c.streamStep(ctx, "LLM call", maxAttempts, request, defs, func(text string) {
		c.emit(Event{Kind: EventTextDelta, Text: text})
	}, func(message llm.Message, usage llm.Usage) {
		result.assistant, result.usage = message, usage
		if thinking.Len() > 0 {
			c.emit(Event{Kind: EventThinkingEnd, Text: thinking.String()})
		}
	}, func(text string) {
		thinking.WriteString(text)
		c.emit(Event{Kind: EventThinkingDelta, Text: text})
	}, thinking.Reset)
	return
}

// streamTurnStep compacts and rebuilds the request if the provider reports
// a context overflow despite the local estimate, and grants one nudged
// re-request when a streaming tool call's arguments degenerate into a loop.
func (c *Config) streamTurnStep(ctx context.Context, history, initialView []llm.Message, guidance *guidanceTurn, total *llm.Usage) (streamedStep, []llm.Message, []llm.Message, bool, error) {
	const maxOverflowCompactions = 2
	const maxRunawayRetries = 1
	compactions := 0
	runawayRetries := 0
	nudge := ""
	var retryView []llm.Message
	for {
		var request []llm.Message
		if retryView != nil {
			// Request-only truncated view: never assign it to history or msgsAfterStep.
			request = c.promptView(retryView)
		} else if compactions > 0 || initialView == nil {
			request = c.promptView(history)
		} else {
			request = initialView
		}
		if nudge != "" {
			request = append(request[:len(request):len(request)], llm.Message{
				Role:    "user",
				Kind:    "runaway_nudge",
				Content: nudge,
			})
		}
		result, err := c.streamVisibleStep(ctx, request, c.Tools, 0)
		c.addObservedUsage(total, result.spent)
		c.emit(Event{Kind: EventStepUsage, Usage: result.spent})
		var runaway *llm.RunawayToolInputError
		if errors.As(err, &runaway) && ctx.Err() == nil && c.persistErr == nil && runawayRetries < maxRunawayRetries {
			runawayRetries++
			nudge = fmt.Sprintf("Your previous %s tool call did not run because its arguments degenerated into repeated %q and the stream was stopped. Write the tool call again with the actual arguments needed for the task.", runaway.ToolName, runaway.Unit)
			continue
		}
		if !llm.IsContextLengthExceeded(err) || ctx.Err() != nil || c.persistErr != nil || compactions >= maxOverflowCompactions {
			return result, request, history, compactions > 0, err
		}
		compactions++
		prepare := &checkpointPreparation{guidance: guidance, skipFork: true}
		compacted, usage, compactErr := c.compactMessagesPrepared(ctx, history, true, prepare)
		c.addObservedUsage(total, usage)
		c.emit(Event{Kind: EventStepUsage, Usage: usage})
		if compactErr != nil && errors.Is(compactErr, errCompactionBudget) && ctx.Err() == nil && c.persistErr == nil {
			compacted, usage, compactErr = c.commitMinimalBudgetCheckpoint(ctx, history, usage, prepare, time.Now())
			c.addObservedUsage(total, usage)
		}
		if compactErr != nil {
			if errors.Is(compactErr, errCompactionBudget) && ctx.Err() == nil && c.persistErr == nil {
				// Last resort: retry this model call with a bounded standalone-message
				// view (no orphaned tool pairs, no bad checkpoint committed). Keep the
				// view request-only so history/t.msgs/transcript stay untouched.
				retryView = boundedRetryView(history, max(4096, (c.ContextLimit-c.Client.OutputTokenLimit())*3/4))
				c.emit(Event{Kind: EventNotice, Text: "Emergency compaction exceeded budget; retrying model call with a truncated in-memory context view (transcript unchanged)."})
				continue
			}
			return result, request, history, compactions > 0, fmt.Errorf("emergency compaction after context overflow: %w (original: %v)", compactErr, err)
		}
		retryView = nil
		history = compacted
	}
}

// boundedRetryView keeps the most recent standalone (non-tool-call) user and
// assistant messages within maxBytes so no orphaned tool call IDs are produced.
func boundedRetryView(history []llm.Message, maxBytes int) []llm.Message {
	if maxBytes <= 0 {
		maxBytes = 8192
	}
	perMsg := min(2048, maxBytes/8)
	var picked []llm.Message
	used := 0
	for i := len(history) - 1; i >= 0; i-- {
		m := history[i]
		keep := (m.Role == "user" && (m.Kind == "task" || m.Kind == "")) || (m.Role == "assistant" && len(m.ToolCalls) == 0 && m.Kind == "")
		if !keep {
			continue
		}
		body := boundExcerptBytes(m.Content, perMsg, "excerpt for retry view")
		if body == "" || used+len(body) > maxBytes {
			continue
		}
		m.Content = body
		picked = append(picked, m)
		used += len(body)
		if len(picked) >= 12 {
			break
		}
	}
	slices.Reverse(picked)
	return picked
}
