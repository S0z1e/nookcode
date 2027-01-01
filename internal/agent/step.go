package agent

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"nook/internal/llm"
)

type streamedStep struct {
	assistant llm.Message
	usage     llm.Usage
	spent     llm.Usage
	attempts  int
}

// maxLLMAttempts returns the per-step LLM attempt budget. The config file
// validates 0-20; clamp here too so a programmatic Config cannot retry
// without bound.
func (c *Config) maxLLMAttempts() int {
	if c.MaxLLMAttempts <= 0 {
		return 4
	}
	return min(c.MaxLLMAttempts, 20)
}

// dnsNotFoundMaxAttempts bounds retries of a DNS "no such host" failure. A
// typo'd or dead hostname never resolves, so it must not consume the full
// maxLLMAttempts budget (up to 20 attempts). On macOS, however, a brief offline
// period (Wi-Fi switch, VPN reconnect, wake from sleep) also surfaces as
// net.DNSError{IsNotFound: true}, so it keeps the default 4-attempt budget
// (2s, 4s, 8s of backoff) instead of failing fast.
const dnsNotFoundMaxAttempts = 4

// connectionRefusedMaxAttempts bounds retries of a refused TCP dial: exactly
// one retry, so a provider restart or proxy auto-start race can recover,
// while a stopped local proxy still fails after one short backoff instead of
// consuming the full maxLLMAttempts budget.
const connectionRefusedMaxAttempts = 2

// maxRetryWaitPerStep bounds the cumulative retry sleep within one step.
// Each delay is already capped at 60s, but a provider answering every
// attempt with a long Retry-After could otherwise keep a step asleep for
// ~19 minutes at maxLLMAttempts=20, which reads as a hang. Three minutes
// leaves room for several long hints (or the full default backoff many
// times over) while failing with a clear error instead of sleeping on.
const maxRetryWaitPerStep = 3 * time.Minute

// Per-turn retry budget. The per-step caps above reset every step, so a
// turn whose steps keep failing transiently (or, once empty-reply
// re-prompting lands, alternating empty replies with transient errors)
// could multiply them: 50 steps x 20 attempts is 1000 provider calls and
// 50 x 3m of retry sleep. runTask therefore installs a turnRetryBudget in
// the turn context, shared by every streamStep in the turn — main steps,
// in-turn compaction, overflow re-requests and the grace call alike.
// Calls outside a turn (manual Compact) carry no budget and keep only the
// per-step caps; delegated workers run their own Run in their own process
// and get a fresh budget sized by their own step cap.
//
// The attempt cap is one attempt per allowed step plus a fixed retry
// allowance, so a normal 50-step turn (50 attempts, plus a few compaction
// or grace calls) never approaches it, while retry storms across steps
// stop at steps+40 total provider calls (90 by default) instead of
// steps*maxLLMAttempts. The wait cap bounds cumulative retry sleep for
// the whole turn at 10 minutes. A programmatic MaxSteps < 0 (unlimited
// steps) installs no turn budget: the caller explicitly opted out of
// per-turn bounds.
const (
	turnRetryAttemptAllowance = 40
	maxRetryWaitPerTurn       = 10 * time.Minute
)

// turnAttemptCap is the per-turn provider-attempt cap for this Config, or
// 0 when steps are unlimited (no turn budget).
func (c *Config) turnAttemptCap() int {
	steps, limited := c.EffectiveMaxSteps()
	if !limited {
		return 0
	}
	return steps + turnRetryAttemptAllowance
}

type turnRetryBudget struct {
	mu          sync.Mutex
	maxAttempts int
	attempts    int
	maxWait     time.Duration
	waited      time.Duration
}

type turnRetryBudgetKey struct{}

// withTurnRetryBudget returns ctx carrying a fresh per-turn budget. A
// non-positive maxAttempts installs nothing (unlimited steps).
func withTurnRetryBudget(ctx context.Context, maxAttempts int) context.Context {
	if maxAttempts <= 0 {
		return ctx
	}
	b := &turnRetryBudget{maxAttempts: maxAttempts, maxWait: maxRetryWaitPerTurn}
	return context.WithValue(ctx, turnRetryBudgetKey{}, b)
}

func turnRetryBudgetFrom(ctx context.Context) *turnRetryBudget {
	b, _ := ctx.Value(turnRetryBudgetKey{}).(*turnRetryBudget)
	return b
}

// claimAttempt records one provider attempt, reporting false when the
// turn attempt cap is already reached.
func (b *turnRetryBudget) claimAttempt() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.attempts >= b.maxAttempts {
		return false
	}
	b.attempts++
	return true
}

// reserveRetry checks, before sleeping, that the turn budget still has
// room for the next attempt and for delay more cumulative retry sleep,
// and reserves the sleep. It returns a short reason when refused.
func (b *turnRetryBudget) reserveRetry(delay time.Duration) (bool, string) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.attempts >= b.maxAttempts {
		return false, fmt.Sprintf("turn LLM attempt budget exceeded (%d attempts this turn)", b.maxAttempts)
	}
	if b.waited+delay > b.maxWait {
		return false, fmt.Sprintf("turn retry wait budget exceeded (%s of %s already waited this turn, next retry in %s)", b.waited, b.maxWait, delay)
	}
	b.waited += delay
	return true, ""
}

// refundWait returns a reserved sleep that never happened (cancelled).
func (b *turnRetryBudget) refundWait(delay time.Duration) {
	b.mu.Lock()
	b.waited -= delay
	b.mu.Unlock()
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
// When the provider supplies Retry-After, the delay is
// min(max(retryAfter, cappedBackoff), 60s): a short Retry-After never
// shortens a longer exponential backoff, and long ones cap at 60s.
func retryDelay(attempt int, retryAfter time.Duration) time.Duration {
	// Clamp before shifting: a programmatic MaxLLMAttempts has no config
	// validation cap, and 1<<attempt overflows to a negative delay for
	// large attempts, which would busy-loop.
	d := 16 * time.Second
	if attempt < 4 {
		d = time.Duration(1<<uint(max(attempt, 1))) * time.Second
	}
	if retryAfter <= 0 {
		return d
	}
	d = max(d, retryAfter)
	if d > 60*time.Second {
		return 60 * time.Second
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
	// budget only ever shrinks: a failure class with a small cap (refused,
	// DNS) bounds the whole step, so a flapping gateway alternating error
	// classes cannot resurrect the full attempt budget.
	budget := attempts
	var waited time.Duration
	turn := turnRetryBudgetFrom(ctx)
	for attempt := 1; attempt <= attempts; attempt++ {
		if turn != nil && !turn.claimAttempt() {
			// A previous step (or compaction) already spent the turn's
			// attempt allowance; do not call the provider again.
			if err != nil {
				return attempt - 1, spent, fmt.Errorf("turn LLM attempt budget exceeded (%d attempts this turn): %w", turn.maxAttempts, err)
			}
			return attempt - 1, spent, fmt.Errorf("turn LLM attempt budget exceeded (%d attempts this turn)", turn.maxAttempts)
		}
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
		if llm.IsDNSFailure(err) {
			budget = min(budget, dnsNotFoundMaxAttempts)
		}
		if llm.IsConnectionRefused(err) {
			budget = min(budget, connectionRefusedMaxAttempts)
		}
		retry := !doneSeen && !contextOverflow && ctx.Err() == nil && llm.IsRetryable(err) && attempt < budget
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
		if waited+delay > maxRetryWaitPerStep {
			return attempt, spent, fmt.Errorf("retry wait budget exceeded (%s of %s already waited this step, next retry in %s): %w", waited, maxRetryWaitPerStep, delay, err)
		}
		if turn != nil {
			if ok, reason := turn.reserveRetry(delay); !ok {
				return attempt, spent, fmt.Errorf("%s: %w", reason, err)
			}
		}
		c.emit(Event{Kind: EventStepRetry, Text: fmt.Sprintf("%s failed (attempt %d/%d): %v; retrying in %s", operation, attempt, budget, err, delay), RetryAttempt: attempt + 1})
		if !c.sleep(ctx, delay) {
			if turn != nil {
				turn.refundWait(delay)
			}
			if ctx.Err() != nil {
				return attempt, spent, ctx.Err()
			}
			return attempt, spent, err
		}
		waited += delay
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
	for {
		request := initialView
		if compactions > 0 || request == nil {
			request = c.promptView(history)
		}
		if nudge != "" {
			request = append(request[:len(request):len(request)], llm.Message{
				Role:    "user",
				Kind:    "runaway_nudge",
				Content: nudge,
			})
		}
		result, err := c.streamVisibleStep(ctx, request, c.eagerTools(), 0)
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
		if compactErr != nil {
			return result, request, history, compactions > 0, fmt.Errorf("emergency compaction after context overflow: %w (original: %v)", compactErr, err)
		}
		history = compacted
	}
}
