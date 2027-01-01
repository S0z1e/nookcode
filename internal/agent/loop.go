package agent

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"nook/internal/checkpoint"
	"nook/internal/llm"
	"nook/internal/toolargs"
	"nook/internal/tools"
	"nook/internal/verification"
)

func ToolDefs() []llm.ToolDef { return tools.Defs() }

func (c *Config) validateArgs(name, args string) error {
	eager, deferred := c.toolLists()
	for _, defs := range [][]llm.ToolDef{eager, deferred} {
		for _, def := range defs {
			if def.Function.Name == name {
				return toolargs.Validate(def.Function.Parameters, args)
			}
		}
	}
	return fmt.Errorf("tool %s not offered in this turn", name)
}

// toolOffered reports whether name is in the turn's offered tool list.
func toolOffered(defs []llm.ToolDef, name string) bool {
	for _, d := range defs {
		if d.Function.Name == name {
			return true
		}
	}
	return false
}

func isTruncatedFinish(reason string) bool {
	return reason == "length" || reason == "max_tokens" || reason == "incomplete"
}

// Run executes one user turn. It appends messages to the session store
// and returns the assistant's final text, total tokens used, and error.
func (c *Config) Run(ctx context.Context, history []llm.Message) (string, llm.Usage, error) {
	var task string
	for i := len(history) - 1; i >= 0; i-- {
		if m := history[i]; m.Role == "user" && (m.Kind == "task" || m.Kind == "") {
			task = m.Content
			break
		}
	}
	return c.RunTask(ctx, history, task)
}

// RunTask takes the user's original task separately from agent history so
// context hooks and compaction cannot change the authority used by the reviewer.
func (c *Config) RunTask(ctx context.Context, history []llm.Message, task string) (string, llm.Usage, error) {
	return c.runTask(ctx, history, approvalIntent{Task: task})
}

func (c *Config) runTask(ctx context.Context, history []llm.Message, reviewIntent approvalIntent) (text string, runUsage llm.Usage, runErr error) {
	// One per-turn retry budget shared by every LLM call in this Run
	// (steps, in-turn compaction, grace call); see turnRetryBudget.
	ctx = withTurnRetryBudget(ctx, c.turnAttemptCap())
	defer func() { c.background = nil }()
	c.stepID = ""
	c.persistErr = nil
	c.persistErrEmitted = false
	c.LastTerminalReason = ""
	c.LastTaskOutcome = ""
	c.verifier = nil
	for _, m := range history {
		if m.Kind == "checkpoint" {
			if _, err := checkpoint.Decode([]byte(m.Content)); err != nil {
				c.LastTerminalReason = TerminalError
				err = fmt.Errorf("invalid historical checkpoint: %w", err)
				c.emit(Event{Kind: EventError, Err: err, TerminalReason: TerminalError})
				return "", llm.Usage{}, err
			}
		}
	}
	if c.Verification != nil && len(c.Verification.Required) > 0 {
		if err := c.Verification.Validate(); err != nil {
			c.LastTerminalReason = TerminalError
			c.emit(Event{Kind: EventError, Err: err, TerminalReason: TerminalError})
			return "", llm.Usage{}, err
		}
		c.verifier = &verificationRun{policy: c.Verification, latest: map[string]verification.Evidence{}}
	}
	defer func() {
		if c.persistErr != nil {
			runErr = c.persistErr
			c.LastTerminalReason = TerminalError
			if !c.persistErrEmitted {
				c.emit(Event{Kind: EventError, Err: runErr, Text: text, Usage: runUsage, TerminalReason: TerminalError})
			}
		}
	}()
	defer func() {
		if c.background != nil {
			c.settleBackgroundSubtasks(nil)
			c.addObservedUsage(&runUsage, c.background.usage)
			c.background = nil
		}
		// Messages the turn could not act on stay in history for the next one.
		c.collectChildMessages(nil)
	}()

	steps, hasCap := c.EffectiveMaxSteps()
	guidanceState := c.newGuidanceTurn()
	msgs := append([]llm.Message{{Role: "system", Content: c.systemPrompt() + verificationInstructions(c.Verification)}}, history...)
	if guidanceState != nil {
		msgs = guidanceState.restoreHistory(msgs)
	}
	t := &taskRun{
		c:              c,
		ctx:            ctx,
		reviewIntent:   reviewIntent,
		guidance:       guidanceState,
		msgs:           msgs,
		warnOnDoomLoop: c.Headless && (c.ConfirmContinuation == nil || c.DenyInsteadOfPrompt),
	}

	c.progress = &turnProgress{ctx: ctx, jobs: make(map[string]bool)}
	defer func() { c.progress = nil }()
	if err := c.reconcileJobDeliveries(); err != nil {
		return t.fail(TerminalError, err)
	}
	if c.Exec != nil {
		for _, job := range c.Exec.Jobs() {
			if !job.Delivered() {
				t.pending = append(t.pending, pendingJob{job: job})
			} else {
				c.progress.jobs[job.ID] = true
			}
		}
	}

	for step := 0; !hasCap || step < steps; step++ {
		canContinue := !hasCap || step+1 < steps
		t.receiveSteering(false, nil)
		t.msgs = c.collectBackgroundSubtasks(t.msgs)
		t.msgs = c.collectChildMessages(t.msgs)
		t.msgs, t.pending = c.collectFinishedJobs(t.msgs, t.pending)
		if c.persistErr != nil {
			return t.lastText, t.total, c.persistErr
		}
		if t.guidance != nil {
			t.msgs = t.guidance.refreshRoot(ctx, c, t.msgs)
		}
		if c.persistErr != nil {
			return t.lastText, t.total, c.persistErr
		}
		if err := t.maybeCompact(); err != nil {
			return t.lastText, t.total, err
		}

		// Capture the searched-deferred set at request start so the gate
		// judges this response against schemas the model had already seen,
		// not ones a tool_search in the same response is about to return.
		c.syncMCPToolRegistry()
		t.searchedAtRequest = c.searchedDeferredSnapshot()
		result, apiMsgs, msgsAfterStep, compacted, err := c.streamTurnStep(ctx, t.msgs, t.promptView(), t.guidance, &t.total)
		if compacted || len(msgsAfterStep) != len(t.msgs) {
			t.viewCache.invalidate()
		}
		t.msgs = msgsAfterStep
		assistant, usage, attempts := result.assistant, result.usage, result.attempts
		if err != nil {
			wrapped := fmt.Errorf("step %d: %w", step+1, err)
			if attempts > 1 {
				wrapped = fmt.Errorf("step %d: %w (after %d attempts)", step+1, err, attempts)
			}
			if len(t.pending) > 0 {
				_, _ = c.drainPending(ctx, t.msgs, t.pending)
			}
			reason := TerminalError
			if ctx.Err() != nil {
				reason = TerminalAbort
			} else {
				t.lastText = stoppedReport(t.lastText, wrapped)
			}
			return t.fail(reason, wrapped)
		}

		var offeredGuidance map[llm.GuidanceCursor]bool
		if t.guidance != nil {
			t.guidance.unread = nil
			offeredGuidance = guidanceOffers(apiMsgs)
		}
		c.LastPromptTokens = usage.PromptTokens
		c.lastPromptEstimate = estimatePromptTokens(apiMsgs, c.eagerTools())
		if usage.PromptTokens > 0 && c.compactThrash.verify(usage.PromptTokens, c.contextBudget()) {
			c.emit(Event{
				Kind: EventNotice,
				Text: fmt.Sprintf("Context remained at %d/%d tokens after compaction (budget %d); suspending auto-compaction until context changes significantly.", usage.PromptTokens, c.ContextLimit, c.contextBudget()),
			})
		}
		t.lastText = assistant.Content

		beforeCollection := len(t.msgs)
		t.msgs, t.pending = c.collectFinishedJobs(t.msgs, t.pending)
		collectedAfterResponse := len(t.msgs) > beforeCollection
		if c.persistErr != nil {
			return t.lastText, t.total, c.persistErr
		}
		assistantIdx := len(t.msgs)
		t.msgs = append(t.msgs, assistant)
		c.persist(assistant)
		if c.persistErr != nil {
			return t.lastText, t.total, c.persistErr
		}
		if isTruncatedFinish(assistant.FinishReason) {
			return t.fail(TerminalOutputLimit, fmt.Errorf("model output stopped at its token limit (%s); response is incomplete", assistant.FinishReason))
		}
		if canContinue && t.receiveSteering(false, assistant.ToolCalls) {
			continue
		}
		if c.persistErr != nil {
			return t.lastText, t.total, c.persistErr
		}

		if len(assistant.ToolCalls) == 0 {
			done, breakToCap, err := t.settleNoToolCalls(assistant, canContinue, collectedAfterResponse)
			if done {
				return t.lastText, t.total, err
			}
			if breakToCap {
				break
			}
			continue
		}

		if handled, finished, err := t.waitPendingStop(assistant.ToolCalls); handled {
			if finished {
				return t.lastText, t.total, err
			}
			continue
		}

		batchStart := len(t.msgs)
		for i := range assistant.ToolCalls {
			t.maybeStartReadOnlyPrefetch(assistant.ToolCalls, i)
			action, err := t.executeToolCall(&assistant, assistantIdx, i, offeredGuidance, canContinue)
			if action == toolAbortTurn {
				t.stopReadOnlyPrefetch()
				return t.lastText, t.total, err
			}
			if action == toolBreakBatch {
				break
			}
		}
		t.stopReadOnlyPrefetch()
		// Only a batch that actually executed a tool successfully counts as
		// progress: denied, skipped, deferred or failed calls must not reset
		// the consecutive empty-reply counter.
		if toolBatchMadeProgress(t.msgs[batchStart:]) {
			t.emptyReplyRetries = 0
		}

		if ctx.Err() == nil {
			if stopped, err := t.drainIfBlocked(false); stopped {
				return t.lastText, t.total, err
			}
		}
	}

	return t.finishStepCap(steps)
}

// graceClosingInstruction formats the final user message appended for a grace
// call. Keeping closing instructions in the appended user message (rather than
// mutating msgs[0] or stripping the eager tools) preserves the live prompt KV cache.
func graceClosingInstruction(instruction string, isWorker bool) string {
	text := strings.TrimSpace(instruction)
	if isWorker {
		workerNote := "No tools are available for this final response. Answer concisely from the gathered context and return your findings to the parent."
		if text == "" {
			text = workerNote
		} else {
			text += "\n" + workerNote
		}
	}
	if !strings.Contains(strings.ToLower(text), "do not call") {
		if text == "" {
			text = "Do not call any tools; reply with final plain text only."
		} else {
			text += "\nDo not call any tools; reply with final plain text only."
		}
	} else {
		text += " Reply with final plain text only."
	}
	return text
}

// graceCall makes one final wrap-up call after the step cap (or a blocked turn).
// It keeps msgs[0] and the eager tool list immutable to preserve the warm prompt KV cache,
// instructs the model in the appended user message not to call tools, and never
// executes any tool calls returned in the response.
func (c *Config) graceCall(ctx context.Context, msgs []llm.Message, instruction string, guidanceState *guidanceTurn) (string, llm.Usage, error) {
	if c.persistErr != nil {
		return "", llm.Usage{}, c.persistErr
	}
	graceCtx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()
	instructionMsg := llm.Message{Role: "user", Kind: "grace", Content: graceClosingInstruction(instruction, c.worker != nil)}
	graceMsgs := append(msgs[:len(msgs):len(msgs)], instructionMsg)
	var total llm.Usage
	if c.ContextLimit > 0 && c.contextTokens(c.promptView(graceMsgs), c.eagerTools()) >= c.contextBudget() {
		compacted, u, err := c.compactInLoop(graceCtx, msgs, &checkpointPreparation{guidance: guidanceState, closing: &instructionMsg})
		c.addObservedUsage(&total, u)
		c.emit(Event{Kind: EventStepUsage, Usage: u})
		if err != nil {
			return "", total, err
		}
		graceMsgs = append(compacted, instructionMsg)
		if !c.checkpointContextFits(graceMsgs, c.eagerTools()) {
			return "", total, errors.New("grace call does not fit the context budget")
		}
	}
	apiMsgs := c.promptView(graceMsgs)
	// Bound grace calls to a single attempt without mutating c.MaxLLMAttempts.
	result, err := c.streamVisibleStep(graceCtx, apiMsgs, c.eagerTools(), 1)
	final, usage, spent := result.assistant, result.usage, result.spent
	c.addObservedUsage(&total, spent)
	if usage.PromptTokens > 0 {
		c.LastPromptTokens = usage.PromptTokens
		c.lastPromptEstimate = estimatePromptTokens(apiMsgs, c.eagerTools())
	}
	c.emit(Event{Kind: EventStepUsage, Usage: spent})
	if err != nil {
		return "", total, err
	}
	if strings.TrimSpace(final.Content) == "" || len(final.ToolCalls) > 0 || isTruncatedFinish(final.FinishReason) {
		return "", total, errors.New("grace call produced no final answer")
	}
	if c.Session != nil {
		if len(graceMsgs) >= 2 && graceMsgs[len(graceMsgs)-2].Role == "assistant" {
			c.persist(instructionMsg)
			if c.persistErr != nil {
				return "", total, c.persistErr
			}
		}
		c.persist(final)
		if c.persistErr != nil {
			return "", total, c.persistErr
		}
	}
	return final.Content, total, nil
}

// stoppedReport gives callers a usable failure report even if the last tool-call
// response contained only whitespace. It makes no claims about work verification.
func stoppedReport(lastText string, err error) string {
	if strings.TrimSpace(lastText) != "" {
		return lastText
	}
	return fmt.Sprintf("The turn stopped before a final response: %v.\nNo final verification report was produced; completed actions have not been rolled back. Check the current state before resuming.", err)
}

// blockedGracePrompt builds the blocked turn's grace instruction from the
// blocked error and the last failed observations.
func blockedGracePrompt(blocked error, lastErrors []string) string {
	var b strings.Builder
	fmt.Fprintf(&b, "The task was blocked: %v. ", blocked)
	if len(lastErrors) > 0 {
		b.WriteString("The last errors were:\n")
		for _, e := range lastErrors {
			fmt.Fprintf(&b, "- %s\n", e)
		}
	}
	b.WriteString("Give a short summary: what was verified or completed, what failed and why, and what is left to do. Do not call any more tools.")
	return b.String()
}

// recordLastError keeps the last few failed observations for the blocked-grace
// summary, newest last, each capped so the prompt stays small.
func recordLastError(errs *[]string, obs string) {
	*errs = append(*errs, truncate(obs, 500))
	if len(*errs) > 3 {
		*errs = (*errs)[len(*errs)-3:]
	}
}
