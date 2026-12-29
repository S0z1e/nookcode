package agent

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"nook/internal/approvalmode"
	"nook/internal/failureguard"
	"nook/internal/llm"
	"nook/internal/toolargs"
	"nook/internal/tools"
)

// taskRun holds the mutable per-turn state for one (*Config).runTask execution.
type taskRun struct {
	c                 *Config
	ctx               context.Context
	reviewIntent      approvalIntent
	guidance          *guidanceTurn
	msgs              []llm.Message
	viewCache         promptViewCache
	eagerSchemas      map[string]json.RawMessage
	deferredSchemas   map[string]json.RawMessage
	eagerCount        int
	deferredCount     int
	pending           []pendingJob
	total             llm.Usage
	lastText          string
	stopBlocks        int
	emptyReplyRetries int
	earlyFinishBlocks int
	warnOnDoomLoop    bool
	prefetch          *readOnlyPrefetch
}

type toolCallAction int

const (
	toolProceed toolCallAction = iota
	toolSkipNext
	toolBreakBatch
	toolAbortTurn
)

type toolExecOutcome struct {
	res               tools.ToolResult
	job               *tools.Job
	humanAnswer       *string
	subtaskPersistErr error
	background        *delegation
	promoted          bool
	err               error
}

func (t *taskRun) fail(reason TerminalReason, err error) (string, llm.Usage, error) {
	t.c.LastTerminalReason = reason
	t.c.emit(Event{Kind: EventError, Err: err, Text: t.lastText, Usage: t.total, TerminalReason: reason})
	return t.lastText, t.total, err
}

func (t *taskRun) failWithOutcome(reason TerminalReason, outcome TaskOutcome, err error) (string, llm.Usage, error) {
	t.c.LastTerminalReason = reason
	t.c.emit(Event{Kind: EventError, Err: err, Text: t.lastText, Usage: t.total, TerminalReason: reason, TaskOutcome: outcome})
	return t.lastText, t.total, err
}

func (t *taskRun) abortIfCancelled(skipped []llm.ToolCall, startedInv ...string) error {
	err := t.ctx.Err()
	if err == nil {
		return nil
	}
	if len(skipped) > 0 {
		t.c.rejectSkippedTools(skipped, err, startedInv...)
	}
	_, _, _ = t.fail(TerminalAbort, err)
	return err
}

func (t *taskRun) recordInvalidArgs(tc llm.ToolCall, keyArgs string, kind failureguard.Kind, err error) {
	t.msgs = t.c.invalidArgs(t.msgs, tc, err)
	t.c.progressFailure(CanonicalToolKey(tc.Function.Name, keyArgs), kind)
	recordLastError(&t.c.progress.lastErrors, err.Error())
}

// denyPolicyTool records a pre-invocation policy/plugin denial uniformly:
// updates progress failure & lastErrors, emits EventToolStart, audits, emits
// EventToolEnd, persists, and appends the not-executed tool message.
func (t *taskRun) denyPolicyTool(tc llm.ToolCall, keyName, keyArgs, source, auditErr, lastErr, obs string, toolErr error) {
	t.c.progressFailure(CanonicalToolKey(keyName, keyArgs), failureguard.PolicyDenied)
	recordLastError(&t.c.progress.lastErrors, lastErr)
	t.c.emit(Event{Kind: EventToolStart, ToolName: tc.Function.Name, ToolArgs: tc.Function.Arguments, ToolCallID: tc.ID})
	t.msgs = t.c.recordDeniedTool(t.msgs, tc, "", source, auditErr, obs, toolErr)
}

func (t *taskRun) denyWritableDelegateInPlan(tc llm.ToolCall, argsJSON string) bool {
	if tc.Function.Name != tools.DelegateTool || t.c.ActiveToolMode() != ToolModePlan || !isWritableDelegateArgs(argsJSON) {
		return false
	}
	t.denyPolicyTool(tc, tc.Function.Name, argsJSON, tools.AuditSourcePolicy,
		"writable delegation not allowed in plan mode",
		"plan mode denied: writable delegate",
		"Writable delegation is not available in plan mode (read-only). Do not retry with writable=true; use read-only delegation or ask the user to switch to default mode.",
		errors.New("writable delegation is not available in read-only mode"))
	return true
}

func (t *taskRun) receiveSteering(finishing bool, remainingCalls []llm.ToolCall, startedInvocation ...string) bool {
	if t.c.ReceiveSteering == nil || t.ctx.Err() != nil {
		return false
	}
	received := false
	t.c.ReceiveSteering(finishing, func(text string) bool {
		if t.ctx.Err() != nil {
			return false
		}
		if len(remainingCalls) > 0 {
			results := t.c.rejectSkippedTools(remainingCalls, errors.New("the user updated the task before these calls ran"), startedInvocation...)
			t.msgs = append(t.msgs, results...)
			remainingCalls = nil
		}
		msg := llm.Message{Role: "user", Kind: "steering", Content: text}
		t.c.persist(msg)
		if t.c.persistErr != nil {
			return false
		}
		t.msgs = append(t.msgs, msg)
		t.reviewIntent.Updates = append(t.reviewIntent.Updates, text)
		received = true
		return true
	})
	return received
}

func (t *taskRun) finishBlocked() (string, llm.Usage, error) {
	blocked := fmt.Errorf("task blocked: %d tool attempts failed without proven state or result progress", t.c.maxFailedFixAttempts())
	if t.ctx.Err() == nil {
		graceText, graceUsage, graceErr := t.c.graceCall(t.ctx, t.msgs, blockedGracePrompt(blocked, t.c.progress.lastErrors), t.guidance)
		t.c.addObservedUsage(&t.total, graceUsage)
		if graceErr == nil {
			t.lastText = graceText
		} else if t.c.selectedModelRejection(graceErr) {
			return t.fail(TerminalError, graceErr)
		}
	}
	if err := t.ctx.Err(); err != nil {
		return t.fail(TerminalAbort, err)
	}
	return t.fail(TerminalBlocked, blocked)
}

// drainIfBlocked drains pending jobs when the consecutive failure limit has
// been reached so async completions can either clear the block or settle before
// reporting TerminalBlocked. Returns (true, err) when the turn must terminate.
func (t *taskRun) drainIfBlocked(recollect bool) (bool, error) {
	if t.c.progress.failures < t.c.maxFailedFixAttempts() {
		return false, nil
	}
	if len(t.pending) > 0 {
		var err error
		t.msgs, err = t.c.drainPending(t.ctx, t.msgs, t.pending)
		if recollect {
			t.msgs, t.pending = t.c.collectFinishedJobs(t.msgs, nil)
		} else {
			remaining := t.pending[:0]
			for _, p := range t.pending {
				if !p.job.Delivered() {
					remaining = append(remaining, p)
				}
			}
			t.pending = remaining
		}
		if t.c.persistErr != nil {
			return true, t.c.persistErr
		}
		if err == nil {
			err = t.ctx.Err()
		}
		if err != nil {
			_, _, _ = t.fail(TerminalAbort, err)
			return true, err
		}
	}
	if t.c.progress.failures >= t.c.maxFailedFixAttempts() && t.ctx.Err() == nil {
		_, _, err := t.finishBlocked()
		return true, err
	}
	return false, nil
}

func (t *taskRun) ensureToolIndex() {
	if t.eagerSchemas != nil && t.eagerCount == len(t.c.Tools) && t.deferredCount == len(t.c.DeferredTools) {
		return
	}
	t.eagerSchemas = make(map[string]json.RawMessage, len(t.c.Tools))
	for _, d := range t.c.Tools {
		t.eagerSchemas[d.Function.Name] = d.Function.Parameters
	}
	t.deferredSchemas = make(map[string]json.RawMessage, len(t.c.DeferredTools))
	for _, d := range t.c.DeferredTools {
		t.deferredSchemas[d.Function.Name] = d.Function.Parameters
	}
	t.eagerCount = len(t.c.Tools)
	t.deferredCount = len(t.c.DeferredTools)
}

func (t *taskRun) isEagerTool(name string) bool {
	t.ensureToolIndex()
	_, ok := t.eagerSchemas[name]
	return ok
}

func (t *taskRun) isDeferredOrEagerTool(name string) bool {
	t.ensureToolIndex()
	if _, ok := t.deferredSchemas[name]; ok {
		return true
	}
	_, ok := t.eagerSchemas[name]
	return ok
}

func (t *taskRun) validateToolArgs(name, args string) error {
	t.ensureToolIndex()
	if schema, ok := t.eagerSchemas[name]; ok {
		return toolargs.Validate(schema, args)
	}
	if schema, ok := t.deferredSchemas[name]; ok {
		return toolargs.Validate(schema, args)
	}
	return fmt.Errorf("tool %s not offered in this turn", name)
}

func (t *taskRun) promptView() []llm.Message {
	return t.viewCache.render(t.c, t.msgs)
}

func (t *taskRun) maybeCompact() error {
	if t.c.ContextLimit <= 0 {
		return nil
	}
	est := t.c.contextTokens(t.promptView(), t.c.Tools)
	budget := t.c.contextBudget()
	if !t.c.compactThrash.allow(est, budget, t.c.ContextLimit) {
		return nil
	}
	if est < budget {
		return nil
	}
	var prepare *checkpointPreparation
	if t.guidance != nil {
		prepare = &checkpointPreparation{guidance: t.guidance}
	}
	compacted, usage, err := t.c.compactInLoop(t.ctx, t.msgs, prepare)
	t.c.addObservedUsage(&t.total, usage)
	t.c.emit(Event{Kind: EventStepUsage, Usage: usage})
	if err != nil {
		reason := TerminalError
		if t.ctx.Err() != nil {
			reason = TerminalAbort
		} else {
			t.lastText = stoppedReport(t.lastText, err)
		}
		_, _, _ = t.fail(reason, err)
		return err
	}
	t.msgs = compacted
	t.viewCache.invalidate()
	if t.c.contextTokens(t.promptView(), t.c.Tools) >= t.c.contextBudget() {
		err := fmt.Errorf("context still exceeds the budget after compaction; reduce the task, system prompt or tool definitions, or select a larger context window")
		_, _, _ = t.fail(TerminalError, err)
		return err
	}
	return nil
}

// settleNoToolCalls handles a model response without tool calls.
// Returns (finished, breakToStepCap, err).
func (t *taskRun) settleNoToolCalls(assistant llm.Message, canContinue, collectedAfterResponse bool) (bool, bool, error) {
	if t.c.background != nil && t.c.background.pending > 0 {
		if !canContinue {
			return false, true, nil
		}
		select {
		case done := <-t.c.background.done:
			t.msgs = t.c.deliverSubtask(t.msgs, done)
			return false, false, nil
		case <-t.ctx.Done():
			_, _, err := t.fail(TerminalAbort, t.ctx.Err())
			return true, false, err
		}
	}
	if collectedAfterResponse {
		if stopped, err := t.drainIfBlocked(true); stopped {
			return true, false, err
		}
		followup := llm.Message{Role: "user", Kind: "job", Content: "A background job completed while the preceding answer was generated. Reconsider that answer using the saved outcome above."}
		t.msgs = append(t.msgs, followup)
		t.c.persist(followup)
		return t.c.persistErr != nil, false, t.c.persistErr
	}
	if len(t.pending) > 0 {
		var err error
		t.msgs, err = t.c.drainPending(t.ctx, t.msgs, t.pending)
		t.pending = nil
		if t.c.persistErr != nil {
			return true, false, t.c.persistErr
		}
		if err != nil {
			_, _, _ = t.fail(TerminalAbort, err)
			return true, false, err
		}
		if t.c.progress.failures >= t.c.maxFailedFixAttempts() {
			_, _, err := t.finishBlocked()
			return true, false, err
		}
		return false, false, nil
	}

	if t.c.progress.failures >= t.c.maxFailedFixAttempts() && t.ctx.Err() == nil {
		_, _, err := t.finishBlocked()
		return true, false, err
	}
	if assistant.Refusal != "" || assistant.FinishReason == "refusal" || assistant.FinishReason == "content_filter" {
		message := "model refused the request"
		if assistant.Refusal != "" {
			message += ": " + assistant.Refusal
		}
		_, _, err := t.fail(TerminalError, fmt.Errorf("%s", message))
		return true, false, err
	}
	if strings.TrimSpace(t.lastText) == "" {
		maxRetries := t.c.effectiveEmptyReplyRetries()
		if t.emptyReplyRetries < maxRetries {
			t.emptyReplyRetries++
			msg := llm.Message{Role: "user", Kind: "empty_reply_retry", Content: "Your previous response was empty. Please continue the task and give your answer or call the next tool now."}
			t.msgs = append(t.msgs, msg)
			t.c.persist(msg)
			if t.c.persistErr != nil {
				return true, false, t.c.persistErr
			}
			t.c.emit(Event{Kind: EventNotice, Text: fmt.Sprintf("Model returned an empty response; retrying (%d/%d) in 500ms.", t.emptyReplyRetries, maxRetries)})
			if !sleepCtx(t.ctx, 500*time.Millisecond) {
				_, _, err := t.fail(TerminalAbort, t.ctx.Err())
				return true, false, err
			}
			return false, false, nil
		}
		_, _, err := t.fail(TerminalError, errors.New("model returned an empty answer without tool calls"))
		return true, false, err
	}

	if vetoed, err := t.checkStopHooks(); err != nil {
		return true, false, err
	} else if vetoed {
		return false, false, nil
	}

	outcome, missing := t.c.verificationGate(t.ctx)
	if err := t.ctx.Err(); err != nil {
		_, _, _ = t.fail(TerminalAbort, err)
		return true, false, err
	}
	if missing != "" {
		if t.c.verifier.feedback >= maxVerificationFeedback {
			err := fmt.Errorf("required verification failed: %s", missing)
			t.c.persist(llm.Message{Role: "user", Kind: "task_outcome", Content: "[harness task outcome]\nVerification failed: " + missing})
			_, _, _ = t.failWithOutcome(TerminalVerificationFailed, OutcomeVerificationFailed, err)
			return true, false, err
		}
		t.c.verifier.feedback++
		msg := llm.Message{Role: "user", Kind: "verification", Content: "[harness required verification]\n" + missing}
		t.msgs = append(t.msgs, msg)
		t.c.persist(msg)
		t.c.emit(Event{Kind: EventStopBlocked, Text: missing})
		return false, false, nil
	}
	if canContinue && t.c.EarlyFinishAction == "verify" && t.earlyFinishBlocks < 2 {
		t.earlyFinishBlocks++
		msg := llm.Message{Role: "user", Kind: "early_finish_verify", Content: "Before ending this turn, check your work against the user's original request item by item: verify every requirement is actually done, run the relevant tests/checks now if you have not already, and continue using tools to finish anything incomplete. Only if everything is verified complete, give your final answer."}
		t.msgs = append(t.msgs, msg)
		t.c.persist(msg)
		if t.c.persistErr != nil {
			return true, false, t.c.persistErr
		}
		t.c.emit(Event{Kind: EventNotice, Text: "Requesting a final self-check before ending the turn."})
		return false, false, nil
	}
	if canContinue && t.receiveSteering(true, nil) {
		return false, false, nil
	}
	if !canContinue && t.c.ReceiveSteering != nil && t.ctx.Err() == nil {
		t.c.ReceiveSteering(true, func(string) bool { return false })
	}
	if t.c.persistErr != nil {
		return true, false, t.c.persistErr
	}
	t.c.LastTerminalReason = TerminalEndTurn
	t.c.emit(Event{Kind: EventDone, Text: t.lastText, Usage: t.total, TerminalReason: TerminalEndTurn, TaskOutcome: outcome})
	return true, false, nil
}

// waitPendingStop settles a batch without execution if a background job is still
// finalizing from a previous stop request. Returns (handled, finished, err).
func (t *taskRun) waitPendingStop(calls []llm.ToolCall) (bool, bool, error) {
	if t.c.Exec == nil {
		return false, false, nil
	}
	target := pendingStopTarget(t.c.Exec.Jobs())
	if target == nil {
		return false, false, nil
	}
	t.msgs = append(t.msgs, t.c.rejectSkippedTools(calls, fmt.Errorf("background job %s is still finalizing; reconsider these calls after its outcome is recorded", target.ID))...)
	if t.c.persistErr != nil {
		return true, true, t.c.persistErr
	}
	t.c.emit(Event{Kind: EventBackgroundWait, Text: target.ID})
	stopWait := min(t.c.drainTimeout(), 5*time.Second)
	timer := time.NewTimer(stopWait)
	var waitErr error
	select {
	case <-target.Done():
	case <-timer.C:
		waitErr = fmt.Errorf("background job %s is still finalizing after %s; resume after its outcome is available", target.ID, stopWait)
	case <-t.ctx.Done():
		waitErr = t.ctx.Err()
	}
	timer.Stop()
	t.msgs, t.pending = t.c.collectFinishedJobs(t.msgs, t.pending)
	if t.c.persistErr != nil {
		return true, true, t.c.persistErr
	}
	if t.ctx.Err() != nil {
		waitErr = t.ctx.Err()
	} else if target.Delivered() {
		waitErr = nil
	}
	if waitErr != nil {
		reason := TerminalError
		if t.ctx.Err() != nil {
			reason = TerminalAbort
		}
		t.lastText = "Task incomplete: " + waitErr.Error()
		t.c.persist(llm.Message{Role: "user", Kind: "task_outcome", Content: t.lastText})
		_, _, _ = t.fail(reason, waitErr)
		return true, true, waitErr
	}
	if stopped, err := t.drainIfBlocked(true); stopped {
		return true, true, err
	}
	return true, false, nil
}

func (t *taskRun) executeToolCall(assistant *llm.Message, assistantIdx, i int, offeredGuidance map[llm.GuidanceCursor]bool, canContinue bool) (toolCallAction, error) {
	if canContinue && t.receiveSteering(false, assistant.ToolCalls[i:]) {
		return toolBreakBatch, nil
	}
	call := assistant.ToolCalls[i]
	tc := &call
	if t.c.persistErr != nil {
		return toolAbortTurn, t.c.persistErr
	}
	if err := t.abortIfCancelled(nil); err != nil {
		return toolAbortTurn, err
	}

	isProxy := tc.Function.Name == tools.ToolCallTool
	wireOrigArgs := tc.Function.Arguments
	origTargetArgs := ""
	wireArgsFor := func(curArgs string) (string, error) {
		if !isProxy {
			return curArgs, nil
		}
		if curArgs == origTargetArgs {
			return wireOrigArgs, nil
		}
		return wrapToolCallProxy(tc.Function.Name, curArgs)
	}

	inv := llm.ToolInvocation{ID: rand.Text(), CallIndex: i, ToolCallID: tc.ID, ToolName: tc.Function.Name, OriginalArguments: wireOrigArgs}
	recordInvocation := func(args string) error {
		wireArgs, err := wireArgsFor(args)
		if err != nil {
			return err
		}
		inv.Arguments = wireArgs
		if t.c.Session != nil {
			if err := t.c.Session.RecordInvocation(inv); err != nil {
				t.c.persistErr = fmt.Errorf("save tool invocation: %w", err)
				return t.c.persistErr
			}
		}
		t.msgs[assistantIdx].ToolCalls[i].Function.Arguments = wireArgs
		t.msgs[assistantIdx].ToolInvocations = append(t.msgs[assistantIdx].ToolInvocations, inv)
		return nil
	}
	startTool := func(args string) {
		t.c.emit(Event{Kind: EventToolStart, ToolName: tc.Function.Name, ToolArgs: args, ToolCallID: tc.ID, InvocationID: inv.ID})
	}

	argsJSON := tc.Function.Arguments
	if !t.isEagerTool(tc.Function.Name) {
		t.denyPolicyTool(*tc, tc.Function.Name, argsJSON, tools.AuditSourcePolicy,
			"tool not offered in this turn",
			"tool not offered: "+tc.Function.Name,
			fmt.Sprintf("Tool %s is not available in this turn. Do not retry this tool call; explain and propose an alternative.", tc.Function.Name),
			fmt.Errorf("tool %s not offered in this turn", tc.Function.Name))
		return toolSkipNext, nil
	}
	if isProxy {
		if err := t.validateToolArgs(tools.ToolCallTool, argsJSON); err != nil {
			t.recordInvalidArgs(*tc, argsJSON, failureguard.InvalidInput, err)
			return toolSkipNext, nil
		}
		targetName, targetArgs, err := unwrapToolCallProxy(argsJSON)
		if err != nil {
			t.recordInvalidArgs(*tc, argsJSON, failureguard.InvalidInput, err)
			return toolSkipNext, nil
		}
		if !t.isDeferredOrEagerTool(targetName) {
			t.denyPolicyTool(*tc, targetName, targetArgs, tools.AuditSourcePolicy,
				"deferred tool not offered in this turn",
				"tool not offered: "+targetName,
				fmt.Sprintf("Deferred tool %s is not available in this turn. Use tool_search to find available tools.", targetName),
				fmt.Errorf("deferred tool %s not offered in this turn", targetName))
			return toolSkipNext, nil
		}
		unwrapped := *tc
		unwrapped.Function.Name = targetName
		unwrapped.Function.Arguments = targetArgs
		tc = &unwrapped
		argsJSON = targetArgs
		origTargetArgs = targetArgs
	}
	remainingForReject := func() []llm.ToolCall {
		if !isProxy && tc.Function.Arguments == wireOrigArgs {
			return assistant.ToolCalls[i:]
		}
		rem := make([]llm.ToolCall, len(assistant.ToolCalls)-i)
		rem[0] = *tc
		copy(rem[1:], assistant.ToolCalls[i+1:])
		return rem
	}
	if !ToolAllowedInMode(t.c.ActiveToolMode(), tc.Function.Name) {
		t.denyPolicyTool(*tc, tc.Function.Name, argsJSON, tools.AuditSourcePolicy,
			"tool not allowed in plan mode",
			"plan mode denied: "+tc.Function.Name,
			fmt.Sprintf("Tool %s is not available in plan mode (read-only). Do not retry this tool call; stay read-only or ask the user to switch to default mode.", tc.Function.Name),
			fmt.Errorf("tool %s not allowed in plan mode", tc.Function.Name))
		return toolSkipNext, nil
	}
	if t.denyWritableDelegateInPlan(*tc, argsJSON) {
		return toolSkipNext, nil
	}
	if err := t.validateToolArgs(tc.Function.Name, argsJSON); err != nil {
		t.recordInvalidArgs(*tc, argsJSON, failureguard.InvalidInput, err)
		return toolSkipNext, nil
	}

	t.c.verificationTouch(t.ctx)
	pluginRewrote := false
	if t.c.Exec != nil && t.c.Exec.Plugins != nil {
		newArgs, deny := t.c.Exec.Plugins.RunToolCallHooks(t.ctx, tc.Function.Name, argsJSON)
		if deny != "" {
			t.denyPolicyTool(*tc, tc.Function.Name, argsJSON, tools.AuditSourcePlugin,
				deny, "plugin denied tool call",
				"Denied by plugin "+deny+". Do not retry this tool call; explain and propose an alternative.",
				fmt.Errorf("denied by plugin %s", deny))
			return toolSkipNext, nil
		}
		if newArgs != argsJSON {
			pluginRewrote = true
			inv.Rewrites = append(inv.Rewrites, llm.ArgumentRewrite{Source: "plugin_hook", Arguments: newArgs})
			argsJSON = newArgs
			tc.Function.Arguments = argsJSON
		}
	}
	if pluginRewrote {
		if err := t.validateToolArgs(tc.Function.Name, argsJSON); err != nil {
			t.recordInvalidArgs(*tc, argsJSON, failureguard.InvalidInput, err)
			return toolSkipNext, nil
		}
	}
	if bound := t.c.verificationArguments(tc.Function.Name, argsJSON); bound != argsJSON {
		inv.Rewrites = append(inv.Rewrites, llm.ArgumentRewrite{Source: "verification_cwd", Arguments: bound})
		argsJSON = bound
		tc.Function.Arguments = bound
	}

	prevContArgs := argsJSON
	argsJSON, action, err := t.handleContinuation(tc, argsJSON, &inv, remainingForReject(), recordInvocation, startTool)
	if action != toolProceed {
		return action, err
	}
	if argsJSON != prevContArgs {
		if err := t.validateToolArgs(tc.Function.Name, argsJSON); err != nil {
			t.recordInvalidArgs(*tc, argsJSON, failureguard.InvalidInput, err)
			return toolSkipNext, nil
		}
	}
	if t.denyWritableDelegateInPlan(*tc, argsJSON) {
		return toolSkipNext, nil
	}

	guardArgs := argsJSON
	mode := t.c.ApprovalMode()
	var bashDir *tools.BashDirectory
	if tc.Function.Name == "bash" && mode == approvalmode.ApproveForMe && !t.c.DenyInsteadOfPrompt {
		argsJSON, bashDir, err = t.c.bindBashReview(guardArgs)
		if err != nil {
			t.recordInvalidArgs(*tc, guardArgs, failureguard.Environment, err)
			return toolSkipNext, nil
		}
		if argsJSON != guardArgs {
			inv.Rewrites = append(inv.Rewrites, llm.ArgumentRewrite{Source: "approval_cwd", Arguments: argsJSON})
		}
	}
	tc.Function.Arguments = argsJSON

	pm, err := t.prepareToolMutations(tc.Function.Name, argsJSON)
	if err != nil {
		t.recordInvalidArgs(*tc, argsJSON, failureguard.Environment, err)
		return toolSkipNext, nil
	}
	defer pm.close()
	inv.TargetPath = pm.target

	checkGuidanceForMutations := func(startedInv string) bool {
		if t.guidance == nil || len(pm.all) == 0 {
			return false
		}
		for _, m := range pm.all {
			if update, gerr := t.guidance.forMutation(t.ctx, m); update != nil || gerr != nil {
				pm.close()
				t.msgs = t.c.deferForGuidance(t.msgs, remainingForReject(), startedInv, update, gerr)
				return true
			}
		}
		return false
	}

	if checkGuidanceForMutations("") {
		return toolBreakBatch, nil
	}
	if err := recordInvocation(argsJSON); err != nil {
		return toolAbortTurn, err
	}
	startTool(argsJSON)

	callKey := CanonicalToolKey(tc.Function.Name, argsJSON)
	decision := t.c.progressAdmit(callKey)
	if err := t.abortIfCancelled(remainingForReject(), inv.ID); err != nil {
		return toolAbortTurn, err
	}
	if decision.Denied {
		obs := RepeatedFailureDeniedMessage(tc.Function.Name, decision.Failures)
		t.msgs = t.c.recordDeniedTool(t.msgs, *tc, inv.ID, tools.AuditSourceProgressGuard, "repeated tool failure denied", obs, ErrRepeatedToolFailureDenied)
		t.c.progress.failures++
		recordLastError(&t.c.progress.lastErrors, obs)
		return toolSkipNext, nil
	}

	if action, err := t.handleApproval(mode, tc, inv, pm.protected, callKey, remainingForReject()); action != toolProceed {
		return action, err
	}
	if err := t.abortIfCancelled(remainingForReject(), inv.ID); err != nil {
		return toolAbortTurn, err
	}
	if checkGuidanceForMutations(inv.ID) {
		return toolBreakBatch, nil
	}
	// apply_patch opens its own per-file targets; release prepared inspection handles before dispatch.
	if pm.single == nil && len(pm.all) > 0 {
		pm.close()
	}

	toolCtx := tools.WithFailureKey(tools.WithInvocation(t.ctx, inv.ID, tc.ID), callKey)
	if tc.Function.Name == tools.GuidanceTool {
		toolCtx = tools.WithGuidanceOffers(toolCtx, func(cursor llm.GuidanceCursor) bool { return offeredGuidance[cursor] })
	}
	if pm.single != nil {
		toolCtx = tools.WithMutation(toolCtx, pm.single)
	}
	if bashDir != nil {
		toolCtx = tools.WithBashDirectory(toolCtx, bashDir)
	}
	attempt := t.c.verificationStart(toolCtx, tc.Function.Name, argsJSON)
	if attempt != nil {
		attempt.invocationID, attempt.toolCallID = inv.ID, tc.ID
	}
	if err := t.abortIfCancelled(remainingForReject(), inv.ID); err != nil {
		return toolAbortTurn, err
	}
	steered := canContinue && t.receiveSteering(false, remainingForReject(), inv.ID)
	if t.c.persistErr != nil {
		return toolAbortTurn, t.c.persistErr
	}
	if steered {
		return toolBreakBatch, nil
	}

	outcome, aborted, abortErr := t.dispatchTool(toolCtx, tc, argsJSON, inv, attempt, remainingForReject())
	pm.close()
	if aborted {
		return toolAbortTurn, abortErr
	}
	return t.recordToolOutcome(tc, argsJSON, guardArgs, callKey, inv, attempt, outcome, assistant.ToolCalls[i+1:])
}

func (t *taskRun) handleContinuation(tc *llm.ToolCall, argsJSON string, inv *llm.ToolInvocation, remaining []llm.ToolCall, recordInvocation func(string) error, startTool func(string)) (string, toolCallAction, error) {
	useArgs, allowed, contSource, contErr := t.c.checkRepeatedCall(t.ctx, tc.Function.Name, argsJSON)
	if errors.Is(contErr, ErrApprovalDetached) {
		t.c.rejectSkippedTools(remaining, contErr)
		_, _, _ = t.fail(TerminalAbort, contErr)
		return argsJSON, toolAbortTurn, contErr
	}
	if err := t.abortIfCancelled(remaining); err != nil {
		return argsJSON, toolAbortTurn, err
	}
	if errors.Is(contErr, ErrApprovalTimedOut) || (!allowed && contErr == nil) {
		timedOut := errors.Is(contErr, ErrApprovalTimedOut)
		if err := recordInvocation(argsJSON); err != nil {
			return argsJSON, toolAbortTurn, err
		}
		threshold := t.c.DoomLoop().Threshold()
		obs := RepeatedToolCallMessage(tc.Function.Name, threshold)
		toolErr := ErrRepeatedToolCallDenied
		auditEntry := tools.AuditEntry{
			ToolCallID: tc.ID, InvocationID: inv.ID, TS: time.Now(),
			Kind: tools.AuditKindContinuation, Tool: tc.Function.Name,
			Args:     truncate(tc.Function.Arguments, 500),
			Decision: tools.AuditDispositionDenied, Disposition: tools.AuditDispositionDenied,
			OutcomeSource: contSource, Approver: contSource,
			ExitCode: -1, Error: "repeated tool call denied",
		}
		if timedOut {
			obs = ContinuationTimedOutMessage(tc.Function.Name, threshold)
			toolErr = contErr
			auditEntry.Decision = tools.AuditDispositionTimedOut
			auditEntry.Disposition = tools.AuditDispositionTimedOut
			auditEntry.OutcomeSource = tools.AuditSourceTimeout
			auditEntry.Approver = tools.AuditSourceTimeout
			auditEntry.Reason = "continuation prompt timed out"
			auditEntry.Error = contErr.Error()
		}
		if t.c.Session != nil {
			_ = t.c.Session.Audit(auditEntry)
		}
		startTool(argsJSON)
		t.msgs = t.c.appendToolError(t.msgs, *tc, inv.ID, obs, toolErr, false)
		if !timedOut && t.warnOnDoomLoop && t.ctx.Err() == nil {
			t.warnOnDoomLoop = false
			t.c.DoomLoop().clearStreak()
			return argsJSON, toolSkipNext, nil
		}
		reason := TerminalRepeatedToolCallDenied
		termErr := fmt.Errorf("%w: %s repeated %d times with identical input", ErrRepeatedToolCallDenied, tc.Function.Name, threshold)
		if timedOut {
			reason = TerminalContinuationTimedOut
			termErr = fmt.Errorf("%s repeated %d times with identical input: %w", tc.Function.Name, threshold, contErr)
		}
		if len(remaining) > 1 {
			t.c.rejectSkippedTools(remaining[1:], toolErr)
		}
		if len(t.pending) > 0 {
			_, _ = t.c.drainPending(t.ctx, t.msgs, t.pending)
		}
		_, _, _ = t.fail(reason, termErr)
		return argsJSON, toolAbortTurn, termErr
	}
	if contErr != nil {
		t.c.rejectSkippedTools(remaining, contErr)
		_, _, _ = t.fail(TerminalError, contErr)
		return argsJSON, toolAbortTurn, contErr
	}
	if useArgs != argsJSON {
		inv.Rewrites = append(inv.Rewrites, llm.ArgumentRewrite{Source: "continuation", Arguments: useArgs})
	}
	return useArgs, toolProceed, nil
}

func (t *taskRun) handleApproval(mode string, tc *llm.ToolCall, inv llm.ToolInvocation, protected bool, callKey string, remaining []llm.ToolCall) (toolCallAction, error) {
	req := ApprovalRequest{
		ToolName: tc.Function.Name, Arguments: tc.Function.Arguments,
		ToolCallID: tc.ID, InvocationID: inv.ID, StepID: t.c.stepID,
		TargetPath: inv.TargetPath, Protected: protected,
	}
	if !t.c.ApprovalRequired(mode, req) {
		return toolProceed, nil
	}
	ok, approver, approvalNote, err := t.c.approve(t.ctx, mode, req, t.reviewIntent, &t.total)
	timedOut := errors.Is(err, ErrApprovalTimedOut)
	if t.c.Session != nil {
		entry := tools.AuditEntry{
			ToolCallID: tc.ID, InvocationID: inv.ID, TS: time.Now(),
			Kind: tools.AuditKindApproval, Tool: req.ToolName,
			Args: truncate(req.Arguments, 500), ExitCode: -1,
			Approver: approver, Reason: approvalNote,
		}
		switch {
		case timedOut:
			entry.Decision, entry.Disposition, entry.OutcomeSource, entry.Error = tools.AuditDispositionTimedOut, tools.AuditDispositionTimedOut, tools.AuditSourceTimeout, err.Error()
		case err != nil:
			entry.Disposition, entry.OutcomeSource, entry.Error = tools.AuditDispositionErrored, approvalErrorSource(approver, err), err.Error()
		case ok:
			entry.Decision, entry.Disposition, entry.OutcomeSource = tools.AuditDispositionApproved, tools.AuditDispositionApproved, approver
		default:
			entry.Decision, entry.Disposition, entry.OutcomeSource = tools.AuditDispositionDenied, tools.AuditDispositionDenied, approver
		}
		_ = t.c.Session.Audit(entry)
	}
	if t.c.worker != nil && !ok && err == nil && approver == tools.AuditSourcePolicy {
		err = fmt.Errorf("%w: %s", errSubtaskApprovalUnavailable, approvalNote)
	}
	if err != nil && !timedOut {
		t.c.rejectSkippedTools(remaining, err, inv.ID)
		reason := TerminalError
		if errors.Is(err, ErrApprovalDetached) || t.ctx.Err() != nil {
			reason = TerminalAbort
		}
		_, _, _ = t.fail(reason, err)
		return toolAbortTurn, err
	}
	if !ok {
		t.c.progressFailure(callKey, failureguard.PolicyDenied)
		obs := "User denied this tool call. Do not retry it; explain and propose an alternative."
		if approvalNote != "" {
			obs = approvalNote + " Do not retry this tool call; explain and propose an alternative."
		}
		recordLastError(&t.c.progress.lastErrors, obs)
		toolErr := fmt.Errorf("tool call denied by %s", approver)
		if timedOut {
			toolErr = err
		}
		t.msgs = t.c.appendToolError(t.msgs, *tc, inv.ID, obs, toolErr, false)
		return toolSkipNext, nil
	}
	return toolProceed, nil
}

func (t *taskRun) finishStepCap(steps int) (string, llm.Usage, error) {
	t.msgs = t.c.settleBackgroundSubtasks(t.msgs)
	if len(t.pending) > 0 {
		t.msgs, _ = t.c.drainPending(t.ctx, t.msgs, t.pending)
	}
	if t.c.persistErr != nil {
		return t.lastText, t.total, t.c.persistErr
	}
	if err := t.ctx.Err(); err != nil {
		return t.fail(TerminalAbort, err)
	}
	if t.ctx.Err() == nil {
		graceText, graceUsage, graceErr := t.c.graceCall(t.ctx, t.msgs, "You have reached the step limit. Give your best final answer now, summarising what was done and what remains unfinished. Do not call any more tools.", t.guidance)
		t.c.addObservedUsage(&t.total, graceUsage)
		if graceErr == nil {
			t.lastText = graceText
		} else if t.c.selectedModelRejection(graceErr) {
			return t.fail(TerminalError, graceErr)
		}
	}
	capped := fmt.Errorf("step cap reached (%d); the task was not finished", steps)
	return t.fail(TerminalMaxTurns, capped)
}
