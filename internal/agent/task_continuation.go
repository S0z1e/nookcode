package agent

import (
	"errors"
	"fmt"
	"time"

	"nook/internal/llm"
	"nook/internal/tools"
)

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
