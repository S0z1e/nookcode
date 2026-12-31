package agent

import (
	"fmt"
	"strings"

	"nook/internal/llm"
)

// settleNoToolCalls handles a model response without tool calls.
// Returns (finished, breakToStepCap, err).
func (t *taskRun) settleNoToolCalls(assistant llm.Message, canContinue, collectedAfterResponse bool) (bool, bool, error) {
	if t.c.background != nil && t.c.background.pending > 0 {
		if !canContinue {
			return false, true, nil
		}
		for !t.c.inbox.has() {
			select {
			case done := <-t.c.background.done:
				t.msgs = t.c.deliverSubtask(t.msgs, done)
				return false, false, nil
			case <-t.c.inbox.ready():
			case <-t.ctx.Done():
				_, _, err := t.fail(TerminalAbort, t.ctx.Err())
				return true, false, err
			}
		}
	}
	if canContinue && t.c.inbox.has() {
		t.msgs = t.c.collectTeamMessages(t.msgs)
		return t.c.persistErr != nil, false, t.c.persistErr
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
	if assistant.Refusal != "" || assistant.FinishReason == "refusal" || assistant.FinishReason == "content_filter" || strings.TrimSpace(t.lastText) == "" {
		message := "model returned an empty answer without tool calls"
		if assistant.Refusal != "" || assistant.FinishReason == "refusal" || assistant.FinishReason == "content_filter" {
			message = "model refused the request"
			if assistant.Refusal != "" {
				message += ": " + assistant.Refusal
			}
		}
		_, _, err := t.fail(TerminalError, fmt.Errorf("%s", message))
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
