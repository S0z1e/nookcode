package agent

import (
	"errors"
	"fmt"
)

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
		if errors.Is(err, errCompactionBudget) && t.ctx.Err() == nil && t.c.persistErr == nil {
			// Budget-only compaction failure: never lock the session. Keep the
			// original history (no bad checkpoint committed), suspend repeated
			// auto-compaction until context changes significantly, notify the
			// user, and continue to the model request this turn.
			t.c.compactThrash.suspended = true
			t.c.compactThrash.suspendedAtTokens = est
			t.c.compactThrash.verifyAfterCompaction = false
			t.c.emit(Event{Kind: EventNotice, Text: fmt.Sprintf("Auto-compaction could not fit preserved context within budget; skipped compaction without changing history and continuing this turn (%v).", err)})
			return nil
		}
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
		// Remaining context is still above the trigger threshold (possible at very
		// low compactThreshold where fixed context floor exceeds budget), but the
		// compaction already committed a smaller, valid context. Do not fail the
		// turn; let the model call proceed and let provider overflow handling act
		// if the real window is exceeded.
		t.c.compactThrash.suspended = true
		t.c.compactThrash.suspendedAtTokens = t.c.contextTokens(t.promptView(), t.c.Tools)
		t.c.compactThrash.verifyAfterCompaction = false
		t.c.emit(Event{Kind: EventNotice, Text: "Context remained above the auto-compaction trigger budget after compaction; continuing the model call and suspending repeated auto-compaction until context changes."})
		return nil
	}
	return nil
}
