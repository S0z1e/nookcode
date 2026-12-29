package agent

import (
	"fmt"

	"nook/internal/hooks"
	"nook/internal/llm"
)

func (t *taskRun) checkStopHooks() (bool, error) {
	if t.ctx.Err() != nil || t.c.Exec == nil || (t.c.Exec.Plugins == nil && t.c.Exec.Hooks == nil) {
		return false, nil
	}
	t.c.verificationTouch(t.ctx)
	sessionID := ""
	if t.c.Session != nil {
		sessionID = t.c.Session.ID
	}
	reason := ""
	if t.c.Exec.Plugins != nil {
		reason = t.c.Exec.Plugins.RunStopHooks(t.ctx, sessionID, t.lastText)
	}
	if reason == "" && t.c.Exec.Hooks != nil {
		if _, err := t.c.Exec.Hooks.Run(t.ctx, hooks.Payload{
			Event: hooks.EventStop, SessionID: sessionID, Output: t.lastText, Workspace: t.c.Exec.Root,
		}); err != nil {
			reason = err.Error()
		}
	}
	if reason == "" {
		return false, nil
	}
	if t.stopBlocks >= MaxStopBlocks {
		err := fmt.Errorf("stop hook veto cap reached (%d); task incomplete: %s", MaxStopBlocks, reason)
		t.c.persist(llm.Message{Role: "user", Kind: "task_outcome", Content: "[harness task outcome]\nTask incomplete: the stop hook veto limit was reached. Outstanding issue: " + reason})
		_, _, _ = t.fail(TerminalStopCap, err)
		return false, err
	}
	t.stopBlocks++
	t.c.emit(Event{Kind: EventStopBlocked, Text: reason})
	blockMsg := llm.Message{Role: "user", Kind: "hook", Content: "A stop hook blocked the turn from ending: " + reason + " Address it before finishing, then answer again."}
	t.msgs = append(t.msgs, blockMsg)
	t.c.persist(blockMsg)
	return true, nil
}
