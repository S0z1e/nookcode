package agent

import (
	"nook/internal/llm"
	"nook/internal/session"
)

// turnLocalNotice reports whether m is a harness notice that only applies to
// the turn that injected it: step-budget reminders and wrap-up instructions,
// grace closing instructions, and empty-reply re-prompts. Once a later user
// turn starts, the counters those notices describe have been reset, so stale
// copies are left out of prompts while the transcript keeps them.
func turnLocalNotice(m *llm.Message) bool {
	if m.Role != "user" {
		return false
	}
	switch m.Kind {
	case "step_reminder", "step_extend", "early_finish_verify", "grace", "empty_reply_retry":
		return true
	}
	return false
}

// lastTurnStartIndex returns the index of the latest user turn start in msgs,
// or -1 when the slice contains none (for example a mid-turn incremental tail).
func lastTurnStartIndex(msgs []llm.Message) int {
	for i := len(msgs) - 1; i >= 0; i-- {
		if session.IsTurnStart(msgs[i]) {
			return i
		}
	}
	return -1
}

// omitFromPrompt reports whether msgs[i] is superseded by a newer checkpoint
// or is a turn-local notice left over from an earlier turn.
func omitFromPrompt(msgs []llm.Message, i, lastCP, turnStart int) bool {
	if msgs[i].Kind == "checkpoint" && i < lastCP {
		return true
	}
	return i < turnStart && turnLocalNotice(&msgs[i])
}

// promptViewNeedsFiltering reports whether msgs has superseded checkpoints or
// stale turn-local notices, which require a filtered copy in the prompt view.
func promptViewNeedsFiltering(msgs []llm.Message, lastCP, turnStart int) bool {
	for i := 0; i < lastCP; i++ {
		if msgs[i].Kind == "checkpoint" {
			return true
		}
	}
	for i := 0; i < turnStart; i++ {
		if turnLocalNotice(&msgs[i]) {
			return true
		}
	}
	return false
}

// stripStaleTurnNotices returns history without turn-local notices that
// predate the latest user turn. It returns history unchanged when nothing is
// stale so the common path does not allocate a copy.
func stripStaleTurnNotices(history []llm.Message) []llm.Message {
	turnStart := lastTurnStartIndex(history)
	if turnStart <= 0 {
		return history
	}
	stale := false
	for i := 0; i < turnStart; i++ {
		if turnLocalNotice(&history[i]) {
			stale = true
			break
		}
	}
	if !stale {
		return history
	}
	out := make([]llm.Message, 0, len(history))
	for i := range history {
		if i < turnStart && turnLocalNotice(&history[i]) {
			continue
		}
		out = append(out, history[i])
	}
	return out
}
