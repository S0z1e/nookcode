package agent

import (
	"errors"
	"fmt"
	"strings"
	"unicode"

	"nook/internal/llm"
)

// emptyReplyRetryKind marks the synthetic re-prompt appended after an empty
// reply. It is transient harness state, like the grace instruction: it lives
// only in the running turn's in-memory messages and is never persisted, so an
// abort during the retry pause cannot leave a dangling "continue" instruction
// to be replayed on resume. Prompt rendering drops it once it is no longer
// the trailing message (which also neutralises copies persisted by older
// builds), and compaction treats it as scaffolding.
const emptyReplyRetryKind = "empty_reply_retry"

// dropStaleEmptyReplyRetries removes empty-reply re-prompts that are no
// longer the trailing message: the model has already seen and acted on them,
// or they dangle ahead of a newer user turn after an abort/resume.
func dropStaleEmptyReplyRetries(msgs []llm.Message) []llm.Message {
	stale := false
	for i := 0; i+1 < len(msgs); i++ {
		if msgs[i].Kind == emptyReplyRetryKind {
			stale = true
			break
		}
	}
	if !stale {
		return msgs
	}
	out := msgs[:0]
	for i, m := range msgs {
		if m.Kind == emptyReplyRetryKind && i+1 < len(msgs) {
			continue
		}
		out = append(out, m)
	}
	return out
}

// withoutEmptyReplyRetries returns msgs with every synthetic re-prompt
// removed, for durable writes: a checkpoint replacement built from the live
// history (prune compaction, or guidance appended after the re-prompt) must
// not carry it into the session marker. The in-memory history keeps it, so
// the retry request still sees the instruction.
func withoutEmptyReplyRetries(msgs []llm.Message) []llm.Message {
	found := false
	for _, m := range msgs {
		if m.Kind == emptyReplyRetryKind {
			found = true
			break
		}
	}
	if !found {
		return msgs
	}
	out := make([]llm.Message, 0, len(msgs))
	for _, m := range msgs {
		if m.Kind != emptyReplyRetryKind {
			out = append(out, m)
		}
	}
	return out
}

// settleRefusalOrEmpty settles a no-tool-call reply that is a refusal or
// empty. Refusals fail immediately; an empty non-refusal reply is
// re-prompted up to the configured empty-reply retry bound while the turn
// can continue, and otherwise fails as an empty answer. handled is false
// when the reply is neither, leaving normal turn settling to the caller.
func (t *taskRun) settleRefusalOrEmpty(assistant llm.Message, canContinue bool) (handled, finished, breakToCap bool, err error) {
	if assistant.Refusal != "" || assistant.FinishReason == "refusal" || assistant.FinishReason == "content_filter" {
		message := "model refused the request"
		if assistant.Refusal != "" {
			message += ": " + assistant.Refusal
		}
		_, _, err := t.fail(TerminalError, fmt.Errorf("%s", message))
		return true, true, false, err
	}
	if !isEmptyReplyText(t.lastText) {
		return false, false, false, nil
	}
	maxRetries := t.c.effectiveEmptyReplyRetries()
	// Per-turn total cap (3x the consecutive bound) that tool progress does
	// not reset: alternating empty replies with cheap successful tool calls
	// would otherwise reset the consecutive counter forever and burn a
	// full-context model call per cycle. 3x still allows several genuine
	// recoveries across real progress within one turn.
	if canContinue && t.emptyReplyRetries < maxRetries && t.emptyReplyTotal < maxRetries*3 {
		t.emptyReplyRetries++
		t.emptyReplyTotal++
		// In-memory only: never persisted (see emptyReplyRetryKind).
		t.msgs = append(t.msgs, llm.Message{Role: "user", Kind: emptyReplyRetryKind, Content: "Your previous response was empty. Please continue the task and give your answer or call the next tool now."})
		if !t.c.waitEmptyReplyRetry(t.ctx, t.emptyReplyRetries, maxRetries) {
			_, _, err := t.fail(TerminalAbort, t.ctx.Err())
			return true, true, false, err
		}
		return true, false, false, nil
	}
	_, _, err = t.fail(TerminalError, errors.New("model returned an empty answer without tool calls"))
	return true, true, false, err
}

// isEmptyReplyText reports whether reply text carries no visible content:
// whitespace plus zero-width/BOM runes a model can emit to look non-empty.
func isEmptyReplyText(s string) bool {
	return strings.TrimFunc(s, func(r rune) bool {
		return unicode.IsSpace(r) || r == '\u200b' || r == '\u200c' || r == '\u200d' || r == '\ufeff'
	}) == ""
}

// toolBatchMadeProgress reports whether a tool batch produced at least one
// successful tool result. Denied/skipped calls (ToolError), guidance
// deferrals, not-executed and stop-pending results are not progress.
func toolBatchMadeProgress(msgs []llm.Message) bool {
	for _, m := range msgs {
		if m.Role != "tool" || m.ToolError {
			continue
		}
		switch m.Kind {
		case guidanceDeferredKind, notExecutedKind, stopPendingKind:
			continue
		}
		return true
	}
	return false
}
