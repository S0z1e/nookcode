package agent

import (
	"errors"
	"fmt"
	"strings"

	"nook/internal/llm"
)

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
	if strings.TrimSpace(t.lastText) != "" {
		return false, false, false, nil
	}
	maxRetries := t.c.effectiveEmptyReplyRetries()
	if canContinue && t.emptyReplyRetries < maxRetries {
		t.emptyReplyRetries++
		msg := llm.Message{Role: "user", Kind: "empty_reply_retry", Content: "Your previous response was empty. Please continue the task and give your answer or call the next tool now."}
		t.msgs = append(t.msgs, msg)
		t.c.persist(msg)
		if t.c.persistErr != nil {
			return true, true, false, t.c.persistErr
		}
		if !t.c.waitEmptyReplyRetry(t.ctx, t.emptyReplyRetries, maxRetries) {
			_, _, err := t.fail(TerminalAbort, t.ctx.Err())
			return true, true, false, err
		}
		return true, false, false, nil
	}
	_, _, err = t.fail(TerminalError, errors.New("model returned an empty answer without tool calls"))
	return true, true, false, err
}
