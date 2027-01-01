package agent

import (
	"context"
	"slices"
	"strings"

	"nook/internal/llm"
	"nook/internal/textutil"
)

const maxSummaryRetries = 4

const (
	summaryOpenActive  = "You have been working on the task described above but have not yet completed it. Write a continuation summary that will allow you (or another instance of yourself) to resume work efficiently in a future context window where the full conversation history will NOT be available - only this summary."
	summaryOpenSettled = "Your last reply above answered the user's latest request, and the conversation is waiting for the user's next message. Write a summary that will allow you (or another instance of yourself) to continue this conversation in a future context window where the full conversation history will NOT be available - only this summary. Record the latest request as answered; do not plan to redo it."
	summaryOpenStopped = "The latest turn above ended without a final reply: it was stopped by the user or failed, and the conversation is waiting for the user's next message. Write a summary that will allow you (or another instance of yourself) to continue this conversation in a future context window where the full conversation history will NOT be available - only this summary. Record that turn as stopped, with the state it reached; do not plan to resume it unless the user asks."
)

// turnState is where compaction falls relative to the turns it compacts.
type turnState int

const (
	turnActive  turnState = iota // inside a running turn
	turnSettled                  // between turns; the last one ended with a final reply
	turnStopped                  // between turns; the last one ended without one
)

type turnStateKey struct{}

// turnStateFrom returns the state recorded for this compaction, or derives
// it from msgs when the summary is requested outside the compaction path.
func turnStateFrom(ctx context.Context, msgs []llm.Message) turnState {
	if state, ok := ctx.Value(turnStateKey{}).(turnState); ok {
		return state
	}
	if conversationSettled(msgs) {
		return turnSettled
	}
	return turnActive
}

const summaryRules = ` Your summary must be structured, concise, and actionable. Optimize for enabling immediate resumption with zero redundant work. Preserve exact file paths, symbols, commands and verification/error status, and never claim unverified completion. Do NOT call any tools; reply with plain text only.

Record only what the conversation contains: the user's requests, the actions taken, tool results, and what the assistant stated. Facts copied from tool output, such as what a file defines, are fine. Do not add analysis, findings, suspected bugs or recommendations the assistant never stated, do not invent totals, plans or deadlines the user did not give, and do not predict what the user will ask next.

Compare each user request with what was actually done. Mark every requested part that was not done as not done and list it under Next Steps; never restate a request to match the work. When an assistant conclusion has no support in the tool output it relied on, or that output contradicts it, add "(not supported by tool output)" after it. Only flag it: do not supply a corrected conclusion or explanation of your own, and do not interpret codes or states (exit codes, status names, error classes) beyond what the output itself says.

Some tool results may be shortened or omitted in this request (marked as shortened, truncated or omitted). Do not guess what the missing parts contained; state that only part was seen, and point to re-reading the source when it matters.

Write the summary in the language the user writes in, keeping code, paths and identifiers verbatim. Do not discuss the choice of language.

Context compaction replaces earlier SKILL.md reads. Include under Active Context a **Retained Skills** list naming only skills loaded with load_skill that are still needed, or "none".

Use exactly these seven sections:
1. Task Overview — core request, success criteria, deliverables; target IDs, URLs and recipients; scope boundaries; clarified ambiguities
2. Progress — completed work with specific references such as file paths
3. Technical Context & Decisions — requirements, constraints, key decisions and their rationale
4. Errors & Fixes — every error and how it was fixed; abandoned approaches and why
5. Active Context — external resources, sessions, environment and multi-agent context; intermediate results and assumptions; dependencies; Retained Skills
6. Next Steps — exhaustively: remaining steps, files, verification, cleanup and blockers
7. Commitments & Constraints — rules, roles, formats, preferences and boundaries the user set, and promises the assistant made. End each item with its source as a short verbatim quote, such as (user: "reply in Chinese") or (assistant promised: "I will rerun the tests"); omit any item without one. The assistant's own habits, templates and earlier recommendations are not commitments

Be concise but complete - err on the side of including concrete details needed to prevent duplicate work, omitted plan steps, repeated mistakes, or broken promises.
Wrap your response in <summary></summary> tags.`

// summaryInstructions frames the request by where compaction falls.
func summaryInstructions(state turnState) string {
	switch state {
	case turnSettled:
		return summaryOpenSettled + summaryRules
	case turnStopped:
		return summaryOpenStopped + summaryRules
	}
	return summaryOpenActive + summaryRules
}

const languageAnchorBytes = 200

// flatReminder closes a flat summary request: its rules sit before a long
// transcript, where a fast model loses track of them.
const flatReminder = "\n--- end of conversation ---\nReminder: record only what the conversation above contains; mark requested parts that were not done as not done; add \"(not supported by tool output)\" after assistant conclusions the tool output does not support or contradicts, without correcting them; add no analysis of your own; use the seven sections inside <summary></summary> tags."

// languageAnchor quotes the latest user request so the summary follows its
// language; an abstract "the user's language" rule alone was ignored.
func languageAnchor(msgs []llm.Message) string {
	if text := latestRequestText(msgs); text != "" {
		return "\n\nWrite the summary in the same language and script as this latest user message: «" + requestQuote(text) + "»"
	}
	return ""
}

// requestQuote bounds a quoted user request on a rune boundary.
func requestQuote(text string) string {
	if len(text) > languageAnchorBytes {
		return textutil.Prefix(text, languageAnchorBytes) + "…"
	}
	return text
}

// conversationSettled reports whether the newest real message is a final
// assistant reply, i.e. compaction runs between turns rather than inside one.
func conversationSettled(msgs []llm.Message) bool {
	for _, m := range slices.Backward(msgs) {
		switch m.Kind {
		case "checkpoint", "turn_context", guidanceMessageKind, retainedNoticeKind, emptyReplyRetryKind:
			continue
		}
		if m.Role == "system" {
			continue
		}
		return m.Role == "assistant" && len(m.ToolCalls) == 0 && strings.TrimSpace(m.Content) != "" && !isTruncatedFinish(m.FinishReason)
	}
	return false
}

const summaryFeedback = "That response did not contain a non-empty <summary></summary> block. Reply again with the full summary wrapped in <summary></summary> tags, and no tool calls."

// extractSummary returns the body between the outermost summary tags.
func extractSummary(s string) (string, bool) {
	_, rest, ok := strings.Cut(s, "<summary>")
	end := strings.LastIndex(rest, "</summary>")
	if !ok || end < 0 {
		return "", false
	}
	body := strings.TrimSpace(rest[:end])
	return body, body != ""
}

// requireSummaryTags retries an untagged draft with feedback, then settles for
// the latest non-empty text: a usable summary beats a failed turn.
func (c *Config) requireSummaryTags(ctx context.Context, client *llm.Client, request []llm.Message, defs []llm.ToolDef, draft string) (string, llm.Usage, error) {
	var spent llm.Usage
	for range maxSummaryRetries {
		if body, ok := extractSummary(draft); ok {
			return body, spent, nil
		}
		next := append(slices.Clone(request),
			llm.Message{Role: "assistant", Content: draft},
			llm.Message{Role: "user", Content: summaryFeedback})
		if c.ContextLimit > 0 && client != nil && estimatePromptTokens(next, defs) > c.ContextLimit-client.OutputTokenLimit() {
			break
		}
		var reply llm.Message
		_, usage, err := c.streamStepWithClient(ctx, client, "Compaction", 0, next, defs, nil, func(m llm.Message, _ llm.Usage) {
			reply = m
		}, nil, nil)
		spent.Add(usage)
		if err != nil {
			if ctx.Err() != nil || c.persistErr != nil {
				return "", spent, err
			}
			break
		}
		if !isTruncatedFinish(reply.FinishReason) && len(reply.ToolCalls) == 0 && strings.TrimSpace(reply.Content) != "" {
			draft = reply.Content
		}
	}
	if body, ok := extractSummary(draft); ok {
		return body, spent, nil
	}
	return strings.TrimSpace(draft), spent, nil
}
