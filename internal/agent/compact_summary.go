package agent

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"

	"nook/internal/checkpoint"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/textutil"
)

const compactSummarySectionSpec = `Summarize for a successor coding agent. Output ONLY the Markdown body using these exact six English headings in order; do NOT wrap it in code fences, call tools, or add preamble/postscript commentary.

Write the body in the conversation's primary language, keeping file paths, function names, commands, verbatim error messages, config keys, and verbatim user quotes untranslated and exact. Never claim unverified completion. Compress tool activity as tool -> purpose -> decisive result/error (no reasoning traces or raw output replays).

## Goal — primary user goal, original intent, and current objective.
## Constraints & Preferences — ONLY user-spoken preferences and soft constraints. Never copy rules from AGENTS.md, CLAUDE.md, project rule files, or the system prompt; never emit a <user-hard-rules> block (code attaches rules separately).
## Progress — use exactly these three subheadings:
### Done (completed verified work with exact paths and commands)
### In Progress (work underway and exact stopping point)
### Blocked (verbatim errors and blockers, or None. if none)
## Key Decisions — choices, reasons, rejected alternatives, exact functions, APIs, and config keys.
## Next Steps — ordered concrete next actions.
## Critical Context — exact paths and why, signatures, error strings, state, and OutputFile paths so the successor need not re-run side-effecting commands.
`

func compactSummaryInstructions(previousSummary string, extras []string) string {
	var b strings.Builder
	b.WriteString(compactSummarySectionSpec)
	if strings.TrimSpace(previousSummary) != "" {
		b.WriteString("\nMODE: update — incrementally merge new conversation progress into the previous summary in <previous-summary>. PRESERVE all existing information unless contradicted by newer facts. Move completed items from In Progress to Done and clear resolved Blocked items. UPDATE Next Steps to remaining work. Remove superseded items, but never drop durable facts, decisions, or paths just to make the summary shorter. Still output exactly the same 6 sections.\n")
	} else {
		b.WriteString("\nMODE: initial — summarize the conversation into one compact, high-signal progress summary in exactly the 6 sections above. Keep it tight (aim for under ~900 words).\n")
	}
	if len(extras) > 0 {
		b.WriteString("\nAdditional instructions from plugins:\n")
		for _, e := range extras {
			b.WriteString(e)
			b.WriteByte('\n')
		}
	}
	if strings.TrimSpace(previousSummary) != "" {
		b.WriteString("\n<previous-summary>\n")
		b.WriteString(strings.TrimSpace(previousSummary))
		b.WriteString("\n</previous-summary>\n")
	}
	b.WriteString("\n")
	return b.String()
}

func truncateToolSummaryOutput(s string, limit int) string {
	const marker = "\n[truncated in summary prompt]\n"
	if len(s) <= limit {
		return s
	}
	if limit >= 1200+len(marker) {
		return textutil.Prefix(s, 800) + marker + textutil.Suffix(s, 400)
	}
	return truncateForSummary(s, limit)
}

var errSummaryTruncated = errors.New("summary was truncated by the model output limit")

// summaryDesiredMaxTokens is the default summary output cap. Reasoning models
// (e.g. hy4) spend reasoning tokens from the same completion budget, so a small
// non-reasoning cap truncates summaries mid-thought and wastes a full call.
const summaryDesiredMaxTokens = 16384

// summaryOutputBudget returns MaxTokens and reasoning Effort for a summary call
// given its estimated input tokens. Effort is forced to "low" to curb reasoning
// burn, and MaxTokens is bounded by remaining context window headroom.
func (c *Config) summaryOutputBudget(inTokens int) (maxTokens int, effort string) {
	maxTokens = summaryDesiredMaxTokens
	if c.Client != nil && c.Client.MaxTokens > maxTokens {
		maxTokens = min(c.Client.MaxTokens, 32768)
	}
	if c.ContextLimit > 0 {
		room := c.ContextLimit - inTokens - 128
		if room >= 1024 {
			maxTokens = min(maxTokens, room)
		} else {
			maxTokens = max(128, room)
		}
	}
	return maxTokens, "low"
}

// errCompactionBudget marks compaction failures caused by preserved context or
// checkpoint size budgets (as opposed to provider/network/auth failures).
// Automatic compaction treats these as recoverable via LLM-free fallbacks and
// must never let them permanently lock subsequent turns of a session.
var errCompactionBudget = errors.New("compaction budget exceeded")

func wrapBudgetErr(err error) error {
	if err == nil {
		return nil
	}
	return fmt.Errorf("%w: %w", errCompactionBudget, err)
}

func isCheckpointSizeErr(err error) bool {
	if err == nil {
		return false
	}
	s := err.Error()
	return strings.Contains(s, "checkpoint exceeds") || strings.Contains(s, "invalid or oversized checkpoint text")
}

func (c *Config) effectiveCompactThreshold() float64 {
	if c == nil || c.CompactThreshold <= 0 || c.CompactThreshold >= 1 || math.IsNaN(c.CompactThreshold) {
		return CompactThreshold
	}
	return c.CompactThreshold
}

// replacementContentByteBudget returns how many replacement content bytes fit
// inside contextBudget() according to estimatePromptTokens (which estimates
// (totalBytes+2)/3 tokens over promptView plus tool schemas). It accounts for
// system messages, tool schemas, closing instructions and per-message framing.
func (c *Config) replacementContentByteBudget(system []llm.Message, defs []llm.ToolDef, prepare *checkpointPreparation) int {
	budget := c.contextBudget()
	if c.ContextLimit <= 0 || budget <= 0 {
		return 1 << 20
	}
	base := append([]llm.Message{}, system...)
	if !slices.ContainsFunc(base, func(m llm.Message) bool { return m.Role == "system" }) {
		base = append([]llm.Message{{Role: "system", Content: c.System + verificationInstructions(c.Verification)}}, base...)
	}
	if prepare != nil && prepare.closing != nil {
		base = append(base, *prepare.closing)
	}
	baseBytes, _ := estimatePromptStats(c.promptView(base), defs)
	// 4 KiB reserve covers per-message framing of replacement entries,
	// checkpointNotice, "Previous conversation summary:" prefix and rounding.
	avail := budget*3 - baseBytes - 4096
	if avail < 0 {
		return 0
	}
	return avail
}

func prepareToolsOrConfig(c *Config, prepare *checkpointPreparation) []llm.ToolDef {
	if prepare != nil {
		return prepare.tools(c)
	}
	c.ensureSearchedToolsMounted()
	return c.Tools
}

func (c *Config) buildCompactReplacement(history []llm.Message, beforeTask checkpoint.State, task *llm.Message, facts llm.Message, summary, rulesBlock, roleBlock string) []llm.Message {
	var replacement []llm.Message
	if hasCheckpointFacts(beforeTask) {
		if baseline, err := checkpointMessage(beforeTask); err == nil {
			replacement = append(replacement, baseline)
		}
	}
	if task != nil {
		replacement = append(replacement, *task)
	}
	if roleBlock != "" {
		replacement = append(replacement, llm.Message{Role: "user", Kind: roleContextKind, Content: roleBlock})
	}
	replacement = append(replacement, llm.Message{Role: "user", Kind: "summary", Content: "Previous conversation summary:\n" + summary})
	if rulesBlock != "" {
		// Fixed position immediately after the summary message; Role user means
		// tool-output pruning never touches it, and code re-attaches it verbatim
		// after every later compaction.
		replacement = append(replacement, llm.Message{Role: "user", Kind: userHardRulesKind, Content: rulesBlock})
	}
	replacement = append(replacement, facts)
	if stMeta, ok := c.compactSearchedToolsMessage(history); ok {
		replacement = append(replacement, stMeta)
	}
	return replacement
}

// commitTruncatedSummaryFallback never installs a half-written summary after
// the summarizer hit its output token limit. It prefers LLM-free checkpoint
// pruning; otherwise it retains the previous summary plus the fresh structured
// facts checkpoint (and always the code-attached hard rules and role context).
func (c *Config) commitTruncatedSummaryFallback(ctx context.Context, msgs []llm.Message, usage llm.Usage, archiveName string, beforeTask checkpoint.State, task *llm.Message, facts llm.Message, rulesBlock, roleBlock string, prepare *checkpointPreparation, started time.Time) ([]llm.Message, llm.Usage, error) {
	if ctx.Err() != nil {
		return nil, usage, ctx.Err()
	}
	defs := prepareToolsOrConfig(c, prepare)
	stats := CompactStats{Mode: "prune", BeforeMessages: countNonSystemMessages(msgs)}
	if pruned, n, ok := c.pruneCheckpointWithStats(msgs, defs); ok {
		stats.PrunedOutputs = n
		candidate := pruned
		if rulesBlock != "" && !slices.ContainsFunc(candidate, func(m llm.Message) bool { return m.Kind == userHardRulesKind }) {
			candidate = append(candidate, llm.Message{Role: "user", Kind: userHardRulesKind, Content: rulesBlock})
		}
		if prepare == nil {
			if committed, u, err := c.commitCheckpointWithStats(candidate, usage, archiveName, defs, stats, started); err == nil {
				return committed, u, nil
			}
		} else if prepared, err := prepare.apply(ctx, c, candidate, defs); err == nil {
			if committed, u, err := c.commitCheckpointWithStats(prepared, usage, archiveName, defs, stats, started); err == nil {
				return committed, u, nil
			}
		}
	}
	prevSummary := latestSummaryContent(msgs)
	fallbackSummaries := []string{prevSummary, ""}
	for _, prev := range fallbackSummaries {
		text := "(Previous summary omitted after truncated summary response; rely on structured checkpoint facts and the archived transcript.)"
		if prev != "" {
			text = prev
		}
		replacement := c.buildCompactReplacement(msgs, beforeTask, task, facts, text, rulesBlock, roleBlock)
		var system []llm.Message
		for _, m := range msgs {
			if m.Role == "system" {
				system = append(system, m)
			}
		}
		candidate := append(system, replacement...)
		if prepare != nil {
			prepared, err := prepare.apply(ctx, c, candidate, defs)
			if err != nil {
				continue
			}
			candidate = prepared
		}
		st := CompactStats{Mode: "summary_fallback", BeforeMessages: countNonSystemMessages(msgs)}
		if committed, u, err := c.commitCheckpointWithStats(candidate, usage, archiveName, defs, st, started); err == nil {
			return committed, u, nil
		}
	}
	return nil, usage, wrapBudgetErr(fmt.Errorf("compact before next model call: %w (fallback could not fit budget)", errSummaryTruncated))
}

// commitMinimalBudgetCheckpoint is the last-resort LLM-free compaction fallback
// for automatic compaction when normal summary/checkpoint compaction exceeds
// byte or context input budgets. It writes only strictly in-budget bounded
// fields: a bounded active task, bounded hard rules and role context, the prior
// summary (or a short pointer note) and a minimal validated checkpoint state.
// It never mutates the session unless a candidate passes every preflight check.
func (c *Config) commitMinimalBudgetCheckpoint(ctx context.Context, msgs []llm.Message, usage llm.Usage, prepare *checkpointPreparation, started time.Time) ([]llm.Message, llm.Usage, error) {
	defs := prepareToolsOrConfig(c, prepare)
	var system, history []llm.Message
	for _, m := range msgs {
		if m.Role == "system" {
			system = append(system, m)
		} else {
			history = append(history, m)
		}
	}
	var task *llm.Message
	for i := len(history) - 1; i >= 0; i-- {
		if session.IsTurnStart(history[i]) {
			cp := history[i]
			task = &cp
			break
		}
	}
	prevSummary := latestSummaryContent(msgs)
	if strings.TrimSpace(prevSummary) == "" {
		prevSummary = "(Prior conversation compacted via minimal budget fallback; see user hard rules, structured task and archived transcript.)"
	}
	roleFull := extractRoleContextBlock(history)
	availContent := c.replacementContentByteBudget(system, defs, prepare)
	if availContent < 2048 {
		availContent = 2048
	}

	for _, mult := range []float64{1.0, 0.7, 0.5, 0.3, 0.2} {
		if ctx.Err() != nil || c.persistErr != nil {
			return nil, usage, ctx.Err()
		}
		avail := float64(availContent) * mult
		// Shares sum to 0.78 of avail, leaving ample slack for framing and notices.
		taskCap := max(128, int(avail*0.10))
		rulesCap := max(256, int(avail*0.16))
		roleCap := max(128, int(avail*0.07))
		summaryCap := max(256, int(avail*0.20))
		cpCap := max(1024, int(avail*0.25))

		st := checkpoint.State{Version: checkpoint.Version}
		var boundedTask *llm.Message
		if task != nil {
			t := *task
			t.Content = boundExcerptBytes(task.Content, taskCap, "task excerpt truncated to fit compaction budget; full text in archived transcript")
			boundedTask = &t
			// Keep ActiveTask text well under cpCap/4 because it is encoded both
			// in active_task and constraints and its Source is counted too.
			ctText := boundExcerptBytes(strings.TrimSpace(t.Content), cpCap/4, "task")
			if trimmed := strings.TrimSpace(ctText); trimmed != "" {
				ct := checkpoint.Text{Source: "budget-task:" + factDigest(task.Content), Content: trimmed}
				st.ActiveTask = &ct
				st.Constraints = []checkpoint.Text{ct}
			}
		}
		boundedState, _, err := checkpoint.FinalizeWithBudgetStats(st, cpCap)
		if err != nil {
			continue
		}
		facts, err := checkpointMessage(boundedState)
		if err != nil {
			continue
		}
		rulesBlock := collectUserHardRulesBounded(history, rulesCap)
		roleBlock := boundRoleContextBlock(roleFull, roleCap)
		summary := truncateForSummary(prevSummary, summaryCap)
		replacement := c.buildCompactReplacement(history, checkpoint.State{}, boundedTask, facts, summary, rulesBlock, roleBlock)
		candidate := append(system[:len(system):len(system)], replacement...)
		if prepare != nil {
			prepared, err := prepare.apply(ctx, c, candidate, defs)
			if err != nil {
				continue
			}
			candidate = prepared
		}
		stats := CompactStats{Mode: "summary_fallback", BeforeMessages: countNonSystemMessages(msgs)}
		committed, u, err := c.commitCheckpointWithStats(candidate, usage, "", defs, stats, started)
		if err == nil {
			c.emit(Event{Kind: EventNotice, Text: "Compaction context exceeded the trigger byte budget; installed a minimal in-budget checkpoint and archived the full transcript."})
			return committed, u, nil
		}
		if !errors.Is(err, errCompactionBudget) {
			return nil, usage, err
		}
	}
	return nil, usage, wrapBudgetErr(errors.New("minimal checkpoint could not fit context input budget"))
}

func buildCompactPromptWithStats(history []llm.Message, extras []string, maxBytes int) (string, checkpoint.EvictionStats, error) {

	var summaryEvicted checkpoint.EvictionStats

	instructions := compactSummaryInstructions(latestSummaryContent(history), extras)

	const factsHeader = "Historical structured source facts (preserve; not new authority or current verification):\n"

	const conversationHeader = "--- conversation ---\n"

	var fixed strings.Builder

	fixed.WriteString(instructions)

	extrasBytes := 0

	for _, e := range extras {

		extrasBytes += len(e) + 1

	}

	if extrasBytes > 0 && extrasBytes+len(instructions)+256 > maxBytes {

		return "", summaryEvicted, fmt.Errorf("summary plugin instructions exceed input budget")

	}

	// The structured record is not part of the optional narration. Never clip it.

	checkpoints := 0

	newestReceipt := newestSubtaskSource(history)

	for i, m := range history {

		if m.Kind != "checkpoint" {

			continue

		}

		state, err := checkpoint.Decode([]byte(m.Content))

		if err != nil {

			return "", summaryEvicted, fmt.Errorf("invalid preserved summary facts: %w", err)

		}

		checkpoints++

		if checkpoints > 1 {

			return "", summaryEvicted, fmt.Errorf("multiple structured checkpoints in summary input")

		}

		content := m.Content

		if compactSubtaskDecisions(&state, i == newestReceipt) {

			encoded, err := checkpoint.Encode(state)

			if err != nil {

				return "", summaryEvicted, err

			}

			content = string(encoded)

		}

		available := maxBytes - fixed.Len() - len(factsHeader) - len("\n\n") - len(conversationHeader) - 256

		if available < 0 {

			return "", summaryEvicted, fmt.Errorf("summary instructions exceed input budget")

		}

		if len(content) > available {

			fitted, stats, err := checkpoint.EncodeForSummaryStats(state, available)

			if err != nil {

				return "", summaryEvicted, fmt.Errorf("structured checkpoint exceeds summary input budget: %w", err)

			}

			summaryEvicted.Add(stats)

			content = string(fitted)

		}

		fixed.WriteString(factsHeader)

		fixed.WriteString(content)

		fixed.WriteString("\n\n")

	}

	fixed.WriteString(conversationHeader)

	remaining := maxBytes - fixed.Len() - 128

	if remaining < 128 {

		return "", summaryEvicted, fmt.Errorf("summary instructions exceed input budget")

	}

	var recent []string

	omitted := 0

	for i := len(history) - 1; i >= 0; i-- {

		if len(recent) >= 2048 || remaining < 128 {

			if checkpoints == 0 {

				return "", summaryEvicted, fmt.Errorf("summary narration exceeds input budget without preserved structured facts")

			}

			omitted = i + 1

			break

		}

		m := history[i]

		if m.Kind == session.SubtaskResultKind {

			m.Content = subtaskContextText(m, i == newestReceipt)

		}

		if m.Kind == "checkpoint" || m.Role == "system" || m.Kind == "summary" || m.Kind == userHardRulesKind || m.Kind == roleContextKind || m.Kind == searchedToolsKind {

			continue

		}

		entryLimit := min(4096, remaining)

		if checkpoints == 0 {

			entryLimit = remaining

		}

		entry, err := summaryEntry(m, entryLimit, checkpoints == 0)

		if err != nil {

			return "", summaryEvicted, err

		}

		if entry == "" {

			continue

		}

		recent = append(recent, entry)

		remaining -= len(entry)

	}

	if omitted > 0 {

		fmt.Fprintf(&fixed, "[omitted %d earlier narration messages; consult the transcript archive for full details]\n", omitted)

	}

	for i := len(recent) - 1; i >= 0; i-- {

		fixed.WriteString(recent[i])

	}

	if fixed.Len() > maxBytes {

		return "", summaryEvicted, fmt.Errorf("summary input exceeds byte budget")

	}

	return fixed.String(), summaryEvicted, nil

}

func summaryEntry(m llm.Message, limit int, preserveText bool) (string, error) {

	var b strings.Builder

	switch m.Role {

	case "user", "assistant", "tool":

		if m.Content != "" {

			bodyLimit := limit / 2

			if m.Role == "tool" {

				if bodyLimit >= 1200 {

					b.WriteString("[tool] ")

					b.WriteString(truncateToolSummaryOutput(m.Content, 1200))

					b.WriteByte('\n')

				} else {

					bodyLimit = min(1200, bodyLimit)

					fmt.Fprintf(&b, "[tool] %s\n", truncateForSummary(m.Content, bodyLimit))

				}

				bodyLimit = 0

			} else if preserveText {

				if len(m.Content)+len(m.Role)+4 > limit {

					return "", fmt.Errorf("source text exceeds summary input budget without structured facts")

				}

				bodyLimit = len(m.Content)

			}

			if bodyLimit > 0 {

				fmt.Fprintf(&b, "[%s] %s\n", m.Role, truncateForSummary(m.Content, bodyLimit))

			}

		}

	default:

		return "", nil

	}

	for _, call := range m.ToolCalls {

		if b.Len()+128 > limit {

			b.WriteString("[additional tool calls omitted]\n")

			break

		}

		fmt.Fprintf(&b, "[assistant tool call] %s %s\n", truncateForSummary(call.Function.Name, 128), truncateForSummary(call.Function.Arguments, min(500, limit-b.Len()-64)))

	}

	for _, img := range m.Images {

		if b.Len()+128 > limit {

			b.WriteString("[additional image references omitted]\n")

			break

		}

		fmt.Fprintf(&b, "[image reference] %s sha256=%s media=%s\n", truncateForSummary(img.Path, 256), truncateForSummary(img.Digest, 64), truncateForSummary(img.MediaType, 64))

	}

	for _, file := range m.Files {

		remaining := limit - b.Len()

		if remaining < 128 {

			break

		}

		b.WriteString(truncateForSummary(file.PromptText(), min(2048, remaining-1)))

		b.WriteByte('\n')

	}

	if preserveText && m.Role != "tool" && b.Len() > limit {

		return "", fmt.Errorf("summary source message exceeds input budget")

	}

	return truncateForSummary(b.String(), limit), nil

}
