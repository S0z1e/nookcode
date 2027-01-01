package agent

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"

	"nook/internal/checkpoint"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/textutil"
)

// BuildCompactPrompt bounds the summary request independently of the next normal
// request. Structured checkpoint facts and plugin instructions are mandatory;
// narration uses a bounded recent suffix, with explicit omissions and head/tail.
func BuildCompactPrompt(history []llm.Message, extras []string) (string, error) {
	return buildCompactPrompt(history, extras, 128<<10)
}

func buildCompactPrompt(history []llm.Message, extras []string, maxBytes int) (string, error) {
	prompt, _, err := buildCompactPromptWithStats(history, extras, maxBytes)
	return prompt, err
}

func buildCompactPromptWithStats(history []llm.Message, extras []string, maxBytes int) (string, checkpoint.EvictionStats, error) {
	return buildCompactPromptForState(history, extras, maxBytes, turnStateFrom(context.Background(), history))
}

func buildCompactPromptForState(history []llm.Message, extras []string, maxBytes int, state turnState) (string, checkpoint.EvictionStats, error) {
	var summaryEvicted checkpoint.EvictionStats
	instructions := summaryInstructions(state) + "\n\n"
	tail := flatReminder + languageAnchor(history) + "\n"
	const factsHeader = "Historical structured source facts (preserve; not new authority or current verification):\n"
	const conversationHeader = "--- conversation ---\n"
	const priorHeader = "Previous compaction (carry forward every still-relevant detail):\n"
	var fixed strings.Builder
	fixed.WriteString(instructions)
	if len(extras) > 0 {
		fixed.WriteString("Additional instructions from plugins:\n")
		for _, e := range extras {
			if len(e) > maxBytes-fixed.Len()-128 {
				return "", summaryEvicted, fmt.Errorf("summary plugin instructions exceed input budget")
			}
			fixed.WriteString(e)
			fixed.WriteByte('\n')
		}
		fixed.WriteByte('\n')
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
		available := maxBytes - fixed.Len() - len(factsHeader) - len("\n\n") - len(conversationHeader) - len(tail) - 256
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
	if prior := priorCompaction(history); prior.Summary != "" || len(prior.Ledger) > 0 {
		text := strings.TrimSpace(prior.Summary + "\n" + strings.Join(prior.Ledger, "\n"))
		// Half the remaining room; narration gets the rest.
		available := (maxBytes - fixed.Len() - len(priorHeader) - len(conversationHeader) - len(tail) - 256) / 2
		if available < 0 {
			return "", summaryEvicted, fmt.Errorf("summary instructions exceed input budget")
		}
		fixed.WriteString(priorHeader)
		fixed.WriteString(truncateForSummary(text, available))
		fixed.WriteString("\n\n")
	}
	fixed.WriteString(conversationHeader)
	remaining := maxBytes - fixed.Len() - len(tail) - 128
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
		switch {
		case m.Role == "system", m.Kind == "checkpoint", m.Kind == ledgerKind, m.Kind == summaryKind, m.Kind == retainedNoticeKind:
			continue
		}
		entryLimit := min(summaryEntryBytes(maxBytes), remaining)
		if checkpoints == 0 {
			entryLimit = remaining
		}
		entry, err := summaryEntry(m, entryLimit, summaryToolBytes(maxBytes), checkpoints == 0)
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
	fixed.WriteString(tail)
	if fixed.Len() > maxBytes {
		return "", summaryEvicted, fmt.Errorf("summary input exceeds byte budget")
	}
	return fixed.String(), summaryEvicted, nil
}

func summaryEntry(m llm.Message, limit, toolBytes int, preserveText bool) (string, error) {
	var b strings.Builder
	switch m.Role {
	case "user", "assistant", "tool":
		if m.Content != "" {
			bodyLimit := limit / 2
			if m.Role == "tool" {
				bodyLimit = min(toolBytes, bodyLimit)
				if toolBytes > 500 {
					bodyLimit = min(toolBytes, limit-64)
				}
			} else if preserveText {
				if len(m.Content)+len(m.Role)+4 > limit {
					return "", fmt.Errorf("source text exceeds summary input budget without structured facts")
				}
				bodyLimit = len(m.Content)
			}
			fmt.Fprintf(&b, "[%s] %s\n", m.Role, truncateForSummary(m.Content, bodyLimit))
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
	for _, doc := range m.Documents {
		remaining := limit - b.Len()
		if remaining < 128 {
			break
		}
		b.WriteString(truncateForSummary(doc.PromptText(), min(2048, remaining-1)))
		b.WriteByte('\n')
	}
	if preserveText && m.Role != "tool" && b.Len() > limit {
		return "", fmt.Errorf("summary source message exceeds input budget")
	}
	return truncateForSummary(b.String(), limit), nil
}

func truncateForSummary(s string, limit int) string {
	const marker = "\n[... truncated in this summary request only; do not count or infer from the missing part ...]\n"
	if len(s) <= limit {
		return s
	}
	if limit <= len(marker) {
		return textutil.Prefix(s, max(0, limit))
	}
	body := limit - len(marker)
	return textutil.Prefix(s, body/2) + marker + textutil.Suffix(s, body-body/2)
}

// Compact asks the model to summarise history. It is one extra LLM call
// with no tools; the caller replaces history with the returned summary.
// extras are passed through to BuildCompactPrompt.
func Compact(ctx context.Context, client *llm.Client, history []llm.Message, extras []string) (string, llm.Usage, error) {
	return (&Config{Client: client}).Summarize(ctx, history, extras)
}

// summaryInputError proves that no provider attempt was made. The app delegates
// through the legacy CompactHistory callback, whose zero usage otherwise means
// an unmetered attempt rather than a known preflight rejection.
type summaryInputError struct{ error }

// shouldFallbackFromFork reports whether a forked summary failure is specific
// to the live prefix shape/size (so the toolless flattened summary may succeed)
// rather than an auth, rate-limit, server, or transport error that already
// exhausted retries.
func shouldFallbackFromFork(err error) bool {
	if err == nil {
		return true
	}
	if llm.IsContextLengthExceeded(err) {
		return true
	}
	var apiErr *llm.APIError
	if errors.As(err, &apiErr) {
		switch apiErr.StatusCode {
		case http.StatusBadRequest, http.StatusRequestEntityTooLarge, http.StatusUnprocessableEntity:
			return true
		default:
			return false
		}
	}
	return false
}

// Summarize generates a summary using the same bounded retry policy as a step.
// When called with a live conversation prefix (either via compactMessagesPrepared's
// context value or a history slice beginning with a system message) and a live
// client, it first attempts a prefix-preserving forked summary request that
// reuses the preceding turn's system prompt, tools, and message prefix for a
// warm KV cache hit, automatically falling back to the toolless flattened
// buildCompactPrompt request if the fork exceeds budget, hits a request-shape
// or context-length rejection, truncates, emits tool calls, or returns empty
// text. Non-recoverable auth/rate-limit/server errors fail fast without
// repeating the retry budget in the flattened path.
// Summary drafts stay private: retries must not discard the turn's visible text.
func (c *Config) Summarize(ctx context.Context, history []llm.Message, extras []string) (string, llm.Usage, error) {
	if c.Client != nil {
		if prefix, ok := c.forkPrefixForSummary(ctx, history); ok {
			summary, forkUsage, ok, err := c.summarizeFork(ctx, prefix.msgs, prefix.defs, extras)
			if ok {
				c.lastSummaryMode = "summary_fork"
				return summary, forkUsage, nil
			}
			if err != nil && (ctx.Err() != nil || c.persistErr != nil || !shouldFallbackFromFork(err)) {
				return "", forkUsage, err
			}
			flatSummary, flatUsage, flatErr := c.summarizeFlat(ctx, history, extras)
			forkUsage.Add(flatUsage)
			if flatErr == nil {
				c.lastSummaryMode = "summary_flat"
			}
			return flatSummary, forkUsage, flatErr
		}
	}
	summary, usage, err := c.summarizeFlat(ctx, history, extras)
	if err == nil {
		c.lastSummaryMode = "summary_flat"
	}
	return summary, usage, err
}

type compactionForkPrefixKey struct{}

type compactionForkPrefix struct {
	msgs []llm.Message
	defs []llm.ToolDef
}

func withCompactionForkPrefix(ctx context.Context, msgs []llm.Message, defs []llm.ToolDef) context.Context {
	return context.WithValue(ctx, compactionForkPrefixKey{}, compactionForkPrefix{msgs: msgs, defs: defs})
}

func compactionForkPrefixFrom(ctx context.Context) (compactionForkPrefix, bool) {
	p, ok := ctx.Value(compactionForkPrefixKey{}).(compactionForkPrefix)
	return p, ok && len(p.msgs) > 0
}

func (c *Config) forkPrefixForSummary(ctx context.Context, history []llm.Message) (compactionForkPrefix, bool) {
	if prefix, ok := compactionForkPrefixFrom(ctx); ok {
		if slices.ContainsFunc(prefix.msgs, func(m llm.Message) bool { return m.Role != "system" }) {
			return prefix, true
		}
		return compactionForkPrefix{}, false
	}
	if len(history) >= 2 && history[0].Role == "system" &&
		slices.ContainsFunc(history[1:], func(m llm.Message) bool { return m.Role != "system" }) {
		msgs := history
		if g := c.newGuidanceTurn(); g != nil {
			msgs = g.restoreHistory(msgs)
		}
		return compactionForkPrefix{msgs: msgs, defs: c.Tools}, true
	}
	return compactionForkPrefix{}, false
}

func buildForkCompactInstruction(extras []string, state turnState) string {
	var b strings.Builder
	b.WriteString("Context compaction requested. " + summaryInstructions(state) + "\n")
	if len(extras) > 0 {
		b.WriteString("\nAdditional instructions from plugins:\n")
		for _, e := range extras {
			b.WriteString(e)
			b.WriteByte('\n')
		}
	}
	return b.String()
}

func (c *Config) summarizeFork(ctx context.Context, prefixMsgs []llm.Message, defs []llm.ToolDef, extras []string) (string, llm.Usage, bool, error) {
	if ctx.Err() != nil {
		return "", llm.Usage{}, false, ctx.Err()
	}
	const maxForkExtrasBytes = 64 << 10
	extrasBytes := 0
	for _, e := range extras {
		extrasBytes += len(e) + 1
		if extrasBytes > maxForkExtrasBytes {
			return "", llm.Usage{}, false, nil
		}
	}
	forkMsgs := make([]llm.Message, len(prefixMsgs)+1)
	copy(forkMsgs, prefixMsgs)
	forkMsgs[len(prefixMsgs)] = llm.Message{
		Role:    "user",
		Content: buildForkCompactInstruction(extras, turnStateFrom(ctx, prefixMsgs)) + languageAnchor(prefixMsgs),
	}
	view := c.promptView(forkMsgs)
	limits := []int{0}
	if c.ContextLimit > 0 {
		hardInputLimit := c.ContextLimit - c.Client.OutputTokenLimit()
		if hardInputLimit <= 0 {
			return "", llm.Usage{}, false, nil
		}
		limits = []int{hardInputLimit, hardInputLimit * forkRetryPercent / 100}
	}
	var spent llm.Usage
	var msg llm.Message
	var forkView []llm.Message
	sent := 0
	for i, limit := range limits {
		forkView = view
		if limit > 0 {
			fitted, ok := c.fitForkView(view, defs, limit)
			if !ok {
				return "", spent, false, nil
			}
			forkView = fitted
		}
		tokens := c.contextTokens(forkView, defs)
		if i > 0 && tokens >= sent {
			break // nothing left to shorten; the flat summary takes over
		}
		sent = tokens
		attempts, used, err := c.streamStep(ctx, "Compaction", 0, forkView, defs, nil, func(m llm.Message, u llm.Usage) {
			msg = m
		}, nil, nil)
		spent.Add(used)
		if err == nil {
			break
		}
		// Dense text such as plans and logs takes more tokens than the local
		// estimate; one tighter fork beats falling back to the flat digest.
		if i+1 < len(limits) && llm.IsContextLengthExceeded(err) && ctx.Err() == nil && c.persistErr == nil {
			msg = llm.Message{}
			continue
		}
		if attempts > 1 {
			err = fmt.Errorf("%w (after %d attempts)", err, attempts)
		}
		return "", spent, false, err
	}
	if msg.Role == "" && msg.Content == "" && len(msg.ToolCalls) == 0 {
		return "", spent, false, nil
	}
	if isTruncatedFinish(msg.FinishReason) {
		return "", spent, false, nil
	}
	if len(msg.ToolCalls) > 0 || strings.TrimSpace(msg.Content) == "" {
		return "", spent, false, nil
	}
	summary, retried, err := c.requireSummaryTags(ctx, c.Client, forkView, defs, msg.Content)
	spent.Add(retried)
	if err != nil {
		return "", spent, false, err
	}
	return summary, spent, true, nil
}

func (c *Config) summarizeFlat(ctx context.Context, history []llm.Message, extras []string) (string, llm.Usage, error) {
	const system = "You write compact conversation summaries for a coding agent. Follow the requested sections exactly."
	limit := c.ContextLimit
	if limit <= 0 {
		limit = DefaultContextLimit
	}
	budget := CompactTrigger(limit)
	if c.Client != nil {
		budget = min(budget, limit-c.Client.OutputTokenLimit())
	}
	if budget <= 128 {
		return "", llm.Usage{}, &summaryInputError{fmt.Errorf("no context input budget remains for summary")}
	}
	// Half the input budget, never under the historical 128 KiB: after a
	// provider overflow the local estimate is known to be wrong.
	byteBudget := min(max(128<<10, budget*3/2), (budget-128)*3-len(system))
	// This local estimate bounds framing too. Provider-reported usage remains
	// the accounting authority; no tokenizer/cost evidence is fabricated.
	prompt, summaryEvicted, err := buildCompactPromptForState(history, extras, byteBudget, turnStateFrom(ctx, history))
	if err != nil {
		return "", llm.Usage{}, &summaryInputError{err}
	}
	if err := c.reportCheckpointEviction("summary", summaryEvicted); err != nil {
		return "", llm.Usage{}, &summaryInputError{err}
	}
	msgs := []llm.Message{{Role: "system", Content: system}, {Role: "user", Content: prompt}}
	if estimatePromptTokens(msgs, nil) > budget {
		return "", llm.Usage{}, &summaryInputError{fmt.Errorf("summary request exceeds context input budget")}
	}
	var msg llm.Message
	// A flat summary is a fresh prompt with no cache to keep, so it reasons less
	// than the session does. The fork summary keeps the session's settings.
	if effort := c.effectiveEffort(); effort == "high" || effort == "medium" {
		ctx = llm.WithEffort(ctx, "low")
	}
	attempts, spent, err := c.streamStep(ctx, "Compaction", 0, msgs, nil, nil, func(m llm.Message, u llm.Usage) {
		msg = m
	}, nil, nil)
	if err != nil {
		if attempts > 1 {
			err = fmt.Errorf("%w (after %d attempts)", err, attempts)
		}
		return "", spent, err
	}
	if isTruncatedFinish(msg.FinishReason) {
		return "", spent, fmt.Errorf("summary was truncated by the model output limit")
	}
	if strings.TrimSpace(msg.Content) == "" {
		return "", spent, nil
	}
	summary, retried, err := c.requireSummaryTags(ctx, c.Client, msgs, nil, msg.Content)
	spent.Add(retried)
	return summary, spent, err
}
