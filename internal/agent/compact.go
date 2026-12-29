package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"nook/internal/checkpoint"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/textutil"
	"nook/internal/tools"
)

const (
	// DefaultContextLimit matches the conservative config fallback.
	DefaultContextLimit = 128000
	// CompactThreshold is the fraction of the window that triggers compaction.
	CompactThreshold = 0.7
)

// ShouldCompact reports whether the last call's prompt tokens (the current
// context size, since history is resent in full each time) hit the trigger.
func ShouldCompact(lastPromptTokens, contextLimit int) bool {
	if contextLimit <= 0 {
		contextLimit = DefaultContextLimit
	}
	return lastPromptTokens >= int(float64(contextLimit)*CompactThreshold)
}

// ClampOutputLimit ensures maxTokens leaves usable input budget within
// contextLimit. Some model catalogs set maxTokens equal to contextWindow
// (meaning a shared total limit); reserving the entire window for output
// would leave no input budget for prompts or compaction summaries.
func ClampOutputLimit(maxTokens, contextLimit int) int {
	if maxTokens <= 0 || contextLimit <= 0 {
		return maxTokens
	}
	if contextLimit-maxTokens > 128 {
		return maxTokens
	}
	safe := contextLimit - int(float64(contextLimit)*CompactThreshold)
	if safe < 1 {
		safe = 1
	}
	return min(maxTokens, safe)
}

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

func truncateForSummary(s string, limit int) string {
	const marker = "\n[truncated in summary prompt]\n"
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

func buildForkCompactInstruction(extras []string, previousSummary ...string) string {
	prev := ""
	if len(previousSummary) > 0 {
		prev = previousSummary[0]
	}
	return "Context compaction requested. Summarize the conversation above into a compact handoff brief for the successor agent. Do NOT call any tools. Keep internal reasoning brief and concise so reasoning plus the summary body comfortably fit within the output token limit.\n\n" + compactSummaryInstructions(prev, extras)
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
		Content: buildForkCompactInstruction(extras, latestSummaryContent(prefixMsgs)),
	}
	forkView := c.promptView(forkMsgs)
	if c.ContextLimit > 0 {
		hardInputLimit := c.ContextLimit - c.Client.OutputTokenLimit()
		if hardInputLimit <= 0 {
			return "", llm.Usage{}, false, nil
		}
		if estimatePromptTokens(forkView, defs) > hardInputLimit || c.contextTokens(forkView, defs) > hardInputLimit {
			return "", llm.Usage{}, false, nil
		}
	}
	inTokens := max(estimatePromptTokens(forkView, defs), c.contextTokens(forkView, defs))
	maxTokens, effort := c.summaryOutputBudget(inTokens)
	if maxTokens < 1024 {
		// Not enough window headroom left for a low-effort summary; let the
		// compact flattened summary request try instead.
		return "", llm.Usage{}, false, nil
	}
	var msg llm.Message
	// Keep prompt messages and tools identical to live turns so the prompt KV
	// cache prefix is reused, while overriding only request-level generation
	// parameters (reasoning_effort / max_tokens) for the summary response.
	summaryCtx := llm.WithGenerationOverrides(ctx, maxTokens, effort)
	attempts, spent, err := c.streamStep(summaryCtx, "Compaction", 0, forkView, defs, nil, func(m llm.Message, u llm.Usage) {
		msg = m
	}, nil, nil)
	if err != nil {
		if attempts > 1 {
			err = fmt.Errorf("%w (after %d attempts)", err, attempts)
		}
		return "", spent, false, err
	}
	if isTruncatedFinish(msg.FinishReason) {
		return "", spent, false, nil
	}
	if len(msg.ToolCalls) > 0 || strings.TrimSpace(msg.Content) == "" {
		return "", spent, false, nil
	}
	return msg.Content, spent, true, nil
}

func (c *Config) summarizeFlat(ctx context.Context, history []llm.Message, extras []string) (string, llm.Usage, error) {
	const system = "You write compact conversation summaries for a coding agent. Follow the requested sections exactly."
	limit := c.ContextLimit
	if limit <= 0 {
		limit = DefaultContextLimit
	}
	budget := int(float64(limit) * c.effectiveCompactThreshold())
	if c.Client != nil {
		budget = min(budget, limit-c.Client.OutputTokenLimit())
	}
	if budget <= 128 {
		return "", llm.Usage{}, &summaryInputError{fmt.Errorf("no context input budget remains for summary")}
	}
	byteBudget := 128 << 10
	if budget < byteBudget {
		byteBudget = min(byteBudget, (budget-128)*3-len(system))
	}
	// This local estimate bounds framing too. Provider-reported usage remains
	// the accounting authority; no tokenizer/cost evidence is fabricated.
	prompt, summaryEvicted, err := buildCompactPromptWithStats(history, extras, byteBudget)
	if err != nil {
		return "", llm.Usage{}, &summaryInputError{err}
	}
	if err := c.reportCheckpointEviction("summary", summaryEvicted); err != nil {
		return "", llm.Usage{}, &summaryInputError{err}
	}
	msgs := []llm.Message{{Role: "system", Content: system}, {Role: "user", Content: prompt}}
	inTokens := estimatePromptTokens(msgs, nil)
	if inTokens > budget {
		return "", llm.Usage{}, &summaryInputError{fmt.Errorf("summary request exceeds context input budget")}
	}
	maxTokens, effort := c.summaryOutputBudget(inTokens)
	var msg llm.Message
	summaryCtx := llm.WithGenerationOverrides(ctx, maxTokens, effort)
	attempts, spent, err := c.streamStep(summaryCtx, "Compaction", 0, msgs, nil, nil, func(m llm.Message, u llm.Usage) {
		msg = m
	}, nil, nil)
	if err != nil {
		if attempts > 1 {
			err = fmt.Errorf("%w (after %d attempts)", err, attempts)
		}
		return "", spent, err
	}
	if isTruncatedFinish(msg.FinishReason) {
		return "", spent, errSummaryTruncated
	}
	if len(msg.ToolCalls) > 0 || strings.TrimSpace(msg.Content) == "" {
		return "", spent, fmt.Errorf("summary response was empty or called a tool")
	}
	return msg.Content, spent, nil
}

func (c *Config) contextBudget() int {
	budget := int(float64(c.ContextLimit) * c.effectiveCompactThreshold())
	if c.Client != nil {
		budget = min(budget, c.ContextLimit-c.Client.OutputTokenLimit())
	}
	return budget
}

// contextTokens combines measured usage with estimated changes since the last
// request. It also accounts for removed content when evaluating a checkpoint.
func (c *Config) contextTokens(view []llm.Message, defs []llm.ToolDef) int {
	estimated := estimatePromptTokens(view, defs)
	projected := c.LastPromptTokens
	if c.lastPromptEstimate > 0 {
		projected += estimated - c.lastPromptEstimate
	}
	return max(estimated, projected)
}

func (c *Config) needsCompact(msgs []llm.Message) bool {
	return c.contextTokens(c.promptView(msgs), c.Tools) >= c.contextBudget()
}

type checkpointPreparation struct {
	guidance *guidanceTurn
	// The grace call keeps c.Tools immutable for cache stability; its closing
	// instruction still counts against the prompt budget alongside c.Tools,
	// without being saved in the transcript.
	closing *llm.Message
	// skipFork disables the prefix-preserving forked summary call when the live
	// prefix has already overflowed the provider's context window.
	skipFork bool
}

func (p *checkpointPreparation) tools(c *Config) []llm.ToolDef {
	c.ensureSearchedToolsMounted()
	return c.Tools
}

func (p *checkpointPreparation) apply(ctx context.Context, c *Config, candidate []llm.Message, defs []llm.ToolDef) ([]llm.Message, error) {
	fitsBudget := func(msgs []llm.Message, limit int) bool {
		if p.closing != nil {
			msgs = append(msgs[:len(msgs):len(msgs)], *p.closing)
		}
		return c.checkpointContextFitsBudget(msgs, defs, limit)
	}
	budget := c.contextBudget()
	fits := func(msgs []llm.Message) bool { return fitsBudget(msgs, budget) }
	// When guidance previews must be shortened to fit a checkpoint, target
	// 85% of the trigger budget so the very next tool step does not
	// immediately re-trigger compaction thrashing.
	headroom := int(float64(budget) * 0.85)
	fitsHeadroom := func(msgs []llm.Message) bool { return fitsBudget(msgs, headroom) }
	if p.guidance != nil {
		candidate = p.guidance.prepareCheckpoint(ctx, candidate, fits, fitsHeadroom)
	}
	if !fits(candidate) {
		return nil, fmt.Errorf("preserved checkpoint exceeds context input budget; reduce the task or select a larger context window")
	}
	return candidate, nil
}

func (c *Config) compactInLoop(ctx context.Context, msgs []llm.Message, prepare *checkpointPreparation) ([]llm.Message, llm.Usage, error) {
	if err := ctx.Err(); err != nil {
		return nil, llm.Usage{}, err
	}
	started := time.Now()
	defs := prepare.tools(c)
	beforeMsgs := countNonSystemMessages(msgs)
	beforeTokens := c.contextTokens(c.promptView(c.requestMessagesForEstimate(msgs)), defs)
	if pruned, prunedCount, ok := c.pruneCheckpointWithStats(msgs, defs); ok {
		stats := CompactStats{
			Mode:           "prune",
			BeforeMessages: beforeMsgs,
			BeforeTokens:   beforeTokens,
			PrunedOutputs:  prunedCount,
		}
		if prepare == nil {
			return c.commitCheckpointWithStats(pruned, llm.Usage{}, "", defs, stats, started)
		}
		prepared, err := prepare.apply(ctx, c, pruned, defs)
		if err := ctx.Err(); err != nil {
			return nil, llm.Usage{}, err
		}
		if err == nil {
			return c.commitCheckpointWithStats(prepared, llm.Usage{}, "", defs, stats, started)
		}
	}
	out, usage, err := c.compactMessagesPrepared(ctx, msgs, true, prepare)
	if err != nil && errors.Is(err, errCompactionBudget) && ctx.Err() == nil && c.persistErr == nil {
		if fb, fbUsage, fbErr := c.commitMinimalBudgetCheckpoint(ctx, msgs, usage, prepare, started); fbErr == nil {
			return fb, fbUsage, nil
		} else if !errors.Is(fbErr, errCompactionBudget) {
			return nil, usage, fbErr
		}
		return nil, usage, err
	}
	return out, usage, err
}

func countNonSystemMessages(msgs []llm.Message) int {
	n := 0
	for i := range msgs {
		if msgs[i].Role != "system" {
			n++
		}
	}
	return n
}

func isPrunableCompletedJob(m llm.Message) bool {
	if m.Role != "user" || m.Kind != "job" || m.ToolError || m.Observation == nil {
		return false
	}
	o := m.Observation
	if o.BeforeInvocationID != "" || o.Recovery || o.Failure != nil || len(o.Jobs) == 0 {
		return false
	}
	for _, completed := range o.JobCompletions() {
		if completed.Failure != nil || completed.Job.Error != "" {
			return false
		}
	}
	for _, job := range o.Jobs {
		if job.Status != checkpoint.Done || !job.Delivered || job.Error != "" {
			return false
		}
	}
	return true
}

func normalizeCompactPath(exec *tools.Executor, p string) string {
	clean := filepath.Clean(p)
	if exec != nil && exec.Root != "" && filepath.IsAbs(clean) {
		if rel, err := filepath.Rel(exec.Root, clean); err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return filepath.ToSlash(rel)
		}
	}
	return filepath.ToSlash(clean)
}

func supersededReadPlaceholder(path, reason string) string {
	s := fmt.Sprintf("[earlier read of %s superseded by later %s]", path, reason)
	s = strings.NewReplacer("\n", " ", "\r", " ").Replace(s)
	if len(s) > prunedPlaceholderMaxBytes {
		return "[earlier read output superseded by later " + reason + "]"
	}
	return s
}

// pruneCheckpoint is attempted only at the context-budget boundary, never
// while rendering a normal request. Bound delegate receipts and preserve the
// latest batch's other tool outputs. Once a prefix rewrite is triggered, prune
// eligible older tool outputs down to 35% of the trigger budget to buy a longer
// append-only cache runway; still accept raw pruning (avoiding summary
// compaction) whenever the result fits within 60% of the trigger budget.
func (c *Config) pruneCheckpoint(msgs []llm.Message, defs []llm.ToolDef) ([]llm.Message, bool) {
	out, _, ok := c.pruneCheckpointWithStats(msgs, defs)
	return out, ok
}

func (c *Config) pruneCheckpointWithStats(msgs []llm.Message, defs []llm.ToolDef) ([]llm.Message, int, bool) {
	out := session.RepairToolBatches(msgs)
	if !c.sessionMatchesRepaired(out) {
		return nil, 0, false
	}
	receiptsChanged, err := pruneSubtaskReceipts(out)
	if err != nil {
		return nil, 0, false
	}
	newestBatch := -1
	for i := len(out) - 1; i >= 0; i-- {
		if out[i].Role == "assistant" && len(out[i].ToolCalls) > 0 {
			newestBatch = i
			break
		}
	}
	budget := c.contextBudget()
	reclaimTarget := budget * 7 / 20
	acceptCeiling := budget * 3 / 5
	guidanceEnabled := c.Exec.GuidanceEnabled()
	anchored := hasAnchoredJob(out)
	var pv []llm.Message
	var totalBytes, totalImages int
	if anchored {
		pv = c.promptViewRepaired(out)
		totalBytes, totalImages = estimatePromptStats(pv, defs)
	} else {
		totalBytes, totalImages = estimateRepairedPromptStats(out, defs, guidanceEnabled)
	}
	tokensFor := func(nBytes int) int {
		estimated := (nBytes+2)/3 + totalImages*2048
		projected := c.LastPromptTokens
		if c.lastPromptEstimate > 0 {
			projected += estimated - c.lastPromptEstimate
		}
		return max(estimated, projected)
	}
	reclaimed := receiptsChanged && tokensFor(totalBytes) <= reclaimTarget
	prunedAny := false
	prunedCount := 0
	if receiptsChanged {
		prunedCount++
	}
	pvValid := anchored
	lastTokens := tokensFor(totalBytes)
	pruneAt := func(i int, placeholder string) {
		prevContent := out[i].Content
		out[i].Content = placeholder
		prunedAny = true
		prunedCount++
		if !anchored {
			if out[i].Kind != guidanceChunkKind || guidanceEnabled {
				prevLen := len(prevContent)
				if out[i].Role == "tool" {
					prevLen = cappedTextLen(prevContent, toolResultMaxChars)
				}
				totalBytes += len(placeholder) - prevLen
			}
			lastTokens = tokensFor(totalBytes)
			reclaimed = lastTokens <= reclaimTarget
		} else if pvValid && len(pv) == len(out) && pv[i].Role == out[i].Role && pv[i].Kind == out[i].Kind && pv[i].ToolCallID == out[i].ToolCallID && (out[i].Kind != guidanceChunkKind || guidanceEnabled) {
			totalBytes += len(placeholder) - len(pv[i].Content)
			pv[i].Content = placeholder
			lastTokens = tokensFor(totalBytes)
			if lastTokens <= reclaimTarget {
				lastTokens = c.contextTokens(pv, defs)
				reclaimed = lastTokens <= reclaimTarget
			}
		} else {
			pvValid = false
			lastTokens = c.contextTokens(c.promptViewRepaired(out), defs)
			reclaimed = lastTokens <= reclaimTarget
		}
	}
	callNames := make(map[string]string)
	type readMeta struct {
		path   string
		offset int
		limit  int
	}
	type touchInfo struct {
		at     int
		reason string
	}
	readCalls := make(map[string]readMeta)
	writePaths := make(map[string][]string)
	for i := range out {
		for _, call := range out[i].ToolCalls {
			name := call.Function.Name
			callNames[call.ID] = name
			if name == "read" {
				var a struct {
					Path   string `json:"path"`
					Offset int    `json:"offset"`
					Limit  int    `json:"limit"`
				}
				if json.Unmarshal([]byte(call.Function.Arguments), &a) == nil && a.Path != "" {
					readCalls[call.ID] = readMeta{
						path:   normalizeCompactPath(c.Exec, a.Path),
						offset: a.Offset,
						limit:  a.Limit,
					}
				}
			} else if name == "write" || name == "edit" {
				var a struct {
					Path string `json:"path"`
				}
				if json.Unmarshal([]byte(call.Function.Arguments), &a) == nil && a.Path != "" {
					writePaths[call.ID] = []string{normalizeCompactPath(c.Exec, a.Path)}
				}
			} else if name == tools.ApplyPatchTool {
				var a tools.ApplyPatchArgs
				if json.Unmarshal([]byte(call.Function.Arguments), &a) == nil && a.Patch != "" {
					var paths []string
					for _, p := range tools.PatchTargetPaths(a.Patch) {
						if p != "" {
							paths = append(paths, normalizeCompactPath(c.Exec, p))
						}
					}
					if len(paths) > 0 {
						writePaths[call.ID] = paths
					}
				}
			}
		}
	}
	// Pass 0: prioritize superseded read outputs (later successful edit/write/patch
	// to the same file, or later full/identical read of the same file) before
	// evicting unique earlier observations.
	if !reclaimed && newestBatch > 0 {
		latestWrite := make(map[string]touchInfo)
		latestRead := make(map[readMeta]int)
		latestFullRead := make(map[string]int)
		for i := range out {
			m := out[i]
			if m.Role != "tool" || m.ToolError || m.Kind == guidanceDeferredKind || m.Kind == notExecutedKind || m.Kind == stopPendingKind {
				continue
			}
			if paths, ok := writePaths[m.ToolCallID]; ok {
				for _, p := range paths {
					latestWrite[p] = touchInfo{at: i, reason: "edit"}
				}
			}
			if rm, ok := readCalls[m.ToolCallID]; ok {
				latestRead[rm] = max(latestRead[rm], i)
				if rm.offset == 0 && rm.limit == 0 {
					latestFullRead[rm.path] = max(latestFullRead[rm.path], i)
				}
			}
		}
		for i := 0; !reclaimed && i < newestBatch; i++ {
			m := out[i]
			if m.Role != "tool" || m.ToolError || m.Kind == session.SubtaskResultKind {
				continue
			}
			rm, ok := readCalls[m.ToolCallID]
			if !ok {
				continue
			}
			stoppedFailure := false
			for _, completed := range m.Observation.JobCompletions() {
				stoppedFailure = stoppedFailure || completed.Failure != nil || completed.Job.Error != ""
			}
			if stoppedFailure {
				continue
			}
			reason := ""
			if wt, ok := latestWrite[rm.path]; ok && wt.at > i {
				reason = wt.reason
			} else if latestFullRead[rm.path] > i || latestRead[rm] > i {
				reason = "read"
			}
			if reason == "" {
				continue
			}
			placeholder := supersededReadPlaceholder(rm.path, reason)
			if len(m.Content) <= len(placeholder) {
				continue
			}
			pruneAt(i, placeholder)
		}
	}
	// Pass 1: prune eligible older successful tool outputs and completed
	// successful background job outputs.
	for i := 0; !reclaimed && i < newestBatch; i++ {
		if isPrunableCompletedJob(out[i]) {
			placeholder := prunedJobPlaceholder(out[i])
			if len(out[i].Content) > len(placeholder) {
				pruneAt(i, placeholder)
			}
			continue
		}
		stoppedFailure := false
		for _, completed := range out[i].Observation.JobCompletions() {
			stoppedFailure = stoppedFailure || completed.Failure != nil || completed.Job.Error != ""
		}
		placeholder := prunedToolPlaceholder(out[i], false)
		if out[i].Role != "tool" || out[i].ToolError || out[i].Kind == session.SubtaskResultKind || stoppedFailure || callNames[out[i].ToolCallID] == "ask_user" || len(out[i].Content) <= len(placeholder) {
			continue
		}
		pruneAt(i, placeholder)
	}
	// Pass 2: if still above reclaimTarget, prune older failed tool outputs
	// whose fingerprint was later resolved by a confirmed success before newestBatch.
	if !reclaimed {
		resolvedAt := make(map[string]int)
		for i := range newestBatch {
			m := out[i]
			if o := m.Observation; o != nil {
				for _, completed := range o.JobCompletions() {
					if completed.Job.Error == "" && completed.Failure == nil && completed.Fingerprint != "" {
						resolvedAt[completed.Fingerprint] = max(resolvedAt[completed.Fingerprint], i)
					}
				}
				if !m.ToolError && o.Fingerprint != "" && !o.Recovery {
					nonOutcome := m.Kind == guidanceDeferredKind || m.Kind == notExecutedKind || m.Kind == stopPendingKind
					backgroundLaunch := m.Role == "tool" && len(o.Jobs) > 0
					if !nonOutcome && !backgroundLaunch && (m.Role == "tool" || m.Kind == "job") {
						resolvedAt[o.Fingerprint] = max(resolvedAt[o.Fingerprint], i)
					}
				}
			}
		}
		for i := 0; !reclaimed && i < newestBatch; i++ {
			m := out[i]
			if m.Role != "tool" || !m.ToolError || m.Kind == session.SubtaskResultKind || m.Kind == "interrupted" || callNames[m.ToolCallID] == "ask_user" {
				continue
			}
			if m.Observation == nil || m.Observation.Recovery || m.Observation.Fingerprint == "" {
				continue
			}
			if resolvedAt[m.Observation.Fingerprint] <= i {
				continue
			}
			stoppedFailure := false
			for _, completed := range m.Observation.JobCompletions() {
				stoppedFailure = stoppedFailure || completed.Failure != nil || completed.Job.Error != ""
			}
			if stoppedFailure {
				continue
			}
			placeholder := prunedToolPlaceholder(m, true)
			if len(m.Content) <= len(placeholder) {
				continue
			}
			pruneAt(i, placeholder)
		}
	}
	changed := receiptsChanged || prunedAny
	fits := false
	if changed {
		if reclaimed {
			fits = true
		} else if anchored && pvValid {
			fits = c.contextTokens(pv, defs) <= acceptCeiling
		} else {
			fits = lastTokens <= acceptCeiling
		}
	}
	if !fits || c.Session != nil && !session.CheckpointFits(out) {
		return nil, 0, false
	}
	return out, prunedCount, true
}

// Compact manually replaces narration, retaining the same source facts and
// rollback boundary as automatic compaction.
func (c *Config) Compact(ctx context.Context, history []llm.Message) ([]llm.Message, llm.Usage, error) {
	c.stepID = ""
	c.persistErr, c.persistErrEmitted = nil, false
	return c.compactMessages(ctx, history, false)
}

func (c *Config) compactMessages(ctx context.Context, msgs []llm.Message, keepTask bool) ([]llm.Message, llm.Usage, error) {
	return c.compactMessagesPrepared(ctx, msgs, keepTask, nil)
}

func (c *Config) compactMessagesPrepared(ctx context.Context, msgs []llm.Message, keepTask bool, prepare *checkpointPreparation) ([]llm.Message, llm.Usage, error) {
	started := time.Now()
	var system, history []llm.Message
	for _, m := range msgs {
		if m.Role == "system" {
			system = append(system, m)
		} else {
			history = append(history, m)
		}
	}
	beforeMsgs := len(history)
	beforeTokens := c.contextTokens(c.promptView(c.requestMessagesForEstimate(msgs)), c.Tools)
	sources, err := c.checkpointSources(history)
	if err != nil {
		return nil, llm.Usage{}, fmt.Errorf("load compaction sources: %w", err)
	}
	state, beforeTask, task, evicted, beforeEvicted, err := c.compactStateWithStats(sources)
	if err != nil {
		if isCheckpointSizeErr(err) {
			return nil, llm.Usage{}, wrapBudgetErr(fmt.Errorf("preserve compaction facts: %w", err))
		}
		return nil, llm.Usage{}, fmt.Errorf("preserve compaction facts: %w", err)
	}
	archiveName := ""
	if c.Session != nil {
		archiveName = fmt.Sprintf("%s-pre-compact-%d", c.Session.ID, time.Now().UnixNano())
		var transcriptStats checkpoint.EvictionStats
		state, transcriptStats, err = c.mergeStateForBudget(state, checkpoint.Delta{Artifacts: []checkpoint.Artifact{{Kind: "transcript", Path: filepath.Join(session.Dir(), archiveName+".jsonl"), Source: "pre-compaction transcript"}}})
		evicted.Add(transcriptStats)
		if err != nil {
			if isCheckpointSizeErr(err) {
				return nil, llm.Usage{}, wrapBudgetErr(err)
			}
			return nil, llm.Usage{}, err
		}
	}
	if err := c.reportCheckpointFoldEvictions(beforeTask, beforeEvicted, evicted); err != nil {
		return nil, llm.Usage{}, err
	}
	facts, err := checkpointMessage(state)
	if err != nil {
		return nil, llm.Usage{}, err
	}
	// A single consolidated state goes to the summarizer. The rollback baseline
	// and all previous snapshots are already included in this validated state.
	var summaryHistory []llm.Message
	for _, m := range WithoutHistoricalGuidance(history) {
		// Receipt text and references already appear in the consolidated facts;
		// searched_tools is code-maintained metadata, never summary prose.
		if m.Kind != "checkpoint" && m.Kind != session.SubtaskResultKind && m.Kind != searchedToolsKind {
			summaryHistory = append(summaryHistory, m)
		}
	}
	summaryHistory = append(summaryHistory, facts)
	summaryCtx := ctx
	if prepare == nil || !prepare.skipFork {
		livePrefix := make([]llm.Message, 0, len(history)+max(1, len(system)))
		if len(system) > 0 {
			livePrefix = append(livePrefix, system...)
		} else {
			livePrefix = append(livePrefix, llm.Message{Role: "system", Content: c.System + verificationInstructions(c.Verification)})
		}
		livePrefix = append(livePrefix, history...)
		if !keepTask {
			if g := c.newGuidanceTurn(); g != nil {
				livePrefix = g.restoreHistory(livePrefix)
			}
		}
		summaryCtx = withCompactionForkPrefix(ctx, livePrefix, c.Tools)
	}
	var summary string
	var usage llm.Usage
	c.lastSummaryMode = ""
	if c.CompactHistory != nil {
		summary, usage, err = c.CompactHistory(summaryCtx, summaryHistory)
		if c.persistErr != nil {
			err = c.persistErr
		}
	} else {
		summary, usage, err = c.Summarize(summaryCtx, summaryHistory, nil)
	}
	rulesBlock := collectUserHardRules(history)
	roleBlock := extractRoleContextBlock(history)
	if err != nil {
		if errors.Is(err, errSummaryTruncated) {
			c.emit(Event{Kind: EventNotice, Text: "Compaction summary hit the model output limit and was discarded; keeping prior summary and structured checkpoint facts via a safe non-LLM fallback."})
			return c.commitTruncatedSummaryFallback(ctx, msgs, usage, archiveName, beforeTask, task, facts, rulesBlock, roleBlock, prepare, started)
		}
		return nil, usage, fmt.Errorf("compact before next model call: %w", err)
	}
	if strings.TrimSpace(summary) == "" {
		return nil, usage, fmt.Errorf("compaction returned an empty summary")
	}
	// Unified post-summary gap pass across CompactHistory, summarizeFlat and summarizeFork.
	// Feed only the guidance-filtered summary input so masked/foreign guidance
	// never leaks into the gap-audit prompt.
	gapSource := make([]llm.Message, 0, len(summaryHistory))
	for _, m := range summaryHistory {
		if m.Kind != "checkpoint" {
			gapSource = append(gapSource, m)
		}
	}
	summary, gapUsage := c.runCompactGapPass(ctx, summary, gapSource, facts.Content)
	c.addObservedUsage(&usage, gapUsage)
	mode := c.lastSummaryMode
	if mode == "" {
		mode = "summary"
	}
	tryCommitCandidate := func(replacement []llm.Message, keepTurnTail bool) ([]llm.Message, error) {
		if keepTurnTail && keepTask {
			// Context hooks may replace the task message entirely. The app's
			// current snapshot is appended after those hooks, so retain it
			// independently of whether a task marker remains in the view.
			for i := len(history) - 1; i >= 0; i-- {
				if history[i].Kind == "turn_context" {
					replacement = append(replacement, history[i])
					for _, msg := range history[i+1:] {
						if msg.Kind == "steering" {
							replacement = append(replacement, msg)
						}
					}
					break
				}
			}
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		// Read immutable image blobs rather than the mutable original paths. The
		// next request in this turn needs the retained task's bytes too.
		session.HydrateImages(replacement)
		candidate := append(append([]llm.Message{}, system...), replacement...)
		defs := prepareToolsOrConfig(c, prepare)
		if prepare != nil {
			prepared, err := prepare.apply(ctx, c, candidate, defs)
			if cancelled := ctx.Err(); cancelled != nil {
				return nil, cancelled
			}
			if err != nil {
				return nil, wrapBudgetErr(err)
			}
			candidate = prepared
		}
		stats := CompactStats{
			Mode:           mode,
			BeforeMessages: beforeMsgs,
			BeforeTokens:   beforeTokens,
		}
		out, _, commitErr := c.commitCheckpointWithStats(candidate, usage, archiveName, defs, stats, started)
		return out, commitErr
	}

	fullReplacement := c.buildCompactReplacement(history, beforeTask, task, facts, summary, rulesBlock, roleBlock)
	committed, commitErr := tryCommitCandidate(fullReplacement, true)
	if commitErr == nil {
		return committed, usage, nil
	}
	if !errors.Is(commitErr, errCompactionBudget) {
		return nil, usage, commitErr
	}
	if ctx.Err() != nil {
		return nil, usage, ctx.Err()
	}
	// Fresh summary succeeded, but preserved context blocks (checkpoint facts +
	// duplicate task/rules/role blocks) pushed the replacement over budget.
	// Keep the fresh summary and shrink surrounding blocks together using
	// content byte shares derived from estimatePromptTokens (3 bytes/token),
	// counting <user-hard-rules>, <nookchat_role_context>, facts, task and
	// summary against one shared candidate byte budget.
	availContent := c.replacementContentByteBudget(system, prepareToolsOrConfig(c, prepare), prepare)
	for _, mult := range []float64{1.0, 0.75, 0.55, 0.4, 0.28, 0.18} {
		if ctx.Err() != nil {
			return nil, usage, ctx.Err()
		}
		avail := float64(availContent) * mult
		// Shares sum to 0.88 of avail, leaving slack for message framing,
		// checkpointNotice and the summary header prefix.
		factsCap := int(avail * 0.30)
		rulesCap := int(avail * 0.20)
		roleCap := int(avail * 0.08)
		taskCap := int(avail * 0.12)
		sumCap := int(avail * 0.18)
		if factsCap < 1024 || sumCap < 256 {
			continue
		}
		trimState := checkpoint.Clone(state)
		var tightTask *llm.Message
		if task != nil {
			t := *task
			t.Content = boundExcerptBytes(task.Content, max(128, taskCap), "task excerpt truncated to fit compaction budget; full text in archived transcript")
			tightTask = &t
		}
		if trimState.ActiveTask != nil {
			old := *trimState.ActiveTask
			// ActiveTask text is serialized in both active_task and constraints.
			atContent := boundExcerptBytes(old.Content, max(64, min(taskCap, factsCap/6)), "active task truncated to fit compaction budget")
			nt := checkpoint.Text{Source: old.Source, Content: strings.TrimSpace(atContent)}
			if nt.Content == "" {
				trimState.ActiveTask = nil
			} else {
				trimState.ActiveTask = &nt
			}
			for j := range trimState.Constraints {
				if trimState.Constraints[j] == old || trimState.Constraints[j].Source == old.Source {
					trimState.Constraints[j].Content = nt.Content
				}
			}
		}
		tightFacts, _, fErr := checkpoint.FinalizeWithBudgetStats(trimState, factsCap)
		if fErr != nil && isCheckpointSizeErr(fErr) {
			// Non-evictable fields (verification/pending) or non-cumulative tier
			// eviction could not fit factsCap: retain just the bounded active task
			// in facts so the fresh summary and hard rules still fit.
			minState := checkpoint.State{Version: checkpoint.Version}
			if trimState.ActiveTask != nil {
				ct := *trimState.ActiveTask
				minState.ActiveTask = &ct
				minState.Constraints = []checkpoint.Text{ct}
			}
			tightFacts, _, fErr = checkpoint.FinalizeWithBudgetStats(minState, factsCap)
		}
		if fErr != nil {
			continue
		}
		tightFactsMsg, mErr := checkpointMessage(tightFacts)
		if mErr != nil {
			continue
		}
		tightSummary := truncateForSummary(summary, sumCap)
		tightRules := collectUserHardRulesBounded(history, rulesCap)
		tightRole := boundRoleContextBlock(roleBlock, roleCap)
		tightReplacement := c.buildCompactReplacement(history, checkpoint.State{}, tightTask, tightFactsMsg, tightSummary, tightRules, tightRole)
		if out, err := tryCommitCandidate(tightReplacement, false); err == nil {
			c.emit(Event{Kind: EventNotice, Text: "Compaction preserved context was trimmed to fit the trigger budget; fresh summary and hard rules retained."})
			return out, usage, nil
		} else if !errors.Is(err, errCompactionBudget) {
			return nil, usage, err
		}
	}
	return nil, usage, commitErr
}

// FreshTurnFits checks whether a task and its turn context fit with the
// current system prompt and tools, before adding any conversation history.
func (c *Config) FreshTurnFits(task, turnContext llm.Message) bool {
	return c.checkpointContextFits([]llm.Message{task, turnContext}, c.Tools)
}

func (c *Config) checkpointContextFits(msgs []llm.Message, defs []llm.ToolDef) bool {
	return c.checkpointContextFitsBudget(msgs, defs, c.contextBudget())
}

func (c *Config) checkpointContextFitsBudget(msgs []llm.Message, defs []llm.ToolDef, budget int) bool {
	if c.ContextLimit <= 0 {
		return true
	}
	request := msgs
	if !slices.ContainsFunc(msgs, func(m llm.Message) bool { return m.Role == "system" }) {
		request = append([]llm.Message{{Role: "system", Content: c.System + verificationInstructions(c.Verification)}}, msgs...)
	}
	return estimatePromptTokens(c.promptView(request), defs) < budget
}

// commitCheckpointNamed validates before writing either the archive or the
// durable session marker. Transient request instructions were checked separately.
func (c *Config) commitCheckpointNamed(msgs []llm.Message, usage llm.Usage, archiveName string, defs []llm.ToolDef) ([]llm.Message, llm.Usage, error) {
	return c.commitCheckpointWithStats(msgs, usage, archiveName, defs, CompactStats{Mode: "summary"}, time.Now())
}

func (c *Config) requestMessagesForEstimate(msgs []llm.Message) []llm.Message {
	if slices.ContainsFunc(msgs, func(m llm.Message) bool { return m.Role == "system" }) {
		return msgs
	}
	if c.System == "" && c.Verification == nil {
		return msgs
	}
	return append([]llm.Message{{Role: "system", Content: c.System + verificationInstructions(c.Verification)}}, msgs...)
}

func (c *Config) commitCheckpointWithStats(msgs []llm.Message, usage llm.Usage, archiveName string, defs []llm.ToolDef, stats CompactStats, started time.Time) ([]llm.Message, llm.Usage, error) {
	var system, replacement []llm.Message
	for _, m := range msgs {
		if m.Role == "system" {
			system = append(system, m)
		} else {
			replacement = append(replacement, m)
		}
	}
	if !c.checkpointContextFits(msgs, defs) {
		return nil, usage, wrapBudgetErr(fmt.Errorf("preserved checkpoint exceeds context input budget; reduce the task or select a larger context window"))
	}
	if c.Session != nil && !session.CheckpointFits(replacement) {
		return nil, usage, wrapBudgetErr(fmt.Errorf("preserved checkpoint exceeds session record limit"))
	}
	archive := ""
	var err error
	if c.Session != nil {
		if archiveName == "" {
			archiveName = fmt.Sprintf("%s-pre-compact-%d", c.Session.ID, time.Now().UnixNano())
		}
		archive, err = c.Session.ArchiveCopy(archiveName)
		if err == nil {
			err = c.Session.MarkCompactMessages(replacement)
		}
		if err != nil {
			return nil, usage, err
		}
	}
	c.ResetPromptTokenState()
	c.sessionSync = nil
	if c.ContextLimit > 0 {
		c.compactThrash.noteCompacted()
	}
	out := append(system, replacement...)
	stats.AfterMessages = len(replacement)
	stats.AfterTokens = estimatePromptTokens(c.promptView(c.requestMessagesForEstimate(out)), defs)
	stats.SummaryTokens = usage.CompletionTokens
	stats.DurationMS = time.Since(started).Milliseconds()
	c.LastCompactStats = &stats
	if c.OnCompact != nil {
		c.OnCompact(replacement, usage, archive)
	}
	return out, usage, nil
}
