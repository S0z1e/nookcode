package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"nook/internal/checkpoint"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

// Compaction (P0-2d). When the context used by the last LLM call reaches
// 70% of the window, the conversation is summarised into a single message
// and the history is replaced by that summary. The original transcript is
// saved to a separate file first; the session file keeps a compact marker
// so --resume starts from the summary.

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
	return lastPromptTokens >= CompactTrigger(contextLimit)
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

func (c *Config) contextBudget() int {
	budget := CompactTrigger(c.ContextLimit)
	if c.Client != nil {
		budget = min(budget, c.ContextLimit-c.Client.OutputTokenLimit())
	}
	return budget
}

// contextTokens combines measured usage with estimated changes since the last
// request. It also accounts for removed content when evaluating a checkpoint.
func (c *Config) contextTokens(view []llm.Message, defs []llm.ToolDef) int {
	return c.projectTokens(estimatePromptTokens(view, defs))
}

// projectTokens applies the measured-usage projection to a local estimate.
func (c *Config) projectTokens(estimated int) int {
	tokens, _ := c.projectTokensWithSource(estimated)
	return tokens
}

func (c *Config) projectTokensWithSource(estimated int) (int, bool) {
	if c.LastPromptTokens <= 0 {
		return estimated, true
	}
	projected := c.LastPromptTokens
	if c.lastPromptEstimate > 0 {
		projected += estimated - c.lastPromptEstimate
	}
	if projected >= estimated {
		return projected, false
	}
	return estimated, true
}

// ContextTokens returns the prompt token count used for auto-compact checks
// and whether it is a pure local byte/image estimate (true when no measured
// LastPromptTokens baseline applies).
func (c *Config) ContextTokens(msgs []llm.Message) (int, bool) {
	if c == nil {
		return 0, true
	}
	view := c.promptView(c.requestMessagesForEstimate(msgs))
	return c.projectTokensWithSource(estimatePromptTokens(view, c.eagerTools()))
}

func (c *Config) needsCompact(msgs []llm.Message) bool {
	return c.contextTokens(c.promptView(msgs), c.eagerTools()) >= c.contextBudget()
}

type checkpointPreparation struct {
	guidance *guidanceTurn
	// The grace call keeps the eager tool list immutable for cache stability; its closing
	// instruction still counts against the prompt budget alongside the eager tools,
	// without being saved in the transcript.
	closing *llm.Message
	// skipFork disables the prefix-preserving forked summary call when the live
	// prefix has already overflowed the provider's context window.
	skipFork bool
}

func (p *checkpointPreparation) tools(c *Config) []llm.ToolDef {
	return c.eagerTools()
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
	beforeView := c.promptView(c.requestMessagesForEstimate(msgs))
	beforeTokens := c.contextTokens(beforeView, defs)
	beforeParts := estimateCompactBreakdown(beforeView, defs)
	if pruned, prunedCount, ok := c.pruneCheckpointWithStats(msgs, defs); ok {
		stats := CompactStats{
			Mode:           "prune",
			Reason:         "auto",
			BeforeMessages: beforeMsgs,
			BeforeTokens:   beforeTokens,
			BeforeParts:    beforeParts,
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
	plan, err := c.planCompaction(msgs, true)
	if err != nil {
		return nil, llm.Usage{}, err
	}
	plan.reason = "auto"
	mechanical, ok, err := c.compactMechanically(ctx, plan, prepare)
	if err != nil {
		return nil, llm.Usage{}, err
	}
	if ok {
		return c.commitCheckpointWithStats(mechanical, llm.Usage{}, plan.archiveName, prepare.tools(c), plan.stats("mechanical"), plan.started)
	}
	return c.compactWithModel(ctx, plan, prepare)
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

// readResultIsPartial reports whether a stored read result carries a
// partial-read footer or marker (continuation footer, long-line footer,
// scan-limit marker, or a truncated directory listing), meaning the read
// did not reach EOF and must not supersede earlier reads of the file.
func readResultIsPartial(content string) bool {
	// Scan the whole stored result, not just the tail: a result
	// hook may append any number of decoration lines after the
	// footer, and a partial read mistaken for a full one would
	// supersede (and prune) earlier reads it never covered.
	// False-partial is the safe direction. The scan stays cheap
	// because stored results are already capped (~32KiB), and
	// exact line-prefix matching does not false-trigger on file
	// content: content lines carry an "N\t" prefix, so a footer
	// quoted inside the file never starts a stored line.
	for _, raw := range strings.Split(content, "\n") {
		line := strings.TrimSpace(raw)
		if strings.HasPrefix(line, "[showing lines ") ||
			strings.HasPrefix(line, "... [read scan limit reached") ||
			strings.HasPrefix(line, "... [truncated:") {
			return true
		}
	}
	return false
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
					limit := a.Limit
					if limit <= 0 {
						// A default read is a bounded window,
						// not a whole-file read; normalise so
						// it only matches an identical window.
						limit = tools.DefaultReadLines
					}
					readCalls[call.ID] = readMeta{
						path:   normalizeCompactPath(c.Exec, a.Path),
						offset: a.Offset,
						limit:  limit,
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
				// A read from the file start counts as full only
				// when its result carries no continuation,
				// long-line, or scan-limit footer: under the
				// window caps, no footer implies EOF. A file
				// whose last line mimics a footer merely misses
				// a prune optimisation, never loses data.
				if rm.offset <= 1 && !readResultIsPartial(m.Content) {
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
	plan, err := c.planCompaction(msgs, keepTask)
	if err != nil {
		return nil, llm.Usage{}, err
	}
	plan.reason = "manual"
	return c.compactWithModel(ctx, plan, prepare)
}

// FreshTurnFits checks whether a task and its turn context fit with the
// current system prompt and tools, before adding any conversation history.
func (c *Config) FreshTurnFits(task, turnContext llm.Message) bool {
	return c.checkpointContextFits([]llm.Message{task, turnContext}, c.eagerTools())
}

// FreshTurnFitsWithLimit is FreshTurnFits against a prospective context
// limit and output reservation, for vetting a model switch before it is
// applied: pending attachments that fit the current window must not wedge
// every later turn after switching to a smaller one. outputLimit must be
// the target model's reservation, not the current client's: switching to
// a larger-output model shrinks the input budget even at the same window,
// and switching to a smaller-output one grows it.
func (c *Config) FreshTurnFitsWithLimit(task, turnContext llm.Message, limit, outputLimit int) bool {
	if limit <= 0 {
		return true
	}
	budget := CompactTrigger(limit)
	if outputLimit > 0 {
		budget = min(budget, limit-outputLimit)
	}
	msgs := []llm.Message{task, turnContext}
	if !slices.ContainsFunc(msgs, func(m llm.Message) bool { return m.Role == "system" }) {
		msgs = append([]llm.Message{{Role: "system", Content: c.systemPrompt() + verificationInstructions(c.Verification)}}, msgs...)
	}
	return estimatePromptTokens(c.promptView(msgs), c.eagerTools()) < budget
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
		request = append([]llm.Message{{Role: "system", Content: c.systemPrompt() + verificationInstructions(c.Verification)}}, msgs...)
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
	if c.systemPrompt() == "" && c.Verification == nil {
		return msgs
	}
	return append([]llm.Message{{Role: "system", Content: c.systemPrompt() + verificationInstructions(c.Verification)}}, msgs...)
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
		return nil, usage, fmt.Errorf("preserved checkpoint exceeds context input budget; reduce the task or select a larger context window")
	}
	// The durable marker never carries the transient empty-reply re-prompt;
	// the in-memory replacement below keeps it for the retry request.
	persisted := withoutEmptyReplyRetries(replacement)
	if c.Session != nil && !session.CheckpointFits(persisted) {
		return nil, usage, fmt.Errorf("preserved checkpoint exceeds session record limit")
	}
	archive := ""
	var err error
	if c.Session != nil {
		if archiveName == "" {
			archiveName = fmt.Sprintf("%s-pre-compact-%d", c.Session.ID, time.Now().UnixNano())
		}
		stampCompactArchive(replacement, strings.TrimPrefix(archiveName, c.Session.ID+"-"))
		persisted = withoutEmptyReplyRetries(replacement)
		archive, err = c.Session.ArchiveCopy(archiveName)
		if err == nil {
			err = c.Session.MarkCompactMessages(persisted)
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
	// Stats describe the durable checkpoint, consistently excluding the
	// transient empty-reply re-prompt that only the in-memory copy keeps.
	statsMsgs := append(append([]llm.Message{}, system...), persisted...)
	afterView := c.promptView(c.requestMessagesForEstimate(statsMsgs))
	stats.AfterMessages = len(persisted)
	stats.AfterTokens = estimatePromptTokens(afterView, defs)
	stats.AfterParts = estimateCompactBreakdown(afterView, defs)
	stats.SummaryText, stats.SummaryTrunc, stats.RetainedCount = extractCompactSummaryPreview(persisted)
	stats.Archive = archive
	stats.SummaryTokens = usage.CompletionTokens
	stats.DurationMS = time.Since(started).Milliseconds()
	c.LastCompactStats = &stats
	if c.OnCompact != nil {
		c.OnCompact(persisted, usage, archive)
	}
	return out, usage, nil
}
