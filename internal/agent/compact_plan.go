package agent

import (
	"context"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"nook/internal/checkpoint"
	"nook/internal/llm"
	"nook/internal/session"
)

// compactionPlan is the input shared by mechanical and model compaction.
type compactionPlan struct {
	system, history []llm.Message
	state           checkpoint.State
	task            *llm.Message
	baseline, facts *llm.Message
	prior           llm.CompactionBody
	retain          retention
	lines           []string // ledger lines for the steps not retained
	steps           int
	files, skills   []string
	archiveName     string
	keepTask        bool
	turn            turnState
	reason          string
	beforeTokens    int
	beforeParts     *CompactBreakdown
	started         time.Time
}

func (c *Config) planCompaction(msgs []llm.Message, keepTask bool) (*compactionPlan, error) {
	p := &compactionPlan{keepTask: keepTask, started: time.Now()}
	for _, m := range msgs {
		if m.Role == "system" {
			p.system = append(p.system, m)
		} else {
			p.history = append(p.history, m)
		}
	}
	beforeView := c.promptView(c.requestMessagesForEstimate(msgs))
	p.beforeTokens = c.contextTokens(beforeView, c.eagerTools())
	p.beforeParts = estimateCompactBreakdown(beforeView, c.eagerTools())
	sources, err := c.checkpointSources(p.history)
	if err != nil {
		return nil, fmt.Errorf("load compaction sources: %w", err)
	}
	state, beforeTask, task, evicted, beforeEvicted, err := c.compactStateWithStats(sources)
	if err != nil {
		return nil, fmt.Errorf("preserve compaction facts: %w", err)
	}
	p.task = task
	if c.Session != nil {
		p.archiveName = fmt.Sprintf("%s-pre-compact-%d", c.Session.ID, time.Now().UnixNano())
		var transcriptStats checkpoint.EvictionStats
		state, transcriptStats, err = c.mergeStateForBudget(state, checkpoint.Delta{Artifacts: []checkpoint.Artifact{{Kind: "transcript", Path: p.archivePath(), Source: "pre-compaction transcript"}}})
		evicted.Add(transcriptStats)
		if err != nil {
			return nil, err
		}
	}
	p.state = state
	if err := c.reportCheckpointFoldEvictions(beforeTask, beforeEvicted, evicted); err != nil {
		return nil, err
	}
	facts, err := checkpointMessage(state)
	if err != nil {
		return nil, err
	}
	p.facts = &facts
	if hasCheckpointFacts(beforeTask) {
		baseline, err := checkpointMessage(beforeTask)
		if err != nil {
			return nil, err
		}
		p.baseline = &baseline
	}
	p.prior = priorCompaction(p.history)
	switch {
	case conversationSettled(p.history):
		p.turn = turnSettled
	case !keepTask:
		// Only manual compaction drops the task marker, and it never runs
		// inside a turn: the last turn stopped or failed before replying.
		p.turn = turnStopped
	}
	steps := session.RepairToolBatches(WithoutHistoricalGuidance(p.history))
	if c.ContextLimit > 0 {
		p.retain = retainRecent(steps, c.contextBudget())
	} else {
		p.retain = retention{older: steps}
	}
	p.files, p.skills = touchedFilesAndSkills(p.history, p.prior)
	p.lines, p.steps = ledgerLines(slices.DeleteFunc(slices.Clone(p.retain.older), isCompactionScaffold), p.prior.Steps)
	return p, nil
}

func (p *compactionPlan) archivePath() string {
	if p.archiveName == "" {
		return ""
	}
	return filepath.Join(session.Dir(), p.archiveName+".jsonl")
}

func (p *compactionPlan) view() compactionView {
	view := compactionView{archive: p.archivePath(), jobs: p.state.Jobs, turn: p.turn}
	if p.task != nil {
		view.objective = p.task.Content
	}
	return view
}

func (p *compactionPlan) stats(mode string) CompactStats {
	return CompactStats{
		Mode:           mode,
		Reason:         p.reason,
		BeforeMessages: len(p.history),
		BeforeTokens:   p.beforeTokens,
		BeforeParts:    p.beforeParts,
		Steps:          p.steps - p.prior.Steps,
	}
}

// replacement assembles the new context. Retained batches from earlier turns
// stay before the task and current-turn batches after it, so rollback holds.
func (p *compactionPlan) replacement(body llm.Message, retain bool) []llm.Message {
	var out []llm.Message
	if p.baseline != nil {
		out = append(out, *p.baseline)
	}
	if retain && len(p.retain.previous) > 0 {
		out = append(out, llm.Message{Role: "user", Kind: retainedNoticeKind, Content: retainedNotice})
		out = append(out, p.retain.previous...)
	}
	if p.task != nil {
		out = append(out, *p.task)
	}
	out = append(out, body, *p.facts)
	if p.keepTask {
		// Context hooks may replace the task message entirely. The app's
		// current snapshot is appended after those hooks, so retain it
		// independently of whether a task marker remains in the view.
		for i := len(p.history) - 1; i >= 0; i-- {
			if p.history[i].Kind == "turn_context" {
				out = append(out, p.history[i])
				for _, msg := range p.history[i+1:] {
					if msg.Kind == "steering" {
						out = append(out, msg)
					}
				}
				break
			}
		}
	}
	if retain {
		out = append(out, p.retain.current...)
	}
	// Read immutable image blobs rather than the mutable original paths. The
	// next request in this turn needs the retained task's bytes too.
	session.HydrateImages(out)
	return append(slices.Clone(p.system), out...)
}

// compactMechanically replaces older steps with a ledger, without a model call.
// It declines when lines would be lost or the result stays too large.
func (c *Config) compactMechanically(ctx context.Context, p *compactionPlan, prepare *checkpointPreparation) ([]llm.Message, bool, error) {
	if c.ContextLimit <= 0 {
		return nil, false, nil
	}
	budget := c.contextBudget()
	lines, dropped := trimLedger(append(slices.Clone(p.prior.Ledger), p.lines...), ledgerByteBudget(budget))
	if dropped || len(lines) == 0 && p.prior.Summary == "" {
		return nil, false, nil
	}
	body := renderCompaction(ledgerKind, p.view(), llm.CompactionBody{
		Summary: p.prior.Summary, Ledger: lines, Steps: p.steps, Files: p.files, Skills: p.skills,
	})
	candidate := p.replacement(body, true)
	defs := prepare.tools(c)
	if prepare != nil {
		prepared, err := prepare.apply(ctx, c, candidate, defs)
		if cancelled := ctx.Err(); cancelled != nil {
			return nil, false, cancelled
		}
		if err != nil {
			return nil, false, nil
		}
		candidate = prepared
	}
	after := c.contextTokens(c.promptView(c.requestMessagesForEstimate(candidate)), defs)
	if after > budget*3/5 || after >= p.beforeTokens || c.Session != nil && !session.CheckpointFits(candidate) {
		return nil, false, nil
	}
	return candidate, true, nil
}

// compactWithModel replaces older narration with a summary from the session's
// model, keeping recent tool batches when they fit.
func (c *Config) compactWithModel(ctx context.Context, p *compactionPlan, prepare *checkpointPreparation) ([]llm.Message, llm.Usage, error) {
	// A single consolidated state goes to the summarizer. The rollback baseline
	// and all previous snapshots are already included in this validated state.
	var summaryHistory []llm.Message
	for _, m := range WithoutHistoricalGuidance(p.history) {
		// Receipt text and references already appear in the consolidated facts.
		if m.Kind != "checkpoint" && m.Kind != session.SubtaskResultKind {
			summaryHistory = append(summaryHistory, m)
		}
	}
	summaryHistory = append(summaryHistory, *p.facts)
	summaryCtx := context.WithValue(ctx, turnStateKey{}, p.turn)
	if prepare == nil || !prepare.skipFork {
		livePrefix := make([]llm.Message, 0, len(p.history)+max(1, len(p.system)))
		if len(p.system) > 0 {
			livePrefix = append(livePrefix, p.system...)
		} else {
			livePrefix = append(livePrefix, llm.Message{Role: "system", Content: c.systemPrompt() + verificationInstructions(c.Verification)})
		}
		livePrefix = append(livePrefix, p.history...)
		if !p.keepTask {
			if g := c.newGuidanceTurn(); g != nil {
				livePrefix = g.restoreHistory(livePrefix)
			}
		}
		summaryCtx = withCompactionForkPrefix(summaryCtx, livePrefix, c.eagerTools())
	}
	var summary string
	var usage llm.Usage
	var err error
	c.lastSummaryMode = ""
	if c.CompactHistory != nil {
		summary, usage, err = c.CompactHistory(summaryCtx, summaryHistory)
		if c.persistErr != nil {
			err = c.persistErr
		}
	} else {
		summary, usage, err = c.Summarize(summaryCtx, summaryHistory, nil)
	}
	if err != nil {
		return nil, usage, fmt.Errorf("compact before next model call: %w", err)
	}
	if strings.TrimSpace(summary) == "" {
		return nil, usage, fmt.Errorf("compaction returned an empty summary")
	}
	summary, _ = keepSourcedCommitments(summary, sourcesForCommitments(p.history, p.state))
	summary, extra := c.matchSummaryLanguage(ctx, summary, p.history)
	usage.Add(extra)
	mode := c.lastSummaryMode
	if mode == "" {
		mode = "summary"
	}
	body := renderCompaction(summaryKind, p.view(), llm.CompactionBody{
		Summary: summary, Steps: p.steps, Files: p.files, Skills: p.skills,
	})
	if err := ctx.Err(); err != nil {
		return nil, usage, err
	}
	// The summary callback may update the normal request's tools, so
	// read the definitions only after it has returned.
	defs := prepare.tools(c)
	var candidate []llm.Message
	// Retention is optional: drop it rather than fail an oversized checkpoint.
	// After a provider overflow the local estimate is known to be wrong.
	options := []bool{true, false}
	if prepare != nil && prepare.skipFork {
		options = options[1:]
	}
	for _, retain := range options {
		candidate = p.replacement(body, retain)
		if prepare != nil {
			candidate, err = prepare.apply(ctx, c, candidate, defs)
			if cancelled := ctx.Err(); cancelled != nil {
				return nil, usage, cancelled
			}
		}
		if err == nil && c.checkpointContextFits(candidate, defs) && (c.Session == nil || session.CheckpointFits(candidate)) {
			break
		}
	}
	if err != nil {
		return nil, usage, err
	}
	return c.commitCheckpointWithStats(candidate, usage, p.archiveName, defs, p.stats(mode), p.started)
}
