package agent

import (
	"context"
	"time"

	"nook/internal/llm"
	"nook/internal/session"
)

// tryCommitCompactReplacement retries a bounded replacement candidate after
// the full one was rejected by the compaction budget. Each candidate is
// hydrated, prepared and validated as a whole before commit.
func (c *Config) tryCommitCompactReplacement(ctx context.Context, system, replacement []llm.Message, prepare *checkpointPreparation, usage llm.Usage, archiveName, mode string, beforeMsgs, beforeTokens int, started time.Time) ([]llm.Message, error) {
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
