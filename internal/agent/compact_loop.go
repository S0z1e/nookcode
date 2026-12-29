package agent

import (
	"context"
	"errors"
	"path/filepath"
	"strings"
	"time"

	"nook/internal/llm"
	"nook/internal/tools"
)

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

func normalizeCompactPath(exec *tools.Executor, p string) string {
	clean := filepath.Clean(p)
	if exec != nil && exec.Root != "" && filepath.IsAbs(clean) {
		if rel, err := filepath.Rel(exec.Root, clean); err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return filepath.ToSlash(rel)
		}
	}
	return filepath.ToSlash(clean)
}
