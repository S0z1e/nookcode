package agent

import (
	"math"
)

// ShouldCompact reports whether the last call's prompt tokens (the current
// context size, since history is resent in full each time) hit the trigger.
// An optional threshold overrides the default CompactThreshold; callers using
// the configured trigger pass cfg.effectiveCompactThreshold().
func ShouldCompact(lastPromptTokens, contextLimit int, threshold ...float64) bool {
	if contextLimit <= 0 {
		contextLimit = DefaultContextLimit
	}
	t := CompactThreshold
	if len(threshold) > 0 && threshold[0] > 0 && threshold[0] < 1 && !math.IsNaN(threshold[0]) {
		t = threshold[0]
	}
	return lastPromptTokens >= int(float64(contextLimit)*t)
}

// contextBudget is the trigger budget derived from the user's configured
// compactThreshold. It decides when automatic compaction starts.
func (c *Config) contextBudget() int {
	return c.contextBudgetAt(c.effectiveCompactThreshold())
}

// checkpointContextBudget is the budget used to validate checkpoint and
// replacement byte sizes. It is fixed at the default 0.7 window fraction and
// deliberately independent of the user's trigger threshold: a low
// compactThreshold only starts compaction earlier, it must not make the
// checkpoint itself too large to pass validation.
func (c *Config) checkpointContextBudget() int {
	return c.contextBudgetAt(CompactThreshold)
}

func (c *Config) contextBudgetAt(threshold float64) int {
	budget := int(float64(c.ContextLimit) * threshold)
	if c.Client != nil {
		budget = min(budget, c.ContextLimit-c.Client.OutputTokenLimit())
	}
	return budget
}
