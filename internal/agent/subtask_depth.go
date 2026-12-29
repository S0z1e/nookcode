package agent

import "nook/internal/llm"

func (c *Config) effectiveSubtaskMaxDepth() int {
	d := DefaultSubtaskMaxDepth
	if c != nil && c.SubtaskMaxDepth > 0 {
		d = c.SubtaskMaxDepth
	}
	return min(d, MaxSubtaskMaxDepth)
}

func (c *Config) remainingSubtaskDepth() int {
	if c == nil {
		return DefaultSubtaskMaxDepth
	}
	return max(0, c.effectiveSubtaskMaxDepth()-c.SubtaskDepth)
}

func subtaskWorktreeSettingEnabled(setting *bool) bool {
	return setting == nil || *setting
}

// applySubtaskToolDescription canonicalizes the delegate description on any
// tool slice built for this Config (eager, deferred, or rebuilt lists).
func (c *Config) applySubtaskToolDescription(defs []llm.ToolDef) []llm.ToolDef {
	return ApplySubtaskWorktreeToolDescription(defs, c.SubtaskWorktreeEnabled())
}
