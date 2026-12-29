package agent

import (
	"nook/internal/llm"
)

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

func (c *Config) addNestedUsage(u llm.Usage) {
	if c == nil || !u.Valid() {
		return
	}
	c.nestedUsageMu.Lock()
	c.addObservedUsage(&c.nestedUsage, u)
	c.nestedUsageMu.Unlock()
}

func (c *Config) takeNestedUsage() llm.Usage {
	c.nestedUsageMu.Lock()
	defer c.nestedUsageMu.Unlock()
	u := c.nestedUsage
	c.nestedUsage = llm.Usage{}
	return u
}
