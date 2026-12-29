package agent

import (
	"slices"
	"time"

	"nook/internal/llm"
)

func (c *Config) checkpointContextFits(msgs []llm.Message, defs []llm.ToolDef) bool {
	return c.checkpointContextFitsBudget(msgs, defs, c.checkpointContextBudget())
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
