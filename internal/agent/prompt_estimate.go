package agent

import (
	"nook/internal/llm"
)

// estimateRepairedPromptStats computes the exact estimatePromptStats of
// c.promptViewRepaired(repaired) without allocating a copy when repaired has
// no anchored stopped-job displays.
func estimateRepairedPromptStats(repaired []llm.Message, defs []llm.ToolDef, guidanceEnabled bool, pruneToolOutput ...bool) (int, int) {
	if len(pruneToolOutput) > 0 && pruneToolOutput[0] {
		repaired = pruneDailyToolOutputs(repaired)
	}
	totalBytes, images := toolDefsByteLen(defs), 0
	lastCP := lastCheckpointIndex(repaired)
	for i := range repaired {
		m := &repaired[i]
		if m.Kind == "checkpoint" && i < lastCP {
			continue
		}
		contentLen := len(m.Content)
		if m.Role == "tool" {
			contentLen = cappedTextLen(m.Content, toolResultMaxChars)
		}
		switch m.Kind {
		case "checkpoint":
			contentLen += len(checkpointNotice)
		case guidanceMessageKind, guidanceChunkKind:
			if !guidanceEnabled {
				contentLen = len(unavailableGuidancePlaceholder)
			}
		}
		b, img := messageBaseBytes(m, contentLen)
		totalBytes += b
		images += img
	}
	return totalBytes, images
}

func estimatePromptTokens(msgs []llm.Message, defs []llm.ToolDef) int {
	totalBytes, images := estimatePromptStats(msgs, defs)
	return (totalBytes+2)/3 + images*2048
}

func hasAnchoredJob(msgs []llm.Message) bool {
	for i := range msgs {
		if m := &msgs[i]; m.Kind == "job" && m.Observation != nil && m.Observation.BeforeInvocationID != "" {
			return true
		}
	}
	return false
}
