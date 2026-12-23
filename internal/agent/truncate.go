package agent

import (
	"fmt"
	"strings"

	"nook/internal/llm"
	"nook/internal/textutil"
)

// Each tool result has one deterministic cap. Between context checkpoints,
// appending history never changes a result that has already been sent. The
// session retains full observations until a checkpoint archives and replaces
// older content; ordinary prompt rendering never ages or prunes messages.
const toolResultMaxChars = 32 * 1024

const prunedToolResultPlaceholder = "[earlier tool output pruned to save context]"

const prunedPlaceholderMaxBytes = 320

// prunedToolPlaceholder returns a compact single-line placeholder, preserving
// the captured output file path when available so the model can re-read or grep
// it on demand instead of re-running an expensive command.
func prunedToolPlaceholder(m llm.Message, resolvedFailure bool) string {
	if m.Observation != nil && m.Observation.OutputFile != "" {
		toolName := m.Observation.Tool
		if toolName == "" {
			toolName = "tool"
		}
		var s string
		if resolvedFailure {
			s = fmt.Sprintf("[earlier failed %s output pruned; later resolved; full output in %s]", toolName, m.Observation.OutputFile)
		} else {
			s = fmt.Sprintf("[earlier %s output pruned to save context; full output in %s]", toolName, m.Observation.OutputFile)
		}
		s = strings.NewReplacer("\n", " ", "\r", " ").Replace(s)
		if len(s) <= prunedPlaceholderMaxBytes {
			return s
		}
	}
	if resolvedFailure {
		return "[earlier failed tool output pruned; later resolved]"
	}
	return prunedToolResultPlaceholder
}

func truncateToolResults(msgs []llm.Message, maxChars int) []llm.Message {
	out := make([]llm.Message, len(msgs))
	copy(out, msgs)
	truncateToolResultsInPlace(out, maxChars)
	return out
}

func truncateToolResultsInPlace(msgs []llm.Message, maxChars int) {
	for i := range msgs {
		if msgs[i].Role != "tool" {
			continue
		}
		msgs[i].Content = capText(msgs[i].Content, maxChars)
	}
}

// capText bounds s to max chars, keeping head + tail with a marker.
func capText(s string, max int) string {
	if len(s) <= max {
		return s
	}
	head := max * 3 / 4
	tail := max - head
	return fmt.Sprintf("%s\n... [truncated: %d chars shown of %d] ...\n%s",
		textutil.Prefix(s, head), max, len(s), textutil.Suffix(s, tail))
}
