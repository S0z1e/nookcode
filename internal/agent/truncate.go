package agent

import (
	"fmt"
	"strings"

	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/textutil"
)

// Each tool result has one deterministic cap, and results from earlier user
// turns are replaced by a short placeholder at render time (see
// pruneOldToolResults). The session always retains the full observations;
// only the rendered prompt is aged.
const toolResultMaxChars = 32 * 1024

const prunedToolResultPlaceholder = "[earlier tool output pruned to save context]"

const prunedToolResultPrefix = "[earlier tool output pruned"

// isPrunedToolOutput recognizes both the compaction placeholder and the
// render-time one, which adds the original length.
func isPrunedToolOutput(content string) bool {
	return strings.HasPrefix(content, prunedToolResultPrefix)
}

// prunedToolOutput is the render-time replacement for a pruned result.
func prunedToolOutput(content string) string {
	return fmt.Sprintf("%s to save context: %d chars]", prunedToolResultPrefix, len(content))
}

// neverPrunedTools carry decisions or coordination state that stays useful
// across turns even when their raw output is old.
var neverPrunedTools = map[string]bool{
	"ask_user":     true,
	"send_message": true,
	"subagent":     true,
	"list_agents":  true,
	"wait_agent":   true,
}

func protectedTool(name string) bool {
	return neverPrunedTools[name] || strings.HasPrefix(name, "team_task_")
}

// prunableToolResult reports whether a tool result may be replaced with the
// pruning placeholder. Errors, subtask receipts, stopped-job failures, and
// protected tools carry decisions the model must keep, so they are exempt.
func prunableToolResult(m *llm.Message, callNames map[string]string) bool {
	if m.Role != "tool" || m.ToolError || m.Kind == session.SubtaskResultKind {
		return false
	}
	if protectedTool(callNames[m.ToolCallID]) || isPrunedToolOutput(m.Content) {
		return false
	}
	// Never replace an output with a longer placeholder.
	if len(m.Content) <= len(prunedToolOutput(m.Content)) {
		return false
	}
	for _, completed := range m.Observation.JobCompletions() {
		if completed.Failure != nil || completed.Job.Error != "" {
			return false
		}
	}
	return true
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
