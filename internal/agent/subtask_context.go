package agent

import (
	"encoding/json"
	"strings"

	"nook/internal/checkpoint"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/textutil"
)

// A previous checkpoint can already hold the newest receipt. Across the
// rollback baseline, raw history and checkpoint, retain at most one answer.
func newestSubtaskSource(history []llm.Message) int {
	for i := len(history) - 1; i >= 0; i-- {
		if history[i].Kind == session.SubtaskResultKind || history[i].Kind == "checkpoint" {
			return i
		}
		if session.IsTurnStart(history[i]) {
			break
		}
	}
	return -1
}

func subtaskContextText(m llm.Message, newest bool) string {
	var report session.SubtaskResult
	if err := json.Unmarshal([]byte(m.Content), &report); err != nil {
		report = session.SubtaskResult{Truncated: true}
	}
	if m.InvocationID != "" {
		report.InvocationID = m.InvocationID
	}
	if m.Observation != nil && m.Observation.OutputFile != "" {
		report.Transcript = m.Observation.OutputFile
	}
	limit := 0
	if !newest {
		report.TeamHint = "" // a hint describes the board only at its delivery
	}
	if newest {
		limit = session.MaxSubtaskResultBytes
	}
	if len(report.Result) > limit {
		report.Result = textutil.Prefix(report.Result, limit)
		report.Truncated = true
	}
	return report.Text()
}

// Earlier checkpoints recorded whole delegate receipts as decisions. Preserve
// their references even if checkpoint eviction already removed the artifact.
func compactSubtaskDecisions(state *checkpoint.State, keepNewest bool) bool {
	changed := false
	for i := len(state.Decisions) - 1; i >= 0; i-- {
		d := state.Decisions[i]
		if strings.HasPrefix(d.Source, "tool/"+session.SubtaskResultKind+":") ||
			strings.HasPrefix(d.Source, "user/"+session.SubtaskResultKind+":") {
			ref := subtaskContextText(llm.Message{Content: d.Content}, keepNewest)
			keepNewest = false
			state.Decisions[i].Content = ref
			changed = changed || ref != d.Content
		}
	}
	return changed
}

// pruneSubtaskReceipts edits only the detached candidate, before ordinary tool
// pruning can return early on reaching its headroom target.
func pruneSubtaskReceipts(history []llm.Message) (bool, error) {
	newest := newestSubtaskSource(history)
	changed := false
	for i, m := range history {
		switch m.Kind {
		case session.SubtaskResultKind:
			history[i].Content = subtaskContextText(m, i == newest)
		case "checkpoint":
			state, err := checkpoint.Decode([]byte(m.Content))
			if err != nil {
				return false, err
			}
			if compactSubtaskDecisions(&state, i == newest) {
				data, err := checkpoint.Encode(state)
				if err != nil {
					return false, err
				}
				history[i].Content = string(data)
			}
		}
		changed = changed || history[i].Content != m.Content
	}
	return changed, nil
}
