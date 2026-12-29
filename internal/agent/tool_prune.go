package agent

import (
	"fmt"
	"slices"
	"strings"

	"nook/internal/llm"
	"nook/internal/session"
)

// Daily tool-output pruning replaces old, large, non-critical tool results with
// a compact placeholder ONLY in the rendered prompt view. The persisted
// transcript (msgs and session JSONL) keeps full outputs.
//
// Conservative protections (both hold via union of protected indices):
//   - the newest pruneProtectRecentTools tool results are never touched;
//   - tool results within the newest pruneProtectRecentChars characters are
//     never touched (union = at least both windows protected);
//   - a single output must exceed pruneMinToolOutputChars to be eligible;
//   - a batch is applied only when total reclaimable chars reach
//     pruneMinBatchSavedChars, avoiding cache-prefix churn for tiny savings.
const (
	pruneProtectRecentTools = 8
	pruneProtectRecentChars = 16 * 1024
	pruneMinToolOutputChars = 600
	pruneMinBatchSavedChars = 8000
	dailyPrunedPrefix       = "[earlier tool output cleared to save context:"
)

func (c *Config) toolOutputPruningEnabled() bool {
	return c == nil || c.ToolOutputPruning == nil || *c.ToolOutputPruning
}

var dailyPruneExemptTools = map[string]bool{
	"ask_user":         true,
	"send_message":     true,
	"delegate":         true,
	"subagent":         true,
	"list_agents":      true,
	"wait_agent":       true,
	"team_task":        true,
	"team_task_create": true,
	"team_task_update": true,
	"team_task_get":    true,
	"team_task_list":   true,
	"team_send":        true,
	"team_mailbox":     true,
	"team_status":      true,
}

func exemptFromDailyPrune(name string) bool {
	return dailyPruneExemptTools[name] || strings.HasPrefix(name, "team_task")
}

func dailyPrunePlaceholder(m llm.Message) string {
	base := fmt.Sprintf("%s %d chars", dailyPrunedPrefix, len(m.Content))
	if m.Observation != nil && m.Observation.OutputFile != "" {
		p := strings.NewReplacer("\n", " ", "\r", " ").Replace(m.Observation.OutputFile)
		return base + "; output file: " + p + "]"
	}
	return base + "]"
}

func dailyPrunableTool(m *llm.Message, callNames map[string]string) bool {
	if m.Role != "tool" || m.ToolError || len(m.Content) <= pruneMinToolOutputChars {
		return false
	}
	if strings.HasPrefix(m.Content, dailyPrunedPrefix) {
		return false
	}
	switch m.Kind {
	case session.SubtaskResultKind, notExecutedKind, stopPendingKind, guidanceDeferredKind, guidanceChunkKind, "interrupted":
		return false
	}
	if m.Observation != nil {
		if m.Observation.Failure != nil || m.Observation.Recovery {
			return false
		}
		for _, completed := range m.Observation.JobCompletions() {
			if completed.Failure != nil || completed.Job.Error != "" {
				return false
			}
		}
	}
	name := callNames[m.ToolCallID]
	if name == "" && m.Observation != nil {
		name = m.Observation.Tool
	}
	return !exemptFromDailyPrune(name)
}

func pruneDailyToolOutputs(msgs []llm.Message) []llm.Message {
	callNames := make(map[string]string)
	var toolIdx []int
	for i := range msgs {
		m := &msgs[i]
		for _, tc := range m.ToolCalls {
			callNames[tc.ID] = tc.Function.Name
		}
		if m.Role == "tool" {
			toolIdx = append(toolIdx, i)
		}
	}
	if len(toolIdx) == 0 {
		return msgs
	}
	protected := make(map[int]bool)
	start := max(0, len(toolIdx)-pruneProtectRecentTools)
	for _, idx := range toolIdx[start:] {
		protected[idx] = true
	}
	chars := 0
	for j := len(toolIdx) - 1; j >= 0; j-- {
		idx := toolIdx[j]
		protected[idx] = true
		chars += len(msgs[idx].Content)
		if chars >= pruneProtectRecentChars {
			break
		}
	}
	type repl struct {
		idx   int
		text  string
		saved int
	}
	var batch []repl
	savedTotal := 0
	for j := len(toolIdx) - 1; j >= 0; j-- {
		idx := toolIdx[j]
		if protected[idx] {
			continue
		}
		m := &msgs[idx]
		if !dailyPrunableTool(m, callNames) {
			continue
		}
		ph := dailyPrunePlaceholder(*m)
		saved := len(m.Content) - len(ph)
		if saved <= 0 {
			continue
		}
		batch = append(batch, repl{idx: idx, text: ph, saved: saved})
		savedTotal += saved
	}
	if savedTotal < pruneMinBatchSavedChars {
		return msgs
	}
	out := slices.Clone(msgs)
	for _, r := range batch {
		out[r.idx].Content = r.text
	}
	return out
}
