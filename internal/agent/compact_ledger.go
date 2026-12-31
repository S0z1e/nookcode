package agent

import (
	"fmt"
	"regexp"
	"strings"
	"unicode"

	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/textutil"
	"nook/internal/tools"
)

// The mechanical ledger records older steps one line each without a model call.
const (
	minLedgerBytes    = 10240
	ledgerHeader      = "## Step History (append-only)"
	ledgerOmitted     = "- [... older steps omitted to fit checkpoint budget]"
	ledgerArgBytes    = 200
	ledgerResultBytes = 240
	ledgerNoteBytes   = 300

	retainedNoticeKind = "retained_notice"
	ledgerKind         = "ledger"
	summaryKind        = "summary"
)

var ledgerWrapperTag = regexp.MustCompile(`(?i)<(\s*/?\s*(?:untrusted_tool_result|context_summary))`)

// sanitizeLedger makes text safe for one ledger line: control and invisible
// format characters are removed, and it cannot close its wrapper tag.
func sanitizeLedger(s string) string {
	s = strings.Map(func(r rune) rune {
		switch {
		case r == '\n' || r == '\r' || r == '\t' || r == '\u2028' || r == '\u2029':
			return ' '
		case unicode.IsControl(r) || unicode.Is(unicode.Cf, r):
			return -1
		}
		return r
	}, strings.ToValidUTF8(s, "\uFFFD"))
	return ledgerWrapperTag.ReplaceAllString(s, "‹$1")
}

// ledgerExcerpt keeps both ends, since errors usually sit at the end.
func ledgerExcerpt(s string, limit int) string {
	if len(s) > limit {
		s = textutil.Prefix(s, limit/2) + " … " + textutil.Suffix(s, limit/2)
	}
	return strings.TrimSpace(sanitizeLedger(s))
}

// toolCallTarget resolves the deferred proxy to the tool that actually ran.
func toolCallTarget(call llm.ToolCall) (string, string) {
	name, args := call.Function.Name, call.Function.Arguments
	if name == tools.ToolCallTool {
		if inner, innerArgs, err := unwrapToolCallProxy(args); err == nil && inner != "" {
			return inner, innerArgs
		}
	}
	return name, args
}

// ledgerLines renders msgs as ledger lines numbered after step, returning the
// last number used. User statements are excluded: the checkpoint keeps them.
func ledgerLines(msgs []llm.Message, step int) ([]string, int) {
	var lines []string
	calls := make(map[string]llm.ToolCall)
	add := func(format string, args ...any) {
		step++
		lines = append(lines, fmt.Sprintf("- Step %d ", step)+fmt.Sprintf(format, args...))
	}
	for _, m := range msgs {
		switch {
		case m.Role == "assistant":
			if text := ledgerExcerpt(m.Content, ledgerNoteBytes); text != "" {
				add("[NOTE]: %s", text)
			}
			for _, call := range m.ToolCalls {
				calls[call.ID] = call
			}
		case m.Role == "tool":
			status := "ok"
			if m.ToolError {
				status = "error"
			}
			name, args := toolCallTarget(calls[m.ToolCallID])
			result := m.Content
			if m.Kind == session.SubtaskResultKind {
				result = subtaskContextText(m, false)
			}
			note := ""
			if name == "read" && len(result) > ledgerResultBytes {
				note = " [file content omitted; re-read with a narrower offset/limit if needed]"
			}
			if o := m.Observation; o != nil && o.OutputFile != "" {
				note += " full output: " + sanitizeLedger(o.OutputFile)
			}
			add("[%s]: tool=%s | args=%q → %s%s", status, sanitizeLedger(name), ledgerExcerpt(args, ledgerArgBytes), ledgerExcerpt(result, ledgerResultBytes), note)
		case m.Kind == agentMessageKind:
			add("[MESSAGE]: %s", ledgerExcerpt(m.Content, ledgerResultBytes))
		case m.Kind == "job":
			status := "ok"
			if m.ToolError {
				status = "error"
			}
			add("[JOB %s]: %s", status, ledgerExcerpt(m.Content, ledgerResultBytes))
		}
	}
	return lines, step
}

// ledgerByteBudget is 2% of the compaction budget, never below the floor.
func ledgerByteBudget(budget int) int {
	return max(minLedgerBytes, budget/50*3)
}

// trimLedger keeps the newest lines that fit, marking any that were dropped.
func trimLedger(lines []string, maxBytes int) ([]string, bool) {
	used := 0
	for i := len(lines) - 1; i >= 0; i-- {
		used += len(lines[i]) + 1
		if used > maxBytes-len(ledgerOmitted)-1 {
			return append([]string{ledgerOmitted}, lines[i+1:]...), true
		}
	}
	return lines, false
}
