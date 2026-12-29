package agent

import (
	"context"
	"strings"
	"testing"

	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

// assertInjectedWireToolPairing checks no assistant tool_calls batch is interrupted by a
// user message before every call ID has a matching tool result.
func assertInjectedWireToolPairing(t *testing.T, msgs []llm.Message) {
	t.Helper()
	for i := 0; i < len(msgs); i++ {
		if msgs[i].Role != "assistant" || len(msgs[i].ToolCalls) == 0 {
			continue
		}
		want := map[string]bool{}
		for _, tc := range msgs[i].ToolCalls {
			want[tc.ID] = true
		}
		j := i + 1
		for ; j < len(msgs) && msgs[j].Role == "tool"; j++ {
			delete(want, msgs[j].ToolCallID)
		}
		if len(want) != 0 {
			t.Fatalf("assistant tool calls %v not answered by immediately following tool results", want)
		}
	}
}

func TestInjectedBudgetKindsPairingHardRulesAndCompaction(t *testing.T) {
	injected := []llm.Message{
		{Role: "user", Kind: "step_reminder", Content: "Step budget reminder: 10 of 12 steps used; do not forget to verify."},
		{Role: "user", Kind: "step_extend", Content: "You have a one-time grace of 10 more step(s); never call unsafe tools."},
		{Role: "user", Kind: "early_finish_verify", Content: "Before ending this turn, check your work; you must run tests."},
	}
	for _, m := range injected {
		if session.IsTurnStart(m) {
			t.Fatalf("injected Kind %q must not be treated as a user turn start", m.Kind)
		}
	}

	hist := []llm.Message{
		{Role: "user", Kind: "task", Content: "ORIGINAL-USER-TASK-MARKER 实现登录功能"},
		{Role: "assistant", Content: "checking files", ToolCalls: []llm.ToolCall{{ID: "call_1", Type: "function", Function: llm.FunctionCall{Name: "glob", Arguments: `{"pattern":"*"}`}}}},
		{Role: "tool", ToolCallID: "call_1", Content: "a.go"},
	}
	hist = append(hist, injected...)
	// Interleave tool round after injected messages to verify mixed sequences stay valid.
	hist = append(hist,
		llm.Message{Role: "assistant", Content: "continuing", ToolCalls: []llm.ToolCall{{ID: "call_2", Type: "function", Function: llm.FunctionCall{Name: "glob", Arguments: `{"pattern":"*.go"}`}}}},
		llm.Message{Role: "tool", ToolCallID: "call_2", Content: "main.go"},
	)

	rules := collectUserHardRules(hist)
	if !strings.Contains(rules, "ORIGINAL-USER-TASK-MARKER") {
		t.Fatalf("user hard rules lost original task: %q", rules)
	}
	for _, marker := range []string{"Step budget reminder:", "You have a one-time grace of", "Before ending this turn, check your work"} {
		if strings.Contains(rules, marker) {
			t.Fatalf("injected system user message %q leaked into <user-hard-rules>: %q", marker, rules)
		}
	}

	c := &Config{
		ContextLimit:   DefaultContextLimit,
		Exec:           &tools.Executor{Root: "/tmp"},
		Tools:          ToolDefs(),
		CompactGapPass: newBool(false),
		CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
			return "## Goal\nSummary of work done so far", llm.Usage{}, nil
		},
	}
	pv := c.promptView(hist)
	assertInjectedWireToolPairing(t, pv)
	for _, kind := range []string{"step_reminder", "step_extend", "early_finish_verify"} {
		found := false
		for _, m := range pv {
			if m.Kind == kind {
				found = true
			}
		}
		if !found {
			t.Fatalf("promptView dropped Kind %q", kind)
		}
	}

	out, _, err := c.Compact(context.Background(), hist)
	if err != nil {
		t.Fatalf("Compact failed with injected Kinds: %v", err)
	}
	assertInjectedWireToolPairing(t, out)
	for _, m := range out {
		if m.Kind == userHardRulesKind {
			for _, marker := range []string{"Step budget reminder:", "You have a one-time grace of", "Before ending this turn, check your work"} {
				if strings.Contains(m.Content, marker) {
					t.Fatalf("compaction preserved injected %q inside <user-hard-rules>: %q", marker, m.Content)
				}
			}
		}
	}
}
