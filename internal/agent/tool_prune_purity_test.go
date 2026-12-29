package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"nook/internal/llm"
)

func pruneHistoryWithIDs(count, size int) []llm.Message {
	msgs := []llm.Message{{Role: "user", Kind: "task", Content: "task"}}
	for i := 0; i < count; i++ {
		id := fmt.Sprintf("c%d", i)
		msgs = append(msgs,
			llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: id, Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{}`}}}},
			llm.Message{Role: "tool", ToolCallID: id, Content: strings.Repeat("a", size)})
	}
	return msgs
}

func prunePlainHistory(count, size int) []llm.Message {
	msgs := []llm.Message{{Role: "user", Kind: "task", Content: "task"}}
	for i := 0; i < count; i++ {
		prefix := fmt.Sprintf("out-%02d:", i)
		msgs = append(msgs,
			llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{{Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{}`}}}},
			llm.Message{Role: "tool", Content: prefix + strings.Repeat("x", size-len(prefix))})
	}
	return msgs
}

func pruneToolContents(view []llm.Message) map[string]string {
	out := make(map[string]string)
	for _, m := range view {
		if m.Role == "tool" {
			out[m.ToolCallID] = m.Content
		}
	}
	return out
}

func pruneCleared(cs map[string]string, id string) bool {
	return strings.HasPrefix(cs[id], dailyPrunedPrefix)
}

func TestDailyToolPruningResetSessionStateDoesNotLeakClearedOutputs(t *testing.T) {
	cfg := &Config{}
	sessionA := pruneHistoryWithIDs(30, 1000)
	viewA := pruneToolContents(cfg.promptView(sessionA))
	for i := 0; i <= 8; i++ {
		if id := fmt.Sprintf("c%d", i); !pruneCleared(viewA, id) {
			t.Fatalf("session A completed bucket did not clear %s", id)
		}
	}
	for i := 9; i <= 12; i++ {
		if id := fmt.Sprintf("c%d", i); pruneCleared(viewA, id) {
			t.Fatalf("session A unfinished tail bucket cleared %s", id)
		}
	}

	cfg.ResetSessionState()
	// Session B reuses the same ToolCallIDs, but its eligible outputs total
	// 4*943 chars, below the 8000 batch threshold, so none may be pruned.
	sessionB := pruneHistoryWithIDs(12, 1000)
	gotB := pruneToolContents(cfg.promptView(sessionB))
	wantB := pruneToolContents((&Config{}).promptView(sessionB))
	for i := 0; i < 12; i++ {
		id := fmt.Sprintf("c%d", i)
		if pruneCleared(gotB, id) {
			t.Fatalf("%s: cleared state from the previous session leaked after ResetSessionState", id)
		}
		if gotB[id] != wantB[id] {
			t.Fatalf("%s: session B view differs from a fresh Config after ResetSessionState", id)
		}
	}
}

func TestDailyToolPruningResumeRendersIdenticalView(t *testing.T) {
	cfg := &Config{}
	msgs := pruneHistoryWithIDs(30, 1000)
	_ = cfg.promptView(msgs) // earlier render in the same session
	// Append one more output, mirroring a session that accumulated batches
	// before being resumed.
	msgs = append(msgs,
		llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "c30", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{}`}}}},
		llm.Message{Role: "tool", ToolCallID: "c30", Content: strings.Repeat("a", 1000)})
	before := pruneToolContents(cfg.promptView(msgs))
	for i := 0; i <= 8; i++ {
		if id := fmt.Sprintf("c%d", i); !pruneCleared(before, id) {
			t.Fatalf("before resume, completed bucket did not clear %s", id)
		}
	}
	for i := 9; i <= 13; i++ {
		if id := fmt.Sprintf("c%d", i); pruneCleared(before, id) {
			t.Fatalf("before resume, unfinished tail bucket cleared %s", id)
		}
	}

	// --resume loads the persisted transcript (full tool outputs) into a fresh
	// Config; the rendered prompt view must match what the model saw before.
	raw, err := json.Marshal(msgs)
	if err != nil {
		t.Fatal(err)
	}
	var restored []llm.Message
	if err := json.Unmarshal(raw, &restored); err != nil {
		t.Fatal(err)
	}
	after := pruneToolContents((&Config{}).promptView(restored))
	if len(after) != len(before) {
		t.Fatalf("resumed view has %d tools, want %d", len(after), len(before))
	}
	for id, want := range before {
		if after[id] != want {
			t.Fatalf("resumed view differs for %s: got %q want %q", id, after[id], want)
		}
	}
}

func TestDailyToolPruningEstimationPathsArePure(t *testing.T) {
	history := pruneHistoryWithIDs(30, 1000)
	candidate := pruneHistoryWithIDs(12, 1000)
	baselineHistory := pruneToolContents((&Config{ContextLimit: 100000}).promptView(history))
	baselineCandidate := pruneToolContents((&Config{ContextLimit: 100000}).promptView(candidate))
	for i := 0; i < 12; i++ {
		if id := fmt.Sprintf("c%d", i); pruneCleared(baselineCandidate, id) {
			t.Fatalf("candidate %s should not prune on its own", id)
		}
	}

	cfg := &Config{ContextLimit: 100000}
	// Estimation paths, including prepare.apply's candidate size check.
	_ = cfg.contextTokens(cfg.promptView(history), cfg.Tools)
	_ = cfg.checkpointContextFits(history, nil)
	_ = cfg.contextTokens(cfg.promptView(cfg.requestMessagesForEstimate(history)), cfg.Tools)
	if _, err := (&checkpointPreparation{}).apply(context.Background(), cfg, history, nil); err != nil {
		t.Fatalf("candidate size check failed: %v", err)
	}

	gotCandidate := pruneToolContents(cfg.promptView(candidate))
	for id, want := range baselineCandidate {
		if gotCandidate[id] != want {
			t.Fatalf("candidate %s changed after estimation paths on another history", id)
		}
	}
	gotHistory := pruneToolContents(cfg.promptView(history))
	for id, want := range baselineHistory {
		if gotHistory[id] != want {
			t.Fatalf("real request render changed for %s after estimation paths", id)
		}
	}
}

func TestDailyToolPruningStableAcrossIndexShiftsWithoutToolCallIDs(t *testing.T) {
	cfg := &Config{}
	history := prunePlainHistory(40, 1000)
	base := make([]bool, 0, 40)
	for _, m := range cfg.promptView(history) {
		if m.Role == "tool" {
			base = append(base, strings.HasPrefix(m.Content, dailyPrunedPrefix))
		}
	}
	if len(base) != 40 {
		t.Fatalf("got %d tool messages, want 40", len(base))
	}
	for i := range base {
		if want := i <= 17; base[i] != want {
			t.Fatalf("tool %d cleared=%v, want %v", i, base[i], want)
		}
	}

	// Prepending a summary shifts every message index; the cleared set must
	// still be derived from the same outputs.
	shifted := append([]llm.Message{{Role: "user", Kind: "summary", Content: "Previous conversation summary:\nshift"}}, history...)
	shiftedCleared := make([]bool, 0, 40)
	for _, m := range cfg.promptView(shifted) {
		if m.Role == "tool" {
			shiftedCleared = append(shiftedCleared, strings.HasPrefix(m.Content, dailyPrunedPrefix))
		}
	}
	if len(shiftedCleared) != len(base) {
		t.Fatalf("shifted history has %d tools, want %d", len(shiftedCleared), len(base))
	}
	for i := range base {
		if shiftedCleared[i] != base[i] {
			t.Fatalf("index shift changed cleared state of tool %d: got %v want %v", i, shiftedCleared[i], base[i])
		}
	}

	// Compaction drops the oldest ten tool outputs; remaining outputs are
	// re-bucketed from the remaining history (c10..c18 clear, c19..c22 stay).
	compacted := append([]llm.Message{{Role: "user", Kind: "summary", Content: "Previous conversation summary:\ncompacted"}}, history[1+2*10:]...)
	compactedCleared := make([]bool, 0, 30)
	for _, m := range cfg.promptView(compacted) {
		if m.Role == "tool" {
			compactedCleared = append(compactedCleared, strings.HasPrefix(m.Content, dailyPrunedPrefix))
		}
	}
	if len(compactedCleared) != 30 {
		t.Fatalf("compacted history has %d tools, want 30", len(compactedCleared))
	}
	for i := range compactedCleared {
		if want := i <= 8; compactedCleared[i] != want {
			t.Fatalf("compacted tool %d cleared=%v, want %v", i, compactedCleared[i], want)
		}
	}

	// Rendering other histories must not change the original history's view.
	again := make([]bool, 0, 40)
	for _, m := range cfg.promptView(history) {
		if m.Role == "tool" {
			again = append(again, strings.HasPrefix(m.Content, dailyPrunedPrefix))
		}
	}
	for i := range base {
		if again[i] != base[i] {
			t.Fatalf("tool %d changed after rendering other histories", i)
		}
	}
}
