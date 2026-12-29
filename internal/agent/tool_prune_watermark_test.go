package agent

import (
	"fmt"
	"strings"
	"testing"

	"nook/internal/llm"
)

func TestDailyToolPruningBatchThresholdCountsOnlyNewSavings(t *testing.T) {
	msgs := []llm.Message{{Role: "user", Kind: "task", Content: "task"}}
	add := func(id string, n int) {
		msgs = append(msgs,
			llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: id, Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{}`}}}},
			llm.Message{Role: "tool", ToolCallID: id, Content: strings.Repeat("a", n)})
	}
	for i := 0; i < 40; i++ {
		add(fmt.Sprintf("c%d", i), 1000)
	}
	cfg := &Config{}

	contents := func(view []llm.Message) map[string]string {
		out := make(map[string]string)
		for _, m := range view {
			if m.Role == "tool" {
				out[m.ToolCallID] = m.Content
			}
		}
		return out
	}
	isCleared := func(cs map[string]string, id string) bool {
		return strings.HasPrefix(cs[id], dailyPrunedPrefix)
	}
	view := contents(cfg.promptView(msgs))
	// Newest 17 (16K chars) are protected; c0..c22 are eligible and form two
	// completed chronological buckets of 9 outputs each (9*943 >= 8000).
	for i := 0; i <= 17; i++ {
		if !isCleared(view, fmt.Sprintf("c%d", i)) {
			t.Fatalf("completed bucket did not clear c%d", i)
		}
	}
	for i := 18; i <= 22; i++ {
		if isCleared(view, fmt.Sprintf("c%d", i)) {
			t.Fatalf("unfinished tail bucket cleared c%d before reaching 8000", i)
		}
	}
	if isCleared(view, "c23") {
		t.Fatal("protected c23 was cleared")
	}

	// One new 1000-char output pushes only c23 out of the window: the tail
	// bucket c18..c23 holds 6*943 chars, below 8000, so none of it clears;
	// completed buckets stay cleared.
	add("c40", 1000)
	view = contents(cfg.promptView(msgs))
	for i := 0; i <= 17; i++ {
		if !isCleared(view, fmt.Sprintf("c%d", i)) {
			t.Fatalf("previously cleared c%d reverted after small new output", i)
		}
	}
	for i := 18; i <= 23; i++ {
		if isCleared(view, fmt.Sprintf("c%d", i)) {
			t.Fatalf("tail bucket c%d cleared before reaching 8000", i)
		}
	}

	// Two more new outputs expose c24..c25: the tail bucket c18..c25 holds
	// 8*943 = 7544 chars, still below 8000 -> none may clear.
	for i := 41; i <= 42; i++ {
		add(fmt.Sprintf("c%d", i), 1000)
	}
	view = contents(cfg.promptView(msgs))
	for i := 18; i <= 25; i++ {
		if isCleared(view, fmt.Sprintf("c%d", i)) {
			t.Fatalf("c%d cleared before tail bucket reached 8000", i)
		}
	}

	// One more output exposes c26: the tail bucket c18..c26 reaches
	// 9*943 = 8487 >= 8000, so it clears at once.
	add("c43", 1000)
	view = contents(cfg.promptView(msgs))
	for i := 0; i <= 26; i++ {
		if !isCleared(view, fmt.Sprintf("c%d", i)) {
			t.Fatalf("bucket did not clear c%d after reaching 8000", i)
		}
	}
	for i := 27; i <= 43; i++ {
		if isCleared(view, fmt.Sprintf("c%d", i)) {
			t.Fatalf("protected c%d was cleared", i)
		}
	}

	// The next new output starts a fresh tail bucket: ~943 chars stays
	// unpruned while all completed buckets remain cleared.
	add("c44", 1000)
	view = contents(cfg.promptView(msgs))
	for i := 0; i <= 26; i++ {
		if !isCleared(view, fmt.Sprintf("c%d", i)) {
			t.Fatalf("previously cleared c%d reverted after new output", i)
		}
	}
	for i := 27; i <= 44; i++ {
		if isCleared(view, fmt.Sprintf("c%d", i)) {
			t.Fatalf("c%d cleared in an unfinished tail bucket", i)
		}
	}
}
