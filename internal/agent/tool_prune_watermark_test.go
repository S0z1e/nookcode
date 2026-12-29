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
	// Newest 17 (16K chars) are protected; c0..c22 are eligible and the first
	// batch (~21.7K saved) clears them all.
	for i := 0; i <= 22; i++ {
		if !isCleared(view, fmt.Sprintf("c%d", i)) {
			t.Fatalf("first batch did not clear c%d", i)
		}
	}
	if isCleared(view, "c23") {
		t.Fatal("protected c23 was cleared in first batch")
	}

	// One new 1000-char output pushes only c23 out of the window: ~944 new
	// chars is below 8000, so c23 must stay unpruned; old cleared outputs stay.
	add("c40", 1000)
	view = contents(cfg.promptView(msgs))
	for i := 0; i <= 22; i++ {
		if !isCleared(view, fmt.Sprintf("c%d", i)) {
			t.Fatalf("previously cleared c%d reverted after small new output", i)
		}
	}
	if isCleared(view, "c23") {
		t.Fatal("small newly reclaimable output c23 triggered an immediate batch")
	}

	// Seven more new outputs expose c24..c30: total newly reclaimable 8*~944 =
	// ~7552, still below 8000 -> none of c23..c30 may clear.
	for i := 41; i <= 47; i++ {
		add(fmt.Sprintf("c%d", i), 1000)
	}
	view = contents(cfg.promptView(msgs))
	for i := 23; i <= 30; i++ {
		if isCleared(view, fmt.Sprintf("c%d", i)) {
			t.Fatalf("c%d cleared before new savings reached 8000", i)
		}
	}

	// One more output exposes c31: newly reclaimable reaches 9*~944 > 8000,
	// so the whole fresh batch c23..c31 clears at once.
	add("c48", 1000)
	view = contents(cfg.promptView(msgs))
	for i := 23; i <= 31; i++ {
		if !isCleared(view, fmt.Sprintf("c%d", i)) {
			t.Fatalf("second batch did not clear c%d after new savings reached 8000", i)
		}
	}
	for i := 32; i <= 48; i++ {
		if isCleared(view, fmt.Sprintf("c%d", i)) {
			t.Fatalf("protected c%d was cleared in second batch", i)
		}
	}
}
