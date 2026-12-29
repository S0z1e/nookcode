package agent

import (
	"math"
	"strings"
	"testing"

	"nook/internal/llm"
)

func TestCompactThresholdSplitFromCheckpointBudget(t *testing.T) {
	c := &Config{ContextLimit: 10000, CompactThreshold: 0.3}
	if got := c.contextBudget(); got != 3000 {
		t.Fatalf("trigger contextBudget = %d, want 3000", got)
	}
	if got := c.checkpointContextBudget(); got != 7000 {
		t.Fatalf("checkpointContextBudget = %d, want default 0.7 budget 7000", got)
	}
	if !c.needsCompact([]llm.Message{{Role: "user", Kind: "task", Content: strings.Repeat("a", 9600)}}) {
		t.Fatal("0.3 threshold should trigger around 2960 tokens")
	}
	if (&Config{ContextLimit: 10000}).needsCompact([]llm.Message{{Role: "user", Kind: "task", Content: strings.Repeat("a", 9600)}}) {
		t.Fatal("default 0.7 threshold should not trigger around 2960 tokens")
	}

	// ~3500 estimated tokens: rejected by the 0.3 trigger budget but accepted
	// by the fixed 0.7 checkpoint validation budget.
	msgs := []llm.Message{{Role: "user", Kind: "task", Content: strings.Repeat("a", 10500)}}
	if !c.checkpointContextFits(msgs, nil) {
		t.Fatal("checkpoint validation at 0.3 threshold still used the 0.3 trigger budget")
	}
	if c.checkpointContextFitsBudget(msgs, nil, c.contextBudget()) {
		t.Fatal("test message should exceed the 0.3 trigger budget to prove separation")
	}
	lowBytes := c.replacementContentByteBudget(nil, nil, nil)
	defBytes := (&Config{ContextLimit: 10000}).replacementContentByteBudget(nil, nil, nil)
	if lowBytes != defBytes || lowBytes <= 0 {
		t.Fatalf("replacement byte budget depended on trigger threshold: low=%d default=%d", lowBytes, defBytes)
	}
}

func TestShouldCompactUsesThresholdParameterAndDefaultsTo07(t *testing.T) {
	if ShouldCompact(3000, 10000) || !ShouldCompact(7000, 10000) {
		t.Fatal("two-argument ShouldCompact no longer defaults to 0.7")
	}
	if !ShouldCompact(3000, 10000, 0.3) || ShouldCompact(2999, 10000, 0.3) {
		t.Fatal("ShouldCompact did not honor explicit 0.3 threshold")
	}
	c := &Config{ContextLimit: 10000, CompactThreshold: 0.3}
	if !ShouldCompact(3000, 10000, c.effectiveCompactThreshold()) {
		t.Fatal("ShouldCompact did not follow configured trigger threshold")
	}
	for _, invalid := range []float64{0.0, -0.3, 1.0, 1.5, math.NaN()} {
		if ShouldCompact(3000, 10000, invalid) || !ShouldCompact(7000, 10000, invalid) {
			t.Fatalf("invalid threshold %v did not fall back to default 0.7", invalid)
		}
	}
}
