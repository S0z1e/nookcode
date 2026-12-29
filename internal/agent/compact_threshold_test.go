package agent

import (
	"testing"

	"nook/internal/llm"
)

func TestCompactThresholdBudget(t *testing.T) {
	for _, tc := range []struct {
		threshold float64
		want      int
	}{
		{0, 7000},
		{0.5, 5000},
		{0.85, 8500},
		{-0.5, 7000}, // invalid programmatic value falls back safely
		{1.2, 7000},
	} {
		c := &Config{ContextLimit: 10000, CompactThreshold: tc.threshold}
		if got := c.contextBudget(); got != tc.want {
			t.Errorf("contextBudget(threshold=%v) = %d, want %d", tc.threshold, got, tc.want)
		}
	}

	low := &Config{ContextLimit: 10000, CompactThreshold: 0.4, LastPromptTokens: 4500, System: "sys"}
	if !low.needsCompact([]llm.Message{{Role: "user", Content: "hi"}}) {
		t.Fatal("expected needsCompact=true with threshold 0.4 at 4500 tokens")
	}
	def := &Config{ContextLimit: 10000, LastPromptTokens: 4500, System: "sys"}
	if def.needsCompact([]llm.Message{{Role: "user", Content: "hi"}}) {
		t.Fatal("expected needsCompact=false with default threshold at 4500 tokens")
	}
}
