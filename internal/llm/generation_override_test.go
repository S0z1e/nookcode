package llm

import (
	"context"
	"testing"
)

func TestGenerationOverridesEmptyEffortKeepsClientDefault(t *testing.T) {
	c := &Client{MaxTokens: 2048}
	maxTokens, effort := c.generationFor(WithGenerationOverrides(context.Background(), 0, ""))
	if maxTokens != 2048 || effort != "" {
		t.Fatalf("empty overrides = (%d, %q), want (2048, \"\")", maxTokens, effort)
	}
	c.Effort = "high"
	maxTokens, effort = c.generationFor(WithGenerationOverrides(context.Background(), 500, ""))
	if maxTokens != 500 || effort != "high" {
		t.Fatalf("max-only override = (%d, %q), want (500, \"high\")", maxTokens, effort)
	}
	if _, effort = c.generationFor(WithGenerationOverrides(context.Background(), 800, "low")); effort != "low" {
		t.Fatalf("explicit effort override = %q, want low", effort)
	}
	plain := &Client{MaxTokens: 1024}
	if _, effort = plain.generationFor(WithGenerationOverrides(context.Background(), 512, "")); effort != "" {
		t.Fatalf("plain client got effort %q after empty override", effort)
	}
}
