package llm

import (
	"context"
	"testing"
)

func TestGenerationOverridesCompactKeepsMaxTokensWithSessionEffort(t *testing.T) {
	client := &Client{MaxTokens: 777, Effort: "low"}
	compactCtx := WithGenerationOverrides(context.Background(), 1234, "medium")
	requestCtx := WithGenerationOverrides(compactCtx, 0, "high")
	maxTokens, effort := client.generationFor(requestCtx)
	if maxTokens != 1234 || effort != "high" {
		t.Fatalf("nested generation overrides = (%d, %q), want compact max tokens 1234 and session effort high", maxTokens, effort)
	}

	inheritedCtx := WithGenerationOverrides(requestCtx, 0, "")
	maxTokens, effort = client.generationFor(inheritedCtx)
	if maxTokens != 1234 || effort != "high" {
		t.Fatalf("unset nested fields = (%d, %q), want inherited (1234, high)", maxTokens, effort)
	}

	replacementCtx := WithGenerationOverrides(compactCtx, 456, "")
	maxTokens, effort = client.generationFor(replacementCtx)
	if maxTokens != 456 || effort != "medium" {
		t.Fatalf("explicit max tokens with unset effort = (%d, %q), want (456, medium)", maxTokens, effort)
	}
}
