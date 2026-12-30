package llm

import "context"

type generationOverrideKey struct{}

type generationOverride struct {
	maxTokens int
	effort    string
}

// WithGenerationOverrides returns a context that overrides MaxTokens and Effort
// on Stream requests made with the receiver Client while keeping the Client's
// own trace chain (previousTrace / SettingsHash continuity) and HTTP transport.
// Zero maxTokens / empty effort inherit the nearest parent override. Without
// a parent, generationFor falls back to the corresponding Client field.
func WithGenerationOverrides(ctx context.Context, maxTokens int, effort string) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	override := generationOverride{maxTokens: maxTokens, effort: effort}
	if parent, ok := ctx.Value(generationOverrideKey{}).(generationOverride); ok {
		if override.maxTokens == 0 {
			override.maxTokens = parent.maxTokens
		}
		if override.effort == "" {
			override.effort = parent.effort
		}
	}
	return context.WithValue(ctx, generationOverrideKey{}, override)
}

func (c *Client) generationFor(ctx context.Context) (maxTokens int, effort string) {
	maxTokens, effort = c.MaxTokens, c.Effort
	if ctx != nil {
		if ov, ok := ctx.Value(generationOverrideKey{}).(generationOverride); ok {
			if ov.maxTokens > 0 {
				maxTokens = ov.maxTokens
			}
			if ov.effort != "" {
				effort = ov.effort
			}
		}
	}
	return maxTokens, effort
}
