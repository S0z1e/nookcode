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
// Values <= 0 / "" leave the corresponding Client field unchanged.
func WithGenerationOverrides(ctx context.Context, maxTokens int, effort string) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, generationOverrideKey{}, generationOverride{maxTokens: maxTokens, effort: effort})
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

func (c *Client) anthropicGenerationFor(ctx context.Context) (int, string) {
	maxTokens, effort := c.generationFor(ctx)
	if maxTokens <= 0 {
		maxTokens = c.OutputTokenLimit()
	}
	return maxTokens, effort
}
