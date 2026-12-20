package config

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

func buildLargeConfigJSON(b *testing.B) []byte {
	b.Helper()
	providers := make(map[string]any, 8)
	for p := range 8 {
		models := make([]any, 0, 15)
		for m := range 15 {
			models = append(models, map[string]any{
				"id":                 fmt.Sprintf("model-%d-%d", p, m),
				"name":               fmt.Sprintf("Model %d-%d", p, m),
				"api":                "openai-completions",
				"reasoning":          m%2 == 0,
				"effort":             "medium",
				"contextWindow":      256000,
				"maxTokens":          16384,
				"timeoutSeconds":     600,
				"idleTimeoutSeconds": 60,
				"input":              []string{"text", "image"},
				"headers": map[string]string{
					"X-Tenant": "bench-tenant",
					"X-Region": "us-east-1",
				},
				"samplingParams": map[string]any{
					"temperature": 0.7,
					"top_p":       0.95,
					"seed":        42,
				},
				"cost": map[string]any{
					"input":      0.2,
					"output":     0.8,
					"cacheRead":  0.05,
					"cacheWrite": 0.2,
					"tiers": []any{
						map[string]any{
							"inputTokensAbove": 100000,
							"input":            0.4,
							"output":           1.6,
							"cacheRead":        0.1,
							"cacheWrite":       0.4,
						},
					},
				},
			})
		}
		providers[fmt.Sprintf("provider_%d", p)] = map[string]any{
			"baseUrl":              fmt.Sprintf("https://api-%d.example.com/v1", p),
			"api":                  "openai-completions",
			"apiKey":               fmt.Sprintf("$PROVIDER_%d_API_KEY", p),
			"promptCacheRetention": "5m",
			"headers": map[string]string{
				"X-Provider": fmt.Sprintf("p-%d", p),
			},
			"models": models,
		}
	}

	mcpServers := make(map[string]any, 10)
	for i := range 10 {
		mcpServers[fmt.Sprintf("mcp_%d", i)] = map[string]any{
			"command":        "npx",
			"args":           []string{"-y", fmt.Sprintf("@example/mcp-%d", i)},
			"env":            map[string]string{"LOG_LEVEL": "info"},
			"timeoutSeconds": 30,
		}
	}

	cfg := map[string]any{
		"defaultProvider": "provider_0",
		"defaultModel":    "model-0-0",
		"mode":            "suggest",
		"providers":       providers,
		"mcpServers":      mcpServers,
		"webSearch": map[string]any{
			"provider": "brave",
			"apiKey":   "$BRAVE_API_KEY",
			"baseUrl":  "https://search.example.com/v1",
		},
		"plugins": map[string]any{
			"disabled": []string{"old_plugin", "legacy_notes"},
		},
	}

	data, err := json.Marshal(cfg)
	if err != nil {
		b.Fatal(err)
	}
	return data
}

func BenchmarkLoadLargeConfig(b *testing.B) {
	data := buildLargeConfigJSON(b)
	path := filepath.Join(b.TempDir(), "config.json")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		f, err := Load(path)
		if err != nil || len(f.Providers) != 8 {
			b.Fatalf("Load failed: err=%v providers=%d", err, len(f.Providers))
		}
	}
}

func BenchmarkCheckAPIKeyFormsLargeConfig(b *testing.B) {
	data := buildLargeConfigJSON(b)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if err := checkAPIKeyForms(data); err != nil {
			b.Fatalf("checkAPIKeyForms failed: %v", err)
		}
	}
}

func BenchmarkValidPluginName(b *testing.B) {
	names := []string{
		"todo",
		"old_notes_2",
		"long_plugin_name_with_numbers_12345",
		"BadName",
		"1abc",
		"my-plugin",
		"",
	}
	var sink bool
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		for _, name := range names {
			sink = validPluginName(name)
		}
	}
	_ = sink
}

func BenchmarkSelectedNameSingleProvider(b *testing.B) {
	f := &File{
		Providers: map[string]Provider{
			"only_provider": {
				BaseURL: "https://api.example.com/v1",
				API:     "chat",
				Model:   "m1",
			},
		},
	}
	var sink string
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		sink = f.SelectedName("")
	}
	if sink != "only_provider" {
		b.Fatalf("SelectedName = %q, want only_provider", sink)
	}
}
