package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeVideoAPIConfig(t *testing.T, dir, raw string) string {
	t.Helper()
	path := filepath.Join(dir, "config.json")
	if err := os.WriteFile(path, []byte(raw), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestConfigVideoInputRequiresChatAPI(t *testing.T) {
	t.Run("accepted", func(t *testing.T) {
		for _, raw := range []string{
			`{"providers":{"p":{"baseUrl":"https://example.com/v1","api":"chat","models":[{"id":"m","input":["text","video"]}]}}}`,
			`{"providers":{"p":{"baseUrl":"https://example.com/v1","api":"openai-completions","models":[{"id":"m","input":["video"]}]}}}`,
			`{"providers":{"p":{"baseUrl":"https://example.com/v1","api":"chat","models":[{"id":"m","api":"openai-completions","input":["video"]}]}}}`,
			`{"providers":{"p":{"baseUrl":"https://example.com/v1","api":"chat","models":[{"id":"m","api":"chat","input":["video"]}]}}}`,
		} {
			path := writeVideoAPIConfig(t, t.TempDir(), raw)
			if _, err := LoadExplicit(path); err != nil {
				t.Fatalf("LoadExplicit rejected valid chat video config %s: %v", raw, err)
			}
		}
	})

	t.Run("rejected", func(t *testing.T) {
		for _, tc := range []struct{ name, raw, wantAPI string }{
			{"model responses", `{"providers":{"p":{"baseUrl":"https://example.com/v1","api":"chat","models":[{"id":"vid-m","api":"responses","input":["text","video"]}]}}}`, "responses"},
			{"model anthropic", `{"providers":{"p":{"baseUrl":"https://example.com/v1","api":"chat","models":[{"id":"vid-m","api":"anthropic","input":["video"]}]}}}`, "anthropic"},
			{"model anthropic alias", `{"providers":{"p":{"baseUrl":"https://example.com/v1","api":"chat","models":[{"id":"vid-m","api":"anthropic-messages","input":["video"]}]}}}`, "anthropic"},
			{"model gemini", `{"providers":{"p":{"baseUrl":"https://example.com/v1","api":"chat","models":[{"id":"vid-m","api":"gemini","input":["video"]}]}}}`, "gemini"},
			{"inherited provider api", `{"providers":{"p":{"baseUrl":"https://example.com/v1","api":"responses","models":[{"id":"vid-m","input":["text","video"]}]}}}`, "responses"},
			{"inherited anthropic alias", `{"providers":{"p":{"baseUrl":"https://example.com/v1","api":"anthropic-messages","models":[{"id":"vid-m","input":["video"]}]}}}`, "anthropic"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				path := writeVideoAPIConfig(t, t.TempDir(), tc.raw)
				_, err := LoadExplicit(path)
				if err == nil {
					t.Fatalf("LoadExplicit accepted video input for non-chat api (%s)", tc.wantAPI)
				}
				for _, want := range []string{"vid-m", tc.wantAPI, "chat", "video"} {
					if !strings.Contains(err.Error(), want) {
						t.Fatalf("error %q missing %q", err, want)
					}
				}
			})
		}
	})

	t.Run("merged project override rejected at load", func(t *testing.T) {
		home := t.TempDir()
		t.Setenv("HOME", home)
		t.Setenv("USERPROFILE", home)
		globalDir := filepath.Join(home, ".nook")
		if err := os.MkdirAll(globalDir, 0o700); err != nil {
			t.Fatal(err)
		}
		global := `{"defaultProvider":"p","defaultModel":"vid-m","providers":{"p":{"baseUrl":"https://example.com/v1","api":"chat","apiKey":"k","models":[{"id":"vid-m","input":["text","video"]}]}}}`
		if err := os.WriteFile(filepath.Join(globalDir, "config.json"), []byte(global), 0o600); err != nil {
			t.Fatal(err)
		}
		root := t.TempDir()
		if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(`{"providers":{"p":{"api":"anthropic"}}}`), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := LoadForTrust(root, true); err == nil || !strings.Contains(err.Error(), "video") || !strings.Contains(err.Error(), "chat") {
			t.Fatalf("LoadForTrust merged non-chat override err = %v, want video api validation error", err)
		}
	})
}
