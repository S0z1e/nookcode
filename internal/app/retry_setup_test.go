package app

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSetupMaxLLMAttemptsPlumbing(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	root := t.TempDir()
	write := func(name, body string) string {
		p := filepath.Join(t.TempDir(), name)
		if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}
	provider := `"defaultProvider":"p","providers":{"p":{"baseUrl":"https://example.test/v1","api":"chat","model":"m","apiKey":"k"}}`
	a, err := Setup(Params{Root: root, ConfigPath: write("retry.json", `{`+provider+`,"maxLLMAttempts": 1}`)})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()
	if a.Cfg.MaxLLMAttempts != 1 {
		t.Fatalf("maxLLMAttempts not plumbed: %d", a.Cfg.MaxLLMAttempts)
	}
	b, err := Setup(Params{Root: root, ConfigPath: write("retry-default.json", `{`+provider+`}`)})
	if err != nil {
		t.Fatal(err)
	}
	defer b.Store.Close()
	if b.Cfg.MaxLLMAttempts != 0 {
		t.Fatalf("default MaxLLMAttempts = %d, want 0 (agent default)", b.Cfg.MaxLLMAttempts)
	}
}
