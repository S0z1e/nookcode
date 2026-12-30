package app

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"nook/internal/agent"
	"nook/internal/config"
	"nook/internal/llm"
)

func newSessionEffortTestApp() *App {
	provider := config.Provider{
		API:     "chat",
		APIKey:  "test",
		BaseURL: "https://example.com",
		Models: []config.Model{
			{ID: "reasoning", Reasoning: true, Effort: "low", Efforts: []string{"low", "medium", "high"}},
			{ID: "restricted", Reasoning: true, Effort: "low", Efforts: []string{"low"}},
			{ID: "legacy"},
		},
	}
	return &App{
		Cfg:      &agent.Config{Client: &llm.Client{API: "chat", Model: "reasoning", Effort: "low"}},
		Config:   &config.File{DefaultProvider: "mock", Providers: map[string]config.Provider{"mock": provider}},
		Model:    provider.Models[0],
		Provider: "mock",
	}
}

func TestSessionEffortValidationAndDefault(t *testing.T) {
	a := newSessionEffortTestApp()
	effective, err := a.SetSessionEffort("high")
	if err != nil || effective != "high" {
		t.Fatalf("SetSessionEffort(high) = %q, %v; want high", effective, err)
	}
	effort, sessionEffort, modelDefault := a.EffortState()
	if effort != "high" || sessionEffort != "high" || modelDefault != "low" {
		t.Fatalf("EffortState = %q, %q, %q; want high, high, low", effort, sessionEffort, modelDefault)
	}
	effective, err = a.SetSessionEffort("")
	if err != nil || effective != "low" {
		t.Fatalf("SetSessionEffort(empty) = %q, %v; want model default low", effective, err)
	}
	effort, sessionEffort, modelDefault = a.EffortState()
	if effort != "low" || sessionEffort != "" || modelDefault != "low" {
		t.Fatalf("EffortState after clear = %q, %q, %q; want low, empty, low", effort, sessionEffort, modelDefault)
	}
	if _, err := a.SetSessionEffort("ultra"); err == nil {
		t.Fatal("SetSessionEffort(ultra) should fail")
	}
	if _, err := a.SwitchModelWithEffort("mock", "restricted", nil); err != nil {
		t.Fatal(err)
	}
	if _, err := a.SetSessionEffort("medium"); err == nil {
		t.Fatal("an effort outside the model's explicit efforts list should fail")
	}
	if _, err := a.SwitchModelWithEffort("mock", "legacy", nil); err != nil {
		t.Fatal(err)
	}
	if _, err := a.SetSessionEffort("high"); err == nil {
		t.Fatal("a non-reasoning model should reject a non-empty effort")
	}
}

func TestModelEffortFallback(t *testing.T) {
	a := newSessionEffortTestApp()
	if _, err := a.SetSessionEffort("high"); err != nil {
		t.Fatal(err)
	}
	result, err := a.SwitchModelWithEffort("mock", "restricted", nil)
	if err != nil {
		t.Fatal(err)
	}
	if !result.EffortFallback || result.Effort != "low" || result.ModelDefaultEffort != "low" {
		t.Fatalf("restricted switch = %+v; want fallback to low", result)
	}
	if _, sessionEffort, _ := a.EffortState(); sessionEffort != "" {
		t.Fatalf("session effort after fallback = %q, want empty", sessionEffort)
	}

	if _, err := a.SwitchModelWithEffort("mock", "reasoning", nil); err != nil {
		t.Fatal(err)
	}
	if _, err := a.SetSessionEffort("high"); err != nil {
		t.Fatal(err)
	}
	result, err = a.SwitchModelWithEffort("mock", "legacy", nil)
	if err != nil {
		t.Fatal(err)
	}
	if !result.EffortFallback || result.Effort != "" || result.ModelDefaultEffort != "" || a.Cfg.Client.Effort != "" {
		t.Fatalf("legacy switch = %+v, client effort %q; want fallback to no effort", result, a.Cfg.Client.Effort)
	}

	explicit := "high"
	if _, err := a.SwitchModelWithEffort("mock", "restricted", &explicit); err == nil {
		t.Fatal("an explicitly requested unsupported effort should fail rather than fall back")
	}
	if a.Cfg.Client.Model != "legacy" {
		t.Fatalf("failed switch changed model to %q", a.Cfg.Client.Model)
	}
}

func TestSessionEffortConfigEfforts(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "nook.json")
	body := `{"providers":{"mock":{"baseUrl":"https://example.com","models":[{"id":"m","reasoning":true,"efforts":["high","low","medium","low"]}]}}}`
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	file, err := config.LoadExplicit(path)
	if err != nil {
		t.Fatal(err)
	}
	model, ok := file.Providers["mock"].ResolveModel("m")
	if !ok {
		t.Fatal("configured model did not resolve")
	}
	if want := []string{"low", "medium", "high"}; !reflect.DeepEqual(model.Efforts, want) {
		t.Fatalf("efforts = %v, want %v", model.Efforts, want)
	}

	badPath := filepath.Join(dir, "bad.json")
	badBody := `{"providers":{"mock":{"baseUrl":"https://example.com","models":[{"id":"m","efforts":["low","ultra"]}]}}}`
	if err := os.WriteFile(badPath, []byte(badBody), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := config.LoadExplicit(badPath); err == nil {
		t.Fatal("an invalid efforts entry should reject the config")
	}

	legacyPath := filepath.Join(dir, "legacy.json")
	legacyBody := `{"providers":{"mock":{"baseUrl":"https://example.com","models":[{"id":"m","effort":"High"}]}}}`
	if err := os.WriteFile(legacyPath, []byte(legacyBody), 0o644); err != nil {
		t.Fatal(err)
	}
	legacy, err := config.LoadExplicit(legacyPath)
	if err != nil {
		t.Fatalf("config without efforts must retain its old behavior: %v", err)
	}
	model, _ = legacy.Providers["mock"].ResolveModel("m")
	if model.Effort != "high" || len(model.Efforts) != 0 {
		t.Fatalf("legacy model = %+v; want effort high and no efforts list", model)
	}
}

func TestSetEffortSpecErrorMessages(t *testing.T) {
	const wantInvalid = `set_effort requires effort (low|medium|high, or "" for model default)`
	a := newSessionEffortTestApp()
	for _, bad := range []string{"ultra", "lowest"} {
		if _, err := a.SetSessionEffort(bad); err == nil || err.Error() != wantInvalid {
			t.Errorf("SetSessionEffort(%q) error = %v, want %q", bad, err, wantInvalid)
		}
	}
	if _, sessionEffort, _ := a.EffortState(); sessionEffort != "" {
		t.Fatalf("failed set_effort changed session effort to %q", sessionEffort)
	}

	if _, err := a.SwitchModelWithEffort("mock", "restricted", nil); err != nil {
		t.Fatal(err)
	}
	if _, err := a.SetSessionEffort("high"); err == nil || err.Error() != `model "restricted" does not support effort "high" (available: low)` {
		t.Errorf("restricted SetSessionEffort(high) error = %v", err)
	}

	if _, err := a.SwitchModelWithEffort("mock", "legacy", nil); err != nil {
		t.Fatal(err)
	}
	if _, err := a.SetSessionEffort("high"); err == nil || err.Error() != `model "legacy" does not support effort "high" (available: none)` {
		t.Errorf("non-reasoning SetSessionEffort(high) error = %v", err)
	}
}
