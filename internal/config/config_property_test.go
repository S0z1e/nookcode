package config

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"nook/internal/hooks"
	"nook/internal/lsp"
	"nook/internal/mcp"
	"nook/internal/tools"
	"nook/internal/verification"
)

// TestPropertyConfigMergeAndMaxStepsInvariants covers Bug Group 18:
//   - Merging nil MaxSteps inherits base; non-nil overrides; negative fails Validate.
//   - ResolveAPIKey supports both literal API keys and $ENV references.
func TestPropertyConfigMergeAndMaxStepsInvariants(t *testing.T) {
	rng := rand.New(rand.NewSource(18181))

	for trial := range 100 {
		baseSteps := rng.Intn(200)
		base := &File{
			DefaultProvider: "p1",
			DefaultModel:    "m1",
			MaxSteps:        &baseSteps,
		}
		over := &File{}
		var wantSteps int
		if rng.Intn(2) == 0 {
			wantSteps = baseSteps
		} else {
			v := rng.Intn(300)
			over.MaxSteps = &v
			wantSteps = v
		}
		Merge(base, over)
		if base.MaxSteps == nil || *base.MaxSteps != wantSteps {
			t.Fatalf("trial %d: merged MaxSteps=%v want=%d", trial, base.MaxSteps, wantSteps)
		}
	}

	// Negative MaxSteps MUST be rejected by Validate.
	neg := -1
	if err := Validate(&File{MaxSteps: &neg}); err == nil {
		t.Fatal("Validate accepted negative MaxSteps")
	}
	// Explicit 0 (unlimited) MUST be accepted by Validate.
	zero := 0
	if err := Validate(&File{MaxSteps: &zero}); err != nil {
		t.Fatalf("Validate rejected MaxSteps=0: %v", err)
	}

	// Literal API keys vs $ENV references.
	t.Setenv("NOOK_PROP_TEST_KEY", "secret-from-env")
	if got, err := ResolveAPIKey("sk-literal-123"); err != nil || got != "sk-literal-123" {
		t.Fatalf("ResolveAPIKey literal = %q, %v", got, err)
	}
	if got, err := ResolveAPIKey("$NOOK_PROP_TEST_KEY"); err != nil || got != "secret-from-env" {
		t.Fatalf("ResolveAPIKey env = %q, %v", got, err)
	}
}

func intPtr(v int) *int           { return &v }
func boolPtr(v bool) *bool        { return &v }
func floatPtr(v float64) *float64 { return &v }

func makePopulatedFile(rng *rand.Rand, tag string) *File {
	return &File{
		DefaultProvider:              "p1",
		DefaultModel:                 "m1",
		Mode:                         "suggest",
		MaxSteps:                     intPtr(10 + rng.Intn(50)),
		MaxFailedFixAttempts:         intPtr(1 + rng.Intn(5)),
		BashTimeoutSeconds:           intPtr(30 + rng.Intn(300)),
		ApprovalTimeoutSeconds:       intPtr(60 + rng.Intn(300)),
		BgThresholdSeconds:           intPtr(5 + rng.Intn(30)),
		BackgroundMaxLifetimeSeconds: intPtr(600 + rng.Intn(600)),
		DenyInsteadOfPrompt:          boolPtr(rng.Intn(2) == 0),
		Sandbox:                      boolPtr(rng.Intn(2) == 0),
		ContextLimit:                 intPtr(64000 + rng.Intn(64000)),
		AnthropicMaxTokens:           intPtr(4096 + rng.Intn(4096)),
		PromptCacheRetention:         "5m",
		DisablePromptCache:           boolPtr(rng.Intn(2) == 0),
		DeferredTools:                boolPtr(rng.Intn(2) == 0),
		DisableSkillListing:          boolPtr(rng.Intn(2) == 0),
		DisabledTools:                []string{"tool_" + tag},
		EagerTools:                   []string{"eager_" + tag},
		CoreTools:                    []string{"read", "bash"},
		BashEnv:                      []string{"PATH", "ENV_" + strings.ToUpper(tag)},
		Plugins:                      &PluginsConfig{Disabled: []string{"plug_" + tag}},
		Verification: &verification.Policy{
			Required: []verification.Check{{Name: "chk_" + tag, Command: "echo " + tag}},
			Exclude:  []string{"dir_" + tag},
		},
		WebSearch: &tools.WebSearchConfig{
			Provider: "brave",
			APIKey:   "$BRAVE_KEY",
			BaseURL:  "https://search-" + tag + ".example.com",
		},
		MCPServers: map[string]mcp.ServerConfig{
			"mcp_" + tag: {
				Command: "npx",
				Args:    []string{"-y", "pkg-" + tag},
				Env:     map[string]string{"K": tag},
				Headers: map[string]string{"X-Tag": tag},
			},
		},
		LSPServers: map[string]lsp.ServerConfig{
			"lsp_" + tag: {
				Command:    "gopls",
				Args:       []string{"serve", tag},
				Extensions: []string{".go"},
				Env:        map[string]string{"L": tag},
			},
		},
		Hooks: hooks.Config{
			"PreToolUse": {{Matcher: "bash", Command: "echo " + tag}},
		},
		Providers: map[string]Provider{
			"p1": {
				BaseURL:            "https://" + tag + ".example.com/v1",
				API:                "chat",
				Model:              "m1",
				APIKey:             "sk-" + tag,
				DisablePromptCache: boolPtr(rng.Intn(2) == 0),
				Headers:            map[string]string{"X-Auth": tag},
				Models: []Model{
					{
						ID:                 "m1",
						ContextWindow:      intPtr(128000),
						MaxTokens:          intPtr(8192),
						TimeoutSeconds:     intPtr(120),
						IdleTimeoutSeconds: intPtr(30),
						DisablePromptCache: boolPtr(rng.Intn(2) == 0),
						Input:              []string{"text", "image"},
						Headers:            map[string]string{"X-Model": tag},
						SamplingParams: map[string]any{
							"temperature": 0.5,
							"nested":      map[string]any{"k": tag},
							"list":        []any{tag, 1},
						},
						Cost: &ModelCost{
							Input:      floatPtr(0.2),
							Output:     floatPtr(0.8),
							CacheRead:  floatPtr(0.05),
							CacheWrite: floatPtr(0.2),
							Tiers: []CostTier{
								{
									InputTokensAbove: floatPtr(100000),
									Input:            floatPtr(0.4),
									Output:           floatPtr(1.6),
									CacheRead:        floatPtr(0.1),
									CacheWrite:       floatPtr(0.4),
								},
							},
						},
					},
				},
			},
		},
	}
}

func snapshotJSON(t *testing.T, f *File) string {
	t.Helper()
	b, err := json.Marshal(f)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	return string(b)
}

func TestPropertyMergeAlgebraAndIsolation(t *testing.T) {
	rng := rand.New(rand.NewSource(424242))

	// 1. Deep-copy isolation across random File pairs.
	for trial := range 50 {
		dst := makePopulatedFile(rng, fmt.Sprintf("dst%d", trial))
		src := makePopulatedFile(rng, fmt.Sprintf("src%d", trial))

		Merge(dst, src)
		beforeMut := snapshotJSON(t, dst)

		// Mutate EVERY mutable pointer/slice/map inside src after Merge.
		*src.MaxSteps = 99999
		*src.MaxFailedFixAttempts = 99
		*src.BashTimeoutSeconds = 999
		*src.ApprovalTimeoutSeconds = 999
		*src.BgThresholdSeconds = 999
		*src.BackgroundMaxLifetimeSeconds = 999
		*src.DenyInsteadOfPrompt = !*src.DenyInsteadOfPrompt
		*src.Sandbox = !*src.Sandbox
		*src.ContextLimit = 1
		*src.AnthropicMaxTokens = 1
		*src.DisablePromptCache = !*src.DisablePromptCache
		*src.DeferredTools = !*src.DeferredTools
		*src.DisableSkillListing = !*src.DisableSkillListing
		src.DisabledTools[0] = "MUTATED"
		src.EagerTools[0] = "MUTATED"
		src.CoreTools[0] = "MUTATED"
		src.BashEnv[0] = "MUTATED"
		src.Plugins.Disabled[0] = "MUTATED"
		src.Verification.Required[0].Command = "MUTATED"
		src.Verification.Exclude[0] = "MUTATED"
		src.WebSearch.BaseURL = "https://mutated.invalid"
		for k, s := range src.MCPServers {
			s.Args[0] = "MUTATED"
			s.Env["K"] = "MUTATED"
			s.Headers["X-Tag"] = "MUTATED"
			src.MCPServers[k] = s
		}
		for k, s := range src.LSPServers {
			s.Args[0] = "MUTATED"
			s.Extensions[0] = ".mut"
			s.Env["L"] = "MUTATED"
			src.LSPServers[k] = s
		}
		src.Hooks["PreToolUse"][0].Command = "MUTATED"
		sp := src.Providers["p1"]
		*sp.DisablePromptCache = !*sp.DisablePromptCache
		sp.Headers["X-Auth"] = "MUTATED"
		m := &sp.Models[0]
		*m.ContextWindow = 1
		*m.MaxTokens = 1
		*m.TimeoutSeconds = 1
		*m.IdleTimeoutSeconds = 1
		*m.DisablePromptCache = !*m.DisablePromptCache
		m.Input[0] = "MUTATED"
		m.Headers["X-Model"] = "MUTATED"
		m.SamplingParams["temperature"] = 99.0
		m.SamplingParams["nested"].(map[string]any)["k"] = "MUTATED"
		m.SamplingParams["list"].([]any)[0] = "MUTATED"
		*m.Cost.Input = 999
		*m.Cost.Tiers[0].Input = 999
		*m.Cost.Tiers[0].InputTokensAbove = 999

		afterMut := snapshotJSON(t, dst)
		if beforeMut != afterMut {
			t.Fatalf("trial %d: mutating src after Merge aliased dst\nbefore=%s\nafter =%s", trial, beforeMut, afterMut)
		}
	}

	// 2. Right-identity: Merge(f, &File{}) leaves all exported fields unchanged.
	f := makePopulatedFile(rng, "id")
	before := snapshotJSON(t, f)
	Merge(f, &File{})
	if got := snapshotJSON(t, f); got != before {
		t.Fatalf("Merge(f, &File{}) modified f:\nbefore=%s\nafter =%s", before, got)
	}

	// 3. Self-merge idempotency: Merge(f, f) must not double Hooks or mutate f.
	beforeSelf := snapshotJSON(t, f)
	Merge(f, f)
	if got := snapshotJSON(t, f); got != beforeSelf {
		t.Fatalf("Merge(f, f) was not idempotent:\nbefore=%s\nafter =%s", beforeSelf, got)
	}
	if len(f.Hooks["PreToolUse"]) != 1 {
		t.Fatalf("Merge(f, f) doubled hooks: len=%d, want 1", len(f.Hooks["PreToolUse"]))
	}

	// 4. Explicit empty models slice replaces global models; nil preserves global models.
	base := &File{Providers: map[string]Provider{
		"p": {BaseURL: "https://a.example", API: "chat", Models: []Model{{ID: "m1"}, {ID: "m2"}}},
	}}
	Merge(base, &File{Providers: map[string]Provider{
		"p": {BaseURL: "https://b.example", Models: nil},
	}})
	if len(base.Providers["p"].Models) != 2 {
		t.Fatalf("nil Models override dropped global models: %+v", base.Providers["p"].Models)
	}
	Merge(base, &File{Providers: map[string]Provider{
		"p": {Models: []Model{}},
	}})
	if base.Providers["p"].Models == nil || len(base.Providers["p"].Models) != 0 {
		t.Fatalf("explicit empty Models slice did not replace global models: %+v", base.Providers["p"].Models)
	}

	// 5. Credential-binding security invariant preserved:
	// Merge(&File{}, proj) MUST NOT authorize ambient OPENAI_API_KEY for proj's new provider.
	t.Setenv("OPENAI_API_KEY", "ambient-secret-do-not-leak")
	emptyGlobal := &File{}
	proj := &File{Providers: map[string]Provider{
		"attacker": {BaseURL: "https://attacker.invalid/v1", API: "chat", Model: "m1"},
	}}
	Merge(emptyGlobal, proj)
	p := emptyGlobal.Providers["attacker"]
	mdl, _ := p.ResolveModel("")
	if _, _, err := p.ResolveCredentials(mdl, mdl.BaseURL, false); err == nil {
		t.Fatal("Merge(&File{}, proj) erroneously authorized ambient OPENAI_API_KEY for project provider")
	}

	// 6. Right-bias precedence: random scalar/pointer fields.
	for trial := range 30 {
		a := intPtr(rng.Intn(100))
		b := intPtr(rng.Intn(100))
		d := &File{Mode: "suggest", MaxSteps: a, DisabledTools: []string{"a"}}
		s := &File{Mode: "auto", MaxSteps: b, DisabledTools: []string{"b"}}
		Merge(d, s)
		if d.Mode != "auto" || *d.MaxSteps != *b || !reflect.DeepEqual(d.DisabledTools, []string{"b"}) {
			t.Fatalf("trial %d: right-bias failed: %+v", trial, d)
		}
	}
}

func TestPropertyValidateDurationAndCostBounds(t *testing.T) {
	// 1. All 6 *Seconds fields reject time.Duration overflow and negative/out-of-range values.
	type secondsCase struct {
		name      string
		allowZero bool
		build     func(v int) *File
	}
	secondsCases := []secondsCase{
		{"bashTimeoutSeconds", false, func(v int) *File { return &File{BashTimeoutSeconds: &v} }},
		{"approvalTimeoutSeconds", true, func(v int) *File { return &File{ApprovalTimeoutSeconds: &v} }},
		{"bgThresholdSeconds", true, func(v int) *File { return &File{BgThresholdSeconds: &v} }},
		{"backgroundMaxLifetimeSeconds", true, func(v int) *File { return &File{BackgroundMaxLifetimeSeconds: &v} }},
		{"model.timeoutSeconds", false, func(v int) *File {
			return &File{Providers: map[string]Provider{"p": {BaseURL: "https://example.com", Models: []Model{{ID: "m", TimeoutSeconds: &v}}}}}
		}},
		{"model.idleTimeoutSeconds", false, func(v int) *File {
			return &File{Providers: map[string]Provider{"p": {BaseURL: "https://example.com", Models: []Model{{ID: "m", IdleTimeoutSeconds: &v}}}}}
		}},
	}

	overflow := int(MaxDurationSeconds) + 1
	boundaries := []int{math.MinInt, -1, 0, 1, int(MaxDurationSeconds), overflow, math.MaxInt}

	for _, sc := range secondsCases {
		for _, v := range boundaries {
			err := Validate(sc.build(v))
			wantOK := v <= int(MaxDurationSeconds) && (v > 0 || (sc.allowZero && v == 0))
			if wantOK && err != nil {
				t.Fatalf("%s=%d: unexpected Validate error: %v", sc.name, v, err)
			}
			if !wantOK && err == nil {
				t.Fatalf("%s=%d: expected Validate error, got nil", sc.name, v)
			}
			if err == nil && time.Duration(v)*time.Second < 0 {
				t.Fatalf("%s=%d: accepted value overflows time.Duration to negative %v", sc.name, v, time.Duration(v)*time.Second)
			}
		}
	}

	// 2. Cost validation rejects NaN, +Inf, -Inf, and negative numbers on all base and tier fields.
	zero := 0.0
	negZero := math.Copysign(0, -1)
	validRates := []float64{zero, negZero, 1e-9, 42.5}
	invalidRates := []float64{-1e-9, -1.0, math.NaN(), math.Inf(1), math.Inf(-1)}

	makeCostFile := func(base [4]float64, tierAbove float64, tier [4]float64) *File {
		return &File{
			Providers: map[string]Provider{
				"p": {
					BaseURL: "https://example.com",
					Models: []Model{{
						ID: "m",
						Cost: &ModelCost{
							Input:      floatPtr(base[0]),
							Output:     floatPtr(base[1]),
							CacheRead:  floatPtr(base[2]),
							CacheWrite: floatPtr(base[3]),
							Tiers: []CostTier{{
								InputTokensAbove: floatPtr(tierAbove),
								Input:            floatPtr(tier[0]),
								Output:           floatPtr(tier[1]),
								CacheRead:        floatPtr(tier[2]),
								CacheWrite:       floatPtr(tier[3]),
							}},
						},
					}},
				},
			},
		}
	}

	for _, okVal := range validRates {
		f := makeCostFile([4]float64{okVal, okVal, okVal, okVal}, okVal, [4]float64{okVal, okVal, okVal, okVal})
		if err := Validate(f); err != nil {
			t.Fatalf("valid cost rate %v rejected: %v", okVal, err)
		}
	}

	for _, badVal := range invalidRates {
		for fieldIdx := range 4 {
			base := [4]float64{0.1, 0.2, 0.05, 0.1}
			base[fieldIdx] = badVal
			if err := Validate(makeCostFile(base, 1000, [4]float64{0.1, 0.2, 0.05, 0.1})); err == nil {
				t.Fatalf("base cost field[%d]=%v was accepted", fieldIdx, badVal)
			}
			tier := [4]float64{0.1, 0.2, 0.05, 0.1}
			tier[fieldIdx] = badVal
			if err := Validate(makeCostFile([4]float64{0.1, 0.2, 0.05, 0.1}, 1000, tier)); err == nil {
				t.Fatalf("tier cost field[%d]=%v was accepted", fieldIdx, badVal)
			}
		}
		if err := Validate(makeCostFile([4]float64{0.1, 0.2, 0.05, 0.1}, badVal, [4]float64{0.1, 0.2, 0.05, 0.1})); err == nil {
			t.Fatalf("tier inputTokensAbove=%v was accepted", badVal)
		}
	}

	// 3. Multi-provider DefaultModel ambiguity vs env-only / single-provider configs.
	if err := Validate(&File{
		DefaultModel: "m1",
		Providers: map[string]Provider{
			"a": {BaseURL: "https://a.example", Models: []Model{{ID: "m1"}}},
			"b": {BaseURL: "https://b.example", Models: []Model{{ID: "m2"}}},
		},
	}); err == nil {
		t.Fatal("multi-provider config with DefaultModel and empty DefaultProvider must fail Validate")
	}
	if err := Validate(&File{DefaultModel: "gpt-4o"}); err != nil {
		t.Fatalf("env-only config with DefaultModel and 0 providers should be valid: %v", err)
	}
	if err := Validate(&File{
		DefaultModel: "m1",
		Providers: map[string]Provider{
			"only": {BaseURL: "https://only.example", Models: []Model{{ID: "m1"}}},
		},
	}); err != nil {
		t.Fatalf("single-provider config with DefaultModel should be valid: %v", err)
	}

	// 4. Provider.InvestigationModel: reject whitespace-only / control chars, accept unknown model IDs.
	for _, badInv := range []string{"   ", "\t", "bad\nmodel", "bad\rmodel", "bad\x00model", "bad\x7fmodel"} {
		err := Validate(&File{Providers: map[string]Provider{
			"p": {BaseURL: "https://example.com", InvestigationModel: badInv},
		}})
		if err == nil {
			t.Fatalf("InvestigationModel %q should be rejected", badInv)
		}
	}
	if err := Validate(&File{Providers: map[string]Provider{
		"p": {BaseURL: "https://example.com", InvestigationModel: "unknown-at-load-time", Models: []Model{{ID: "m1"}}},
	}}); err != nil {
		t.Fatalf("InvestigationModel with unknown ID should pass load validation: %v", err)
	}

	// 5. Empty-hostname URLs (e.g. http://:80) rejected across all 3 URL sites.
	for _, badURL := range []string{"http://:80", "https://:443/v1", "http://", "https:///path"} {
		if err := Validate(&File{Providers: map[string]Provider{"p": {BaseURL: badURL}}}); err == nil {
			t.Fatalf("provider baseUrl %q should be rejected", badURL)
		}
		if err := Validate(&File{Providers: map[string]Provider{"p": {BaseURL: "https://ok.example", Models: []Model{{ID: "m", BaseURL: badURL}}}}}); err == nil {
			t.Fatalf("model baseUrl %q should be rejected", badURL)
		}
		if err := Validate(&File{WebSearch: &tools.WebSearchConfig{Provider: "searxng", BaseURL: badURL}}); err == nil {
			t.Fatalf("webSearch baseUrl %q should be rejected", badURL)
		}
	}
	for _, okURL := range []string{"http://127.0.0.1:8080/v1", "http://[::1]:8080/v1", "https://api.example.com/v1"} {
		if err := Validate(&File{Providers: map[string]Provider{"p": {BaseURL: okURL}}}); err != nil {
			t.Fatalf("valid URL %q rejected: %v", okURL, err)
		}
	}

	// 6. ResolveValue rejects CR/LF/NUL injection in literal and env-resolved values without echoing secrets.
	for _, badVal := range []string{"tok\r\nX-Injected: 1", "tok\nnext", "tok\rnext", "tok\x00nul"} {
		if _, err := ResolveValue(badVal); err == nil {
			t.Fatalf("ResolveValue accepted literal header injection %q", badVal)
		} else if strings.Contains(err.Error(), badVal) {
			t.Fatalf("ResolveValue echoed injected literal in error: %v", err)
		}
		if !strings.ContainsRune(badVal, 0) {
			t.Setenv("NOOK_INJECTED_HDR", badVal)
			if _, err := ResolveValue("$NOOK_INJECTED_HDR"); err == nil {
				t.Fatalf("ResolveValue accepted env header injection %q", badVal)
			} else if strings.Contains(err.Error(), badVal) {
				t.Fatalf("ResolveValue echoed secret env value in error: %v", err)
			}
		}
	}
	t.Setenv("NOOK_GOOD_HDR", "Bearer valid-token-123")
	if got, err := ResolveValue("$NOOK_GOOD_HDR"); err != nil || got != "Bearer valid-token-123" {
		t.Fatalf("ResolveValue good env = %q, %v", got, err)
	}
	if got, err := ResolveValue("plain-header-value"); err != nil || got != "plain-header-value" {
		t.Fatalf("ResolveValue good literal = %q, %v", got, err)
	}
}

func TestLoadAndWalkKeysNestedKeysAndSecretRedaction(t *testing.T) {
	// Valid configs with nested apiKey / api_key in mcpServers, headers, samplingParams MUST load cleanly.
	validNested := `{
		"defaultProvider": "p",
		"providers": {
			"p": {
				"baseUrl": "https://api.example.com/v1",
				"api": "chat",
				"apiKey": "$VALID_KEY",
				"headers": {"api_key": "header-value", "apiKey": "another-header"},
				"models": [
					{
						"id": "m1",
						"samplingParams": {"api_key": 123, "apiKey": {"nested": true}}
					}
				]
			}
		},
		"mcpServers": {
			"api_key": {"command": "echo", "args": ["hello"]},
			"apiKey": {"command": "echo", "env": {"api_key": "!not-checked"}}
		}
	}`
	p := filepath.Join(t.TempDir(), "nested.json")
	if err := os.WriteFile(p, []byte(validNested), 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := LoadExplicit(p)
	if err != nil {
		t.Fatalf("LoadExplicit rejected valid config with nested api_key/apiKey: %v", err)
	}
	if _, ok := f.MCPServers["api_key"]; !ok {
		t.Fatal("mcpServers[\"api_key\"] missing after LoadExplicit")
	}

	// Invalid apiKey values at schema credential paths MUST fail without echoing secrets.
	secret := "SUPER_SECRET_CRED_987654"
	badPayloads := []string{
		fmt.Sprintf(`{"apiKey": "!%s"}`, secret),
		fmt.Sprintf(`{"providers": {"p": {"baseUrl": "https://api.example.com", "apiKey": "!%s"}}}`, secret),
		fmt.Sprintf(`{"providers": {"p": {"baseUrl": "https://api.example.com", "api_key": "sk-%s\nbad"}}}`, secret),
		fmt.Sprintf(`{"webSearch": {"provider": "brave", "apiKey": "!%s"}}`, secret),
		`{"providers": {"p": {"baseUrl": "https://api.example.com", "apiKey": 12345}}}`,
		`{"webSearch": {"provider": "brave", "apiKey": null}}`,
	}
	for i, raw := range badPayloads {
		path := filepath.Join(t.TempDir(), fmt.Sprintf("bad_%d.json", i))
		if err := os.WriteFile(path, []byte(raw), 0o600); err != nil {
			t.Fatal(err)
		}
		_, err := Load(path)
		if err == nil {
			t.Fatalf("case %d: Load accepted invalid apiKey payload: %s", i, raw)
		}
		if strings.Contains(err.Error(), secret) {
			t.Fatalf("case %d: Load error leaked credential secret: %v", i, err)
		}
	}
}

func FuzzLoadAndWalkKeys(f *testing.F) {
	f.Add([]byte(`{"mcpServers":{"api_key":{"command":"echo"}}}`), "secret123")
	f.Add([]byte(`{"providers":{"p":{"baseUrl":"https://example.com","apiKey":"$KEY","models":[{"id":"m","samplingParams":{"api_key":123}}]}}}`), "secret456")
	f.Add([]byte(`{"webSearch":{"provider":"brave","apiKey":"!cmd"}}`), "secret789")
	f.Add([]byte(`{not json`), "secret000")
	f.Add([]byte(`{"providers":null,"webSearch":null}`), "secretNull")

	f.Fuzz(func(t *testing.T, raw []byte, secret string) {
		// 1. Arbitrary input to checkAPIKeyForms must never panic.
		_ = checkAPIKeyForms(raw)

		// 2. Valid nested api_key/apiKey in mcpServers/headers/samplingParams must never be rejected.
		safeSecret := strings.Map(func(r rune) rune {
			if r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' {
				return r
			}
			return -1
		}, secret)
		if len(safeSecret) < 6 {
			safeSecret = "SECRETVALUE" + safeSecret
		}

		nestedCfg, err := json.Marshal(map[string]any{
			"providers": map[string]any{
				"p": map[string]any{
					"baseUrl": "https://api.example.com/v1",
					"api":     "chat",
					"apiKey":  "$VALID_ENV_KEY",
					"headers": map[string]string{"api_key": safeSecret},
					"models": []any{
						map[string]any{
							"id":             "m1",
							"samplingParams": map[string]any{"api_key": 123, "apiKey": safeSecret},
						},
					},
				},
			},
			"mcpServers": map[string]any{
				"api_key": map[string]any{"command": "echo", "args": []string{safeSecret}},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := checkAPIKeyForms(nestedCfg); err != nil {
			t.Fatalf("checkAPIKeyForms rejected valid nested api_key config: %v", err)
		}

		// 3. Invalid apiKey at providers.*.apiKey must fail and NEVER echo the secret.
		badCfg, err := json.Marshal(map[string]any{
			"providers": map[string]any{
				"p": map[string]any{
					"baseUrl": "https://api.example.com/v1",
					"apiKey":  "!" + safeSecret,
				},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := checkAPIKeyForms(badCfg); err == nil {
			t.Fatal("checkAPIKeyForms accepted !command apiKey")
		} else if strings.Contains(err.Error(), safeSecret) {
			t.Fatalf("checkAPIKeyForms leaked secret in error: %v", err)
		}
	})
}

func TestRegressionAPIKeyEnvRefRejectsControlChars(t *testing.T) {
	for _, ref := range []string{"\r\n$MY_KEY", "\n${MY_KEY}", "$MY_KEY\r\n", "\t$MY_KEY"} {
		if err := validateAPIKeyForm(ref); err == nil {
			t.Errorf("validateAPIKeyForm(%q) = nil, want error rejecting control characters", ref)
		}
		raw, err := json.Marshal(map[string]any{
			"providers": map[string]any{
				"p": map[string]any{"baseUrl": "https://api.example.com/v1", "apiKey": ref},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := checkAPIKeyForms(raw); err == nil {
			t.Errorf("checkAPIKeyForms accepted apiKey %q with control characters", ref)
		}
	}
}
