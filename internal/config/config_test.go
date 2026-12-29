package config

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func write(t *testing.T, dir, name, content string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestLoadMissingFileIsEmpty(t *testing.T) {
	f, err := Load(filepath.Join(t.TempDir(), "nope.json"))
	if err != nil {
		t.Fatal(err)
	}
	if f.DefaultProvider != "" || len(f.Providers) != 0 {
		t.Fatalf("missing file should load empty, got %+v", f)
	}
}

func TestLoadProvidersAndShorthand(t *testing.T) {
	p := write(t, t.TempDir(), "c.json", `{
		"defaultProvider": "discovery",
		"providers": {
			"openconsole": {"baseUrl": "https://www.openconsole.cn/v1", "api": "chat", "model": "deepseek-v4.1-flash"},
			"discovery": {"baseUrl": "https://discovery-api.intern-ai.org.cn/v1", "api": "anthropic", "model": "Agents-A1"}
		},
		"mode": "auto"
	}`)
	f, err := Load(p)
	if err != nil {
		t.Fatal(err)
	}
	if f.DefaultProvider != "discovery" {
		t.Fatalf("defaultProvider = %q", f.DefaultProvider)
	}
	prov, ok := f.Select("")
	if !ok {
		t.Fatal("Select(\"\") should find the default provider")
	}
	if prov.Model != "Agents-A1" || prov.API != "anthropic" {
		t.Fatalf("default provider = %+v", prov)
	}
	prov, ok = f.Select("openconsole")
	if !ok || prov.Model != "deepseek-v4.1-flash" || prov.BaseURL != "https://www.openconsole.cn/v1" {
		t.Fatalf("openconsole = %+v ok=%v", prov, ok)
	}
	if _, ok := f.Select("nope"); ok {
		t.Fatal("Select(\"nope\") should fail")
	}
	if f.Mode != "auto" {
		t.Fatalf("mode = %q", f.Mode)
	}
}

func TestLoadRejectsUnknownField(t *testing.T) {
	// encoding/json matches tags case-insensitively, so "baseurl"
	// is accepted as "baseUrl"; a genuinely unknown field is not.
	p := write(t, t.TempDir(), "c.json", `{"modelName": "gpt-5"}`)
	if _, err := Load(p); err == nil {
		t.Fatal("unknown field should be rejected")
	}
}

func TestLoadAPIKeyForms(t *testing.T) {
	// apiKey belongs inside a provider, regardless of its value.
	p := write(t, t.TempDir(), "c.json", `{"apiKey": "sk-secret"}`)
	if _, err := Load(p); err == nil {
		t.Fatal("top-level apiKey should be rejected")
	}
	p2 := write(t, t.TempDir(), "c2.json", `{"providers": {"x": {"baseUrl": "https://example.com", "apiKey": "sk-secret"}}}`)
	if f, err := LoadExplicit(p2); err != nil || f.Providers["x"].APIKey != "sk-secret" {
		t.Fatalf("literal apiKey inside a provider should be accepted: %v", err)
	}
	// "!command" is not supported either.
	p3 := write(t, t.TempDir(), "c3.json", `{"providers": {"x": {"baseUrl": "https://example.com", "apiKey": "!pass show x"}}}`)
	if _, err := Load(p3); err == nil {
		t.Fatal("apiKey as !command should be rejected")
	}
	// Environment references remain supported alongside literals.
	p4 := write(t, t.TempDir(), "c4.json", `{"providers": {"x": {"baseUrl": "https://example.com", "apiKey": "$MY_API_KEY"}}}`)
	f, err := Load(p4)
	if err != nil {
		t.Fatalf("apiKey $NAME should be accepted: %v", err)
	}
	if f.Providers["x"].APIKey != "$MY_API_KEY" {
		t.Fatalf("apiKey = %q", f.Providers["x"].APIKey)
	}
	// A "$NAME" apiKey at the top level is still an unknown field.
	p5 := write(t, t.TempDir(), "c5.json", `{"apiKey": "$MY_API_KEY"}`)
	if _, err := Load(p5); err == nil {
		t.Fatal("top-level apiKey should be rejected as an unknown field")
	}
}

func TestLoadAcceptsSchema(t *testing.T) {
	p := write(t, t.TempDir(), "c.json", `{"$schema": "https://example.com/schemas/models.schema.json", "providers": {"x": {"baseUrl": "https://example.com", "api": "chat"}}}`)
	if _, err := Load(p); err != nil {
		t.Fatalf("$schema should be accepted and ignored: %v", err)
	}
}

func TestNormalizeAPI(t *testing.T) {
	cases := map[string]string{
		"": "chat", "chat": "chat", "openai-completions": "chat",
		"responses": "responses", "openai-responses": "responses",
		"anthropic": "anthropic", "anthropic-messages": "anthropic",
		"gemini": "gemini", "google-generative-ai": "gemini",
		"OPENAI-RESPONSES": "responses",
	}
	for in, want := range cases {
		got, err := NormalizeAPI(in)
		if err != nil || got != want {
			t.Fatalf("NormalizeAPI(%q) = %q, %v; want %q", in, got, err, want)
		}
	}
	for _, bad := range []string{"bedrock-converse", "soap", "openai"} {
		if _, err := NormalizeAPI(bad); err == nil {
			t.Fatalf("NormalizeAPI(%q) should fail", bad)
		}
	}
}

func TestResolveAPIKey(t *testing.T) {
	t.Setenv("MY_TEST_KEY", "sekrit")
	if got, err := ResolveAPIKey("$MY_TEST_KEY"); err != nil || got != "sekrit" {
		t.Fatalf("ResolveAPIKey $MY_TEST_KEY = %q, %v", got, err)
	}
	if got, err := ResolveAPIKey("${MY_TEST_KEY}"); err != nil || got != "sekrit" {
		t.Fatalf("ResolveAPIKey ${MY_TEST_KEY} = %q, %v", got, err)
	}
	if _, err := ResolveAPIKey("$MY_MISSING_KEY"); err == nil {
		t.Fatal("unset env var should fail")
	}
	if got, err := ResolveAPIKey("sk-literal"); err != nil || got != "sk-literal" {
		t.Fatalf("literal key should pass through unchanged: %v", err)
	}
	if _, err := ResolveAPIKey("!cmd"); err == nil {
		t.Fatal("!command should fail")
	}
	if got, err := ResolveAPIKey(""); err != nil || got != "" {
		t.Fatalf("empty ref = %q, %v", got, err)
	}
}

func TestAPIKeyErrorsDoNotEchoValues(t *testing.T) {
	for i, value := range []string{"$", "${BROKEN", "$BAD-NAME", "!secret-command", "sk-secret\ninvalid", "   "} {
		t.Run(fmt.Sprint(i), func(t *testing.T) {
			if _, err := ResolveAPIKey(value); err == nil || len(value) > 1 && strings.Contains(err.Error(), value) {
				t.Fatal("ResolveAPIKey should reject invalid values without echoing them")
			}
			raw, err := json.Marshal(map[string]any{"providers": map[string]any{"x": map[string]any{"baseUrl": "https://example.com", "apiKey": value}}})
			if err != nil {
				t.Fatal(err)
			}
			path := write(t, t.TempDir(), "config.json", string(raw))
			if _, err := LoadExplicit(path); err == nil || len(value) > 1 && strings.Contains(err.Error(), value) {
				t.Fatal("LoadExplicit should reject invalid values without echoing them")
			}
		})
	}
}

func TestModelsArrayResolve(t *testing.T) {
	p := write(t, t.TempDir(), "c.json", `{
		"defaultProvider": "discovery",
		"defaultModel": "Agents-A1",
		"providers": {
			"discovery": {
				"baseUrl": "https://discovery-api.intern-ai.org.cn/v1",
				"api": "anthropic-messages",
				"apiKey": "$DISC_KEY",
				"models": [
					{"id": "Agents-A1", "reasoning": true, "contextWindow": 1000000, "maxTokens": 16384, "input": ["text", "image"]},
					{"id": "deepseek-v4-flash-0731", "api": "openai-completions", "contextWindow": 256000}
				]
			}
		}
	}`)
	f, err := LoadExplicit(p)
	if err != nil {
		t.Fatal(err)
	}
	prov, ok := f.Select("")
	if !ok {
		t.Fatal("Select should find the default provider")
	}
	// Default model: the entry, merged over the provider.
	m, ok := prov.ResolveModel("")
	if !ok || m.ID != "Agents-A1" || m.API != "anthropic" || m.BaseURL != "https://discovery-api.intern-ai.org.cn/v1" {
		t.Fatalf("default model = %+v ok=%v", m, ok)
	}
	if m.ContextWindow == nil || *m.ContextWindow != 1000000 {
		t.Fatalf("contextWindow = %v", m.ContextWindow)
	}
	if !m.Reasoning || len(m.Input) != 2 || m.Input[1] != "image" {
		t.Fatalf("reasoning/input = %v %+v", m.Reasoning, m.Input)
	}
	// Second model overrides the api.
	m, ok = prov.ResolveModel("deepseek-v4-flash-0731")
	if !ok || m.API != "chat" || m.ContextWindow == nil || *m.ContextWindow != 256000 {
		t.Fatalf("second model = %+v ok=%v", m, ok)
	}
	// Unknown id fails when a list is declared.
	if _, ok := prov.ResolveModel("ghost"); ok {
		t.Fatal("unknown model id should fail")
	}
	// The flat model stays valid even when it is not in the list.
	prov.Model = "flat-model"
	if _, ok := prov.ResolveModel("flat-model"); !ok {
		t.Fatal("flat model should resolve")
	}
}

func TestResolveModelNoList(t *testing.T) {
	p := Provider{BaseURL: "https://example.com/v1", API: "chat", Model: "m1"}
	m, ok := p.ResolveModel("")
	if !ok || m.ID != "m1" || m.API != "chat" {
		t.Fatalf("no-list default = %+v ok=%v", m, ok)
	}
	m, ok = p.ResolveModel("anything")
	if !ok || m.ID != "anything" {
		t.Fatalf("no-list ad-hoc id = %+v ok=%v", m, ok)
	}
	if !p.ConfiguredModel("m1") || p.ConfiguredModel("anything") || p.ConfiguredModel("") {
		t.Fatal("a provider with only a flat model must reject an unknown investigation id")
	}
	if len(m.Input) != 1 || m.Input[0] != "text" {
		t.Fatalf("input default = %v", m.Input)
	}
}

func TestMergeModelsReplacesList(t *testing.T) {
	global := &File{
		DefaultProvider: "discovery",
		Providers: map[string]Provider{
			"discovery": {
				BaseURL: "https://discovery-api.intern-ai.org.cn/v1", API: "anthropic",
				Models: []Model{{ID: "Agents-A1"}, {ID: "old-model"}},
			},
		},
	}
	// A project list replaces the whole list.
	project := &File{Providers: map[string]Provider{
		"discovery": {Models: []Model{{ID: "new-model"}}},
	}}
	Merge(global, project)
	got := global.Providers["discovery"].Models
	if len(got) != 1 || got[0].ID != "new-model" {
		t.Fatalf("models after replace = %+v", got)
	}
	// A baseUrl-only override keeps the list.
	global2 := &File{Providers: map[string]Provider{
		"discovery": {BaseURL: "https://a.example", API: "chat", Models: []Model{{ID: "m1"}}},
	}}
	Merge(global2, &File{Providers: map[string]Provider{
		"discovery": {BaseURL: "https://b.example"},
	}})
	d := global2.Providers["discovery"]
	if d.BaseURL != "https://b.example" || len(d.Models) != 1 || d.Models[0].ID != "m1" {
		t.Fatalf("baseUrl-only override = %+v", d)
	}
}

func TestEffortResolveAndNormalize(t *testing.T) {
	p := write(t, t.TempDir(), "c.json", `{
		"providers": {
			"discovery": {
				"baseUrl": "https://example.com",
				"models": [
					{"id": "a", "effort": "High"},
					{"id": "b", "effort": "low"},
					{"id": "c"}
				]
			}
		}
	}`)
	f, err := LoadExplicit(p)
	if err != nil {
		t.Fatal(err)
	}
	prov := f.Providers["discovery"]
	m, _ := prov.ResolveModel("a")
	if m.Effort != "high" {
		t.Fatalf("effort = %q, want high (normalised to lowercase)", m.Effort)
	}
	m, _ = prov.ResolveModel("b")
	if m.Effort != "low" {
		t.Fatalf("effort = %q, want low", m.Effort)
	}
	m, _ = prov.ResolveModel("c")
	if m.Effort != "" {
		t.Fatalf("effort = %q, want empty", m.Effort)
	}
}

func TestValidateModels(t *testing.T) {
	bad := []string{
		// Model without an id.
		`{"providers": {"x": {"baseUrl": "https://example.com", "models": [{"contextWindow": 100}]}}}`,
		// Duplicate model ids.
		`{"providers": {"x": {"baseUrl": "https://example.com", "models": [{"id": "m"}, {"id": "m"}]}}}`,
		// Bad contextWindow / maxTokens.
		`{"providers": {"x": {"baseUrl": "https://example.com", "models": [{"id": "m", "contextWindow": 0}]}}}`,
		`{"providers": {"x": {"baseUrl": "https://example.com", "models": [{"id": "m", "maxTokens": -5}]}}}`,
		// Bad input modality.
		`{"providers": {"x": {"baseUrl": "https://example.com", "models": [{"id": "m", "input": ["audio"]}]}}}`,
		// Bad effort level.
		`{"providers": {"x": {"baseUrl": "https://example.com", "models": [{"id": "m", "effort": "ultra"}]}}}`,
		// defaultModel naming a model the provider does not have.
		`{"defaultProvider": "x", "defaultModel": "ghost", "providers": {"x": {"baseUrl": "https://example.com", "models": [{"id": "m"}]}}}`,
		// unsupported API has no client.
		`{"providers": {"x": {"baseUrl": "https://example.com", "api": "bedrock-converse"}}}`,
		// unknown hook event typo.
		`{"hooks": {"PreTooluse": [{"command": "true"}]}}`,
		// invalid hook matcher regex.
		`{"hooks": {"PreToolUse": [{"matcher": "[unclosed", "command": "true"}]}}`,
		// unsupported webSearch provider.
		`{"webSearch": {"provider": "unknown-engine"}}`,
		// non-http webSearch baseUrl.
		`{"webSearch": {"provider": "searxng", "baseUrl": "ftp://example.com"}}`,
	}
	for _, c := range bad {
		p := write(t, t.TempDir(), "c.json", c)
		if _, err := LoadExplicit(p); err == nil {
			t.Fatalf("config %s should be rejected", c)
		}
	}
}

func TestLoadRejectsBadValues(t *testing.T) {
	cases := []string{
		`{"defaultProvider": "ghost"}`,
		`{"providers": {"x": {"baseUrl": "not a url"}}}`,
		`{"providers": {"x": {"api": "soap"}}}`,
		`{"mode": "yolo"}`,
		`{"bashTimeoutSeconds": 0}`,
		`{"bashOutputInlineMaxBytes": 512}`,
		`{"bashOutputInlineMaxBytes": 70000}`,
		`{"bashOutputHeadLines": 0}`,
		`{"bashOutputTailLines": 250}`,
		`{"bgThresholdSeconds": -1}`,
		`{"backgroundMaxLifetimeSeconds": -1}`,
		`{"tuiTheme": "neon"}`,
		`{not json`,
	}
	for _, c := range cases {
		p := write(t, t.TempDir(), "c.json", c)
		if _, err := LoadExplicit(p); err == nil {
			t.Fatalf("config %s should be rejected", c)
		}
	}
}

func TestLoadForProjectOverridesGlobal(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	globalDir := filepath.Join(home, ".nook")
	if err := os.MkdirAll(globalDir, 0o755); err != nil {
		t.Fatal(err)
	}
	write(t, globalDir, "config.json", `{
		"defaultProvider": "discovery",
		"providers": {
			"openconsole": {"baseUrl": "https://www.openconsole.cn/v1", "api": "chat", "model": "deepseek-v4.1-flash"},
			"discovery": {"baseUrl": "https://discovery-api.intern-ai.org.cn/v1", "api": "anthropic", "model": "Agents-A1"}
		}
	}`)
	// A project file may name a provider only the global file defines.
	root := t.TempDir()
	write(t, root, ".nook.json", `{"defaultProvider": "openconsole"}`)
	f, err := LoadForTrust(root, true)
	if err != nil {
		t.Fatal(err)
	}
	prov, ok := f.Select("")
	if !ok || prov.Model != "deepseek-v4.1-flash" {
		t.Fatalf("merged default = %+v ok=%v", prov, ok)
	}
	if len(f.Providers) != 2 {
		t.Fatalf("merged providers = %d, want 2", len(f.Providers))
	}
}

func TestMergeProjectOverGlobal(t *testing.T) {
	global := &File{
		DefaultProvider: "openconsole",
		Providers: map[string]Provider{
			"openconsole": {BaseURL: "https://www.openconsole.cn/v1", API: "chat", Model: "deepseek-v4.1-flash"},
			"discovery":   {BaseURL: "https://discovery-api.intern-ai.org.cn/v1", API: "anthropic", Model: "Agents-A1"},
		},
		Mode: "suggest",
	}
	ten := 10
	maxOut := 4096
	headLines := 5
	tailLines := 25
	project := &File{
		DefaultProvider:          "discovery",
		BgThresholdSeconds:       &ten,
		BashOutputInlineMaxBytes: &maxOut,
		BashOutputHeadLines:      &headLines,
		BashOutputTailLines:      &tailLines,
		Providers: map[string]Provider{
			"discovery": {Model: "Agents-A1-turbo", InvestigationModel: "reader"},
		},
	}
	Merge(global, project)
	if global.BashOutputInlineMaxBytes == nil || *global.BashOutputInlineMaxBytes != 4096 ||
		global.BashOutputHeadLines == nil || *global.BashOutputHeadLines != 5 ||
		global.BashOutputTailLines == nil || *global.BashOutputTailLines != 25 {
		t.Fatalf("bash output fields not merged: max=%v head=%v tail=%v", global.BashOutputInlineMaxBytes, global.BashOutputHeadLines, global.BashOutputTailLines)
	}
	if global.DefaultProvider != "discovery" {
		t.Fatalf("defaultProvider = %q", global.DefaultProvider)
	}
	if global.Mode != "suggest" {
		t.Fatalf("unset mode should stay, got %q", global.Mode)
	}
	if global.BgThresholdSeconds == nil || *global.BgThresholdSeconds != 10 {
		t.Fatalf("bgThresholdSeconds = %v", global.BgThresholdSeconds)
	}
	// Per-field provider merge: model replaced, baseUrl/api kept.
	d := global.Providers["discovery"]
	if d.Model != "Agents-A1-turbo" || d.BaseURL != "https://discovery-api.intern-ai.org.cn/v1" || d.API != "anthropic" {
		t.Fatalf("merged discovery = %+v", d)
	}
	if d.InvestigationModel != "reader" {
		t.Fatalf("investigationModel = %q", d.InvestigationModel)
	}
	if global.Providers["openconsole"].Model != "deepseek-v4.1-flash" {
		t.Fatal("untouched provider should survive the merge")
	}
}

func TestSelectSingleProvider(t *testing.T) {
	f := &File{Providers: map[string]Provider{"only": {Model: "m1"}}}
	p, ok := f.Select("")
	if !ok || p.Model != "m1" {
		t.Fatalf("single provider should be selected, got %+v ok=%v", p, ok)
	}
}

func TestLoadExplicitMissingIsError(t *testing.T) {
	if _, err := LoadExplicit(filepath.Join(t.TempDir(), "nope.json")); err == nil {
		t.Fatal("explicit missing file should be an error")
	}
}

func TestPluginsDisabledParse(t *testing.T) {
	p := write(t, t.TempDir(), "c.json", `{"plugins": {"disabled": ["todo", "old_notes"]}}`)
	f, err := Load(p)
	if err != nil {
		t.Fatal(err)
	}
	if f.Plugins == nil || len(f.Plugins.Disabled) != 2 || f.Plugins.Disabled[0] != "todo" || f.Plugins.Disabled[1] != "old_notes" {
		t.Fatalf("plugins = %+v", f.Plugins)
	}
	// Absent section stays nil: nothing is disabled.
	f, err = Load(write(t, t.TempDir(), "c.json", `{}`))
	if err != nil {
		t.Fatal(err)
	}
	if f.Plugins != nil {
		t.Fatalf("plugins = %+v, want nil", f.Plugins)
	}
}

func TestMergePluginsUnions(t *testing.T) {
	global := &File{Plugins: &PluginsConfig{Disabled: []string{"a", "b"}}}
	project := &File{Plugins: &PluginsConfig{Disabled: []string{"b", "c"}}}
	Merge(global, project)
	if !slices.Equal(global.Plugins.Disabled, []string{"a", "b", "c"}) {
		t.Fatalf("merged disabled = %v, want [a b c]", global.Plugins.Disabled)
	}
	// A project file with no plugins section keeps the global one.
	global = &File{Plugins: &PluginsConfig{Disabled: []string{"a"}}}
	Merge(global, &File{})
	if !slices.Equal(global.Plugins.Disabled, []string{"a"}) {
		t.Fatalf("merged disabled = %v, want [a]", global.Plugins.Disabled)
	}
	// An explicit empty list in project config keeps global disables.
	global = &File{Plugins: &PluginsConfig{Disabled: []string{"a"}}}
	Merge(global, &File{Plugins: &PluginsConfig{Disabled: []string{}}})
	if global.Plugins == nil || !slices.Equal(global.Plugins.Disabled, []string{"a"}) {
		t.Fatalf("merged disabled = %v, want [a]", global.Plugins)
	}
}

func TestValidatePluginsDisabled(t *testing.T) {
	for _, bad := range []string{"Todo", "my-plugin", "1abc", "has space", ""} {
		f := &File{Plugins: &PluginsConfig{Disabled: []string{bad}}}
		if err := Validate(f); err == nil || !strings.Contains(err.Error(), "plugins.disabled") {
			t.Fatalf("disabled %q err = %v, want a plugins.disabled error", bad, err)
		}
	}
	f := &File{Plugins: &PluginsConfig{Disabled: []string{"todo", "old_notes2"}}}
	if err := Validate(f); err != nil {
		t.Fatalf("valid disabled names rejected: %v", err)
	}
}

// Per-model timeout fields: parsed, resolved onto the model, and
// validated; unset stays nil so the client defaults apply.
func TestModelTimeoutFields(t *testing.T) {
	p := write(t, t.TempDir(), "c.json", `{
		"defaultProvider": "discovery",
		"defaultModel": "Atria-Dawn",
		"providers": {
			"discovery": {
				"baseUrl": "https://discovery-api.intern-ai.org.cn/v1",
				"api": "openai-completions",
				"apiKey": "$DISC_KEY",
				"models": [
					{"id": "Atria-Dawn", "contextWindow": 512000, "timeoutSeconds": 900, "idleTimeoutSeconds": 90},
					{"id": "plain", "contextWindow": 128000}
				]
			}
		}
	}`)
	f, err := LoadExplicit(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := Validate(f); err != nil {
		t.Fatalf("Validate = %v, want nil", err)
	}
	prov, _ := f.Select("")
	m, ok := prov.ResolveModel("Atria-Dawn")
	if !ok || m.TimeoutSeconds == nil || *m.TimeoutSeconds != 900 || m.IdleTimeoutSeconds == nil || *m.IdleTimeoutSeconds != 90 {
		t.Fatalf("Atria-Dawn timeouts = %+v ok=%v", m, ok)
	}
	m, ok = prov.ResolveModel("plain")
	if !ok || m.TimeoutSeconds != nil || m.IdleTimeoutSeconds != nil {
		t.Fatalf("plain timeouts = %+v ok=%v, want nil (defaults apply)", m, ok)
	}
	for _, bad := range []string{
		`{"id": "x", "timeoutSeconds": 0}`,
		`{"id": "x", "timeoutSeconds": -5}`,
		`{"id": "x", "idleTimeoutSeconds": 0}`,
		`{"id": "x", "idleTimeoutSeconds": -5}`,
	} {
		var mdl Model
		if err := json.Unmarshal([]byte(bad), &mdl); err != nil {
			t.Fatal(err)
		}
		if err := validateModel("discovery", mdl); err == nil {
			t.Fatalf("validateModel(%s) = nil, want an error", bad)
		}
	}
}

func TestMaxStepsConfigParsingMergeAndValidation(t *testing.T) {
	dir := t.TempDir()
	unsetPath := write(t, dir, "unset.json", `{}`)
	unset, err := LoadExplicit(unsetPath)
	if err != nil {
		t.Fatal(err)
	}
	if unset.MaxSteps != nil {
		t.Fatalf("unset MaxSteps = %v, want nil", *unset.MaxSteps)
	}

	posPath := write(t, dir, "pos.json", `{"maxSteps": 25}`)
	pos, err := LoadExplicit(posPath)
	if err != nil {
		t.Fatal(err)
	}
	if pos.MaxSteps == nil || *pos.MaxSteps != 25 {
		t.Fatalf("pos MaxSteps = %v, want 25", pos.MaxSteps)
	}

	zeroPath := write(t, dir, "zero.json", `{"maxSteps": 0}`)
	zero, err := LoadExplicit(zeroPath)
	if err != nil {
		t.Fatal(err)
	}
	if zero.MaxSteps == nil || *zero.MaxSteps != 0 {
		t.Fatalf("zero MaxSteps = %v, want 0 (explicit unlimited)", zero.MaxSteps)
	}

	Merge(pos, zero)
	if pos.MaxSteps == nil || *pos.MaxSteps != 0 {
		t.Fatalf("merged MaxSteps = %v, want 0", pos.MaxSteps)
	}
	Merge(pos, unset)
	if pos.MaxSteps == nil || *pos.MaxSteps != 0 {
		t.Fatalf("merging nil overwrote MaxSteps = %v, want 0", pos.MaxSteps)
	}
	nullPath := write(t, dir, "null.json", `{"maxSteps": null}`)
	nullCfg, err := LoadExplicit(nullPath)
	if err != nil {
		t.Fatal(err)
	}
	Merge(pos, nullCfg)
	if pos.MaxSteps == nil || *pos.MaxSteps != 0 {
		t.Fatalf("merging null overwrote global MaxSteps = %v, want 0", pos.MaxSteps)
	}

	for _, tc := range []struct{ literal, wantErr string }{
		{"-1", "maxSteps must be >= 0"},
		{"050", "invalid character"},
		{"0x10", "invalid character"},
	} {
		t.Run(tc.literal, func(t *testing.T) {
			path := write(t, t.TempDir(), "config.json", fmt.Sprintf(`{"maxSteps": %s}`, tc.literal))
			if _, err := LoadExplicit(path); err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("maxSteps %s error = %v, want %q", tc.literal, err, tc.wantErr)
			}
		})
	}
}

func TestMaxFailedFixAttemptsConfigParsingMergeAndValidation(t *testing.T) {
	dir := t.TempDir()
	unsetPath := write(t, dir, "unset.json", `{}`)
	unset, err := LoadExplicit(unsetPath)
	if err != nil {
		t.Fatal(err)
	}
	if unset.MaxFailedFixAttempts != nil {
		t.Fatalf("unset MaxFailedFixAttempts = %v, want nil", unset.MaxFailedFixAttempts)
	}

	setPath := write(t, dir, "set.json", `{"maxFailedFixAttempts": 5}`)
	set, err := LoadExplicit(setPath)
	if err != nil {
		t.Fatal(err)
	}
	if set.MaxFailedFixAttempts == nil || *set.MaxFailedFixAttempts != 5 {
		t.Fatalf("set MaxFailedFixAttempts = %v, want 5", set.MaxFailedFixAttempts)
	}

	Merge(set, unset)
	if set.MaxFailedFixAttempts == nil || *set.MaxFailedFixAttempts != 5 {
		t.Fatalf("merging nil overwrote MaxFailedFixAttempts = %v, want 5", set.MaxFailedFixAttempts)
	}
	nullPath := write(t, dir, "null.json", `{"maxFailedFixAttempts": null}`)
	nullCfg, err := LoadExplicit(nullPath)
	if err != nil {
		t.Fatal(err)
	}
	Merge(set, nullCfg)
	if set.MaxFailedFixAttempts == nil || *set.MaxFailedFixAttempts != 5 {
		t.Fatalf("merging null overwrote MaxFailedFixAttempts = %v, want 5", set.MaxFailedFixAttempts)
	}

	for _, literal := range []string{"0", "-1"} {
		t.Run(literal, func(t *testing.T) {
			path := write(t, t.TempDir(), "config.json", fmt.Sprintf(`{"maxFailedFixAttempts": %s}`, literal))
			if _, err := LoadExplicit(path); err == nil || !strings.Contains(err.Error(), "maxFailedFixAttempts must be >= 1") {
				t.Fatalf("maxFailedFixAttempts %s error = %v, want %q", literal, err, "maxFailedFixAttempts must be >= 1")
			}
		})
	}
}

func TestPromptCacheConfigInheritanceMergeAndValidation(t *testing.T) {
	p := write(t, t.TempDir(), "c.json", `{
		"defaultProvider": "inherit",
		"promptCacheRetention": "24h",
		"disablePromptCache": true,
		"providers": {
			"inherit": {
				"baseUrl": "https://api.example.com/v1",
				"api": "openai-responses",
				"models": [
					{"id": "from-file"},
					{"id": "model-override", "promptCacheRetention": " 1H ", "disablePromptCache": false}
				]
			},
			"prov-override": {
				"baseUrl": "https://api.example.com/v1",
				"api": "anthropic-messages",
				"promptCacheRetention": "IN_MEMORY",
				"disablePromptCache": false,
				"models": [
					{"id": "from-provider"},
					{"id": "model-disable", "promptCacheRetention": "5m", "disablePromptCache": true}
				]
			}
		}
	}`)
	f, err := LoadExplicit(p)
	if err != nil {
		t.Fatalf("LoadExplicit: %v", err)
	}

	assertCache := func(name string, m Model, wantRet string, wantDisable bool) {
		t.Helper()
		if m.PromptCacheRetention != wantRet {
			t.Fatalf("%s: PromptCacheRetention = %q, want %q", name, m.PromptCacheRetention, wantRet)
		}
		gotDisable := m.DisablePromptCache != nil && *m.DisablePromptCache
		if gotDisable != wantDisable {
			t.Fatalf("%s: DisablePromptCache = %v (ptr=%v), want %v", name, gotDisable, m.DisablePromptCache, wantDisable)
		}
	}

	provInherit, ok := f.Select("inherit")
	if !ok {
		t.Fatal("Select(inherit) failed")
	}
	m, ok := provInherit.ResolveModel("from-file")
	if !ok {
		t.Fatal("ResolveModel(from-file) failed")
	}
	assertCache("inherit/from-file", m, "24h", true)

	m, ok = provInherit.ResolveModel("model-override")
	if !ok {
		t.Fatal("ResolveModel(model-override) failed")
	}
	assertCache("inherit/model-override", m, "1h", false)

	provOver, ok := f.Select("prov-override")
	if !ok {
		t.Fatal("Select(prov-override) failed")
	}
	m, ok = provOver.ResolveModel("from-provider")
	if !ok {
		t.Fatal("ResolveModel(from-provider) failed")
	}
	assertCache("prov-override/from-provider", m, "in_memory", false)

	m, ok = provOver.ResolveModel("model-disable")
	if !ok {
		t.Fatal("ResolveModel(model-disable) failed")
	}
	assertCache("prov-override/model-disable", m, "5m", true)

	// Top-level shorthand inherits File-level prompt cache settings too.
	shortPath := write(t, t.TempDir(), "short.json", `{
		"baseUrl": "https://api.example.com/v1",
		"api": "anthropic",
		"model": "claude",
		"promptCacheRetention": "1h",
		"disablePromptCache": true
	}`)
	shortCfg, err := LoadExplicit(shortPath)
	if err != nil {
		t.Fatalf("LoadExplicit shorthand: %v", err)
	}
	shortProv, ok := shortCfg.Select("")
	if !ok {
		t.Fatal("Select shorthand failed")
	}
	shortMdl, ok := shortProv.ResolveModel("")
	if !ok {
		t.Fatal("ResolveModel shorthand failed")
	}
	assertCache("shorthand", shortMdl, "1h", true)

	// Merge: explicit false overrides parent true; unset nil/"" preserves global.
	trueVal, falseVal := true, false
	global := &File{
		PromptCacheRetention: "24h",
		DisablePromptCache:   &trueVal,
		Providers: map[string]Provider{
			"p": {
				BaseURL:              "https://api.example.com/v1",
				API:                  "anthropic",
				PromptCacheRetention: "1h",
				DisablePromptCache:   &trueVal,
				Models:               []Model{{ID: "m1"}},
			},
		},
	}
	project := &File{
		DisablePromptCache: &falseVal,
		Providers: map[string]Provider{
			"p": {
				DisablePromptCache: &falseVal,
			},
		},
	}
	Merge(global, project)
	if global.PromptCacheRetention != "24h" || global.DisablePromptCache == nil || *global.DisablePromptCache != false {
		t.Fatalf("merged File prompt cache = (%q, %v), want (24h, false)", global.PromptCacheRetention, global.DisablePromptCache)
	}
	mergedProv, ok := global.Select("p")
	if !ok {
		t.Fatal("Select(p) after Merge failed")
	}
	mergedMdl, ok := mergedProv.ResolveModel("m1")
	if !ok {
		t.Fatal("ResolveModel(m1) after Merge failed")
	}
	assertCache("merged/p/m1", mergedMdl, "1h", false)

	// Merging an empty File does not clobber explicit false or retention.
	Merge(global, &File{})
	if global.PromptCacheRetention != "24h" || global.DisablePromptCache == nil || *global.DisablePromptCache != false {
		t.Fatalf("empty Merge clobbered File prompt cache = (%q, %v)", global.PromptCacheRetention, global.DisablePromptCache)
	}

	// Validation: all canonical values accepted (case/whitespace insensitive).
	for _, valid := range []string{"", "in_memory", "5m", "1h", "24h", "  1H ", "IN_MEMORY"} {
		if _, err := NormalizePromptCacheRetention(valid); err != nil {
			t.Fatalf("NormalizePromptCacheRetention(%q) = %v, want nil", valid, err)
		}
	}

	// Validation: invalid promptCacheRetention rejected at File, Provider, and Model levels.
	for _, tc := range []struct {
		name string
		raw  string
	}{
		{"file-level", `{"promptCacheRetention": "2h"}`},
		{"provider-level", `{"providers": {"p": {"baseUrl": "https://api.example.com/v1", "api": "chat", "promptCacheRetention": "forever"}}}`},
		{"model-level", `{"providers": {"p": {"baseUrl": "https://api.example.com/v1", "api": "chat", "models": [{"id": "m", "promptCacheRetention": "10m"}]}}}`},
	} {
		t.Run("invalid-"+tc.name, func(t *testing.T) {
			badPath := write(t, t.TempDir(), "bad.json", tc.raw)
			if _, err := LoadExplicit(badPath); err == nil || !strings.Contains(err.Error(), "promptCacheRetention") {
				t.Fatalf("LoadExplicit(%s) = %v, want promptCacheRetention error", tc.name, err)
			}
		})
	}
}

func TestConfigExampleJSONValid(t *testing.T) {
	examplePath := filepath.Join("..", "..", "config.example.json")
	f, err := LoadExplicit(examplePath)
	if err != nil {
		t.Fatalf("LoadExplicit(%s): %v", examplePath, err)
	}
	prov, ok := f.Select("")
	if !ok {
		t.Fatal("config.example.json: Select default provider failed")
	}
	mdl, ok := prov.ResolveModel("example-model")
	if !ok {
		t.Fatal("config.example.json: ResolveModel(example-model) failed")
	}
	if mdl.PromptCacheRetention != "5m" {
		t.Fatalf("example-model PromptCacheRetention = %q, want 5m", mdl.PromptCacheRetention)
	}
	if f.MountSearchedTools == nil || *f.MountSearchedTools {
		t.Fatalf("config.example.json mountSearchedTools = %v, want explicit false", f.MountSearchedTools)
	}
}

func TestMountSearchedToolsConfig(t *testing.T) {
	dir := t.TempDir()
	defaultPath := write(t, dir, "default.json", `{"deferredTools": true}`)
	f, err := LoadExplicit(defaultPath)
	if err != nil {
		t.Fatalf("LoadExplicit(default): %v", err)
	}
	if f.MountSearchedTools != nil {
		t.Fatalf("mountSearchedTools default = %v, want nil (disabled)", *f.MountSearchedTools)
	}
	truePath := write(t, dir, "true.json", `{"deferredTools": true, "mountSearchedTools": true}`)
	f, err = LoadExplicit(truePath)
	if err != nil {
		t.Fatalf("LoadExplicit(true): %v", err)
	}
	if f.MountSearchedTools == nil || !*f.MountSearchedTools {
		t.Fatalf("mountSearchedTools explicit true = %v, want true", f.MountSearchedTools)
	}

	falsePath := write(t, dir, "false.json", `{"deferredTools": true, "mountSearchedTools": false}`)
	f, err = LoadExplicit(falsePath)
	if err != nil {
		t.Fatalf("LoadExplicit(false): %v", err)
	}
	if f.MountSearchedTools == nil || *f.MountSearchedTools {
		t.Fatalf("mountSearchedTools explicit false = %v, want false", f.MountSearchedTools)
	}

	overlayPath := write(t, dir, "overlay.json", `{"mountSearchedTools": true}`)
	overlay, err := LoadExplicit(overlayPath)
	if err != nil {
		t.Fatalf("LoadExplicit(overlay): %v", err)
	}
	Merge(f, overlay)
	if f.MountSearchedTools == nil || !*f.MountSearchedTools {
		t.Fatalf("Merge mountSearchedTools = %v, want true", f.MountSearchedTools)
	}
	overlayFalsePath := write(t, dir, "overlay_false.json", `{"mountSearchedTools": false}`)
	overlayFalse, err := LoadExplicit(overlayFalsePath)
	if err != nil {
		t.Fatalf("LoadExplicit(overlay_false): %v", err)
	}
	Merge(f, overlayFalse)
	if f.MountSearchedTools == nil || *f.MountSearchedTools {
		t.Fatalf("Merge mountSearchedTools override = %v, want false", f.MountSearchedTools)
	}
}
