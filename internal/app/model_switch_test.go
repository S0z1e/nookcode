package app

import (
	"context"
	"fmt"
	"strings"
	"testing"
)

func TestSwitchModel(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("KEY_A", "key-a")
	t.Setenv("KEY_B", "key-b")
	root := t.TempDir()
	writeSwitchConfig(t, root)
	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()
	if a.Model.ID != "a1" || a.Cfg.Client.Provider != "prov-a" || a.Cfg.Client.API != "chat" || a.ContextLimit != 1000 {
		t.Fatalf("initial model = %s/%s limit %d", a.Model.ID, a.Cfg.Client.API, a.ContextLimit)
	}
	prov, model, api, err := a.SwitchModel("", "a2")
	if err != nil {
		t.Fatal(err)
	}
	if prov != "prov-a" || model != "a2" || api != "anthropic" {
		t.Fatalf("switch = %s/%s/%s", prov, model, api)
	}
	if a.Cfg.Client.Model != "a2" || a.Cfg.Client.API != "anthropic" || a.Cfg.Client.MaxTokens != 200 {
		t.Fatalf("client = %+v", a.Cfg.Client)
	}
	if a.ContextLimit != 2000 || !a.Cfg.Exec.ImageInput {
		t.Fatalf("limit = %d, imageInput = %v", a.ContextLimit, a.Cfg.Exec.ImageInput)
	}
	prov, model, api, err = a.SwitchModel("prov-b", "b1")
	if err != nil {
		t.Fatal(err)
	}
	if prov != "prov-b" || model != "b1" || api != "responses" {
		t.Fatalf("switch = %s/%s/%s", prov, model, api)
	}
	if a.Cfg.Client.Provider != "prov-b" || a.Cfg.Client.BaseURL != "http://127.0.0.1:12/v1" || a.Cfg.Client.APIKey != "key-b" {
		t.Fatalf("client = %+v", a.Cfg.Client)
	}
	if a.ContextLimit != 3000 || a.Cfg.Exec.ImageInput {
		t.Fatalf("limit = %d, imageInput = %v", a.ContextLimit, a.Cfg.Exec.ImageInput)
	}
	prov, model, api, err = a.SwitchModel("", "a1")
	if err != nil {
		t.Fatal(err)
	}
	if prov != "prov-a" || model != "a1" || api != "chat" {
		t.Fatalf("bare-name switch = %s/%s/%s", prov, model, api)
	}
	if _, _, _, err := a.SwitchModel("", "nope"); err == nil || !strings.Contains(err.Error(), "unknown model") {
		t.Fatalf("unknown model err = %v", err)
	}
	if _, _, _, err := a.SwitchModel("nope", "a1"); err == nil || !strings.Contains(err.Error(), "unknown provider") {
		t.Fatalf("unknown provider err = %v", err)
	}
	if _, _, _, err := a.SwitchModel("prov-nokey", "n1"); err == nil || !strings.Contains(err.Error(), "KEY_MISSING") {
		t.Fatalf("missing key err = %v", err)
	}
	if a.Model.ID != "a1" || a.Provider != "prov-a" {
		t.Fatalf("failed switches moved the model to %s/%s", a.Provider, a.Model.ID)
	}
	if p, ok := a.FindModel("b1"); !ok || p != "prov-b" {
		t.Fatalf("FindModel(b1) = %q %v", p, ok)
	}
	if p, ok := a.FindModel("a2"); !ok || p != "prov-a" {
		t.Fatalf("FindModel(a2) = %q %v", p, ok)
	}
	if _, ok := a.FindModel("nope"); ok {
		t.Fatal("FindModel should fail for an unknown id")
	}
}

func TestSwitchModelResetsPromptTokenState(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("KEY_A", "key-a")
	t.Setenv("KEY_B", "key-b")
	root := t.TempDir()
	writeSwitchConfig(t, root)
	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()
	a.Cfg.LastPromptTokens = 95000
	if _, _, _, err := a.SwitchModel("", "a2"); err != nil {
		t.Fatal(err)
	}
	if a.Cfg.LastPromptTokens != 0 {
		t.Fatalf("SwitchModel left stale LastPromptTokens = %d, want 0", a.Cfg.LastPromptTokens)
	}
}

func TestModelCommand(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("KEY_A", "key-a")
	t.Setenv("KEY_B", "key-b")
	root := t.TempDir()
	writeSwitchConfig(t, root)
	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()
	var printed []string
	r := &Runner{App: a, Print: func(format string, args ...any) {
		printed = append(printed, fmt.Sprintf(format, args...))
	}}
	r.Handle(context.Background(), "/model")
	joined := strings.Join(printed, "\n")
	for _, want := range []string{"* prov-a/a1 (chat)", "prov-a/a2 (anthropic)", "prov-b/b1 (responses)", "Usage: /model"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("/model list = %v, want %q", printed, want)
		}
	}
	printed = nil
	r.Handle(context.Background(), "/model prov-a/a2")
	if a.Model.ID != "a2" || a.Cfg.Client.API != "anthropic" {
		t.Fatalf("after /model, model = %s/%s", a.Model.ID, a.Cfg.Client.API)
	}
	if !strings.Contains(strings.Join(printed, "\n"), "Switched to prov-a/a2 (anthropic)") {
		t.Fatalf("switch confirmation = %v", printed)
	}
	printed = nil
	r.Handle(context.Background(), "/model b1")
	if a.Model.ID != "b1" || a.Provider != "prov-b" {
		t.Fatalf("bare /model b1 = %s/%s", a.Provider, a.Model.ID)
	}
	printed = nil
	r.Handle(context.Background(), "/model nope")
	if a.Model.ID != "b1" {
		t.Fatal("failed /model moved the model")
	}
	if !strings.Contains(strings.Join(printed, "\n"), "[error]") {
		t.Fatalf("bad /model = %v, want an error line", printed)
	}
}
