package app

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSetupEmptyReplyRetriesPlumbing(t *testing.T) {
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
	a, err := Setup(Params{Root: root, ConfigPath: write("empty.json", `{`+provider+`,"emptyReplyRetries": 0}`)})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()
	if a.Cfg.EmptyReplyRetries == nil || *a.Cfg.EmptyReplyRetries != 0 {
		t.Fatalf("emptyReplyRetries not plumbed: %+v", a.Cfg.EmptyReplyRetries)
	}
	b, err := Setup(Params{Root: root, ConfigPath: write("empty-default.json", `{`+provider+`}`)})
	if err != nil {
		t.Fatal(err)
	}
	defer b.Store.Close()
	if b.Cfg.EmptyReplyRetries != nil {
		t.Fatalf("default EmptyReplyRetries = %+v, want nil (agent default 3)", b.Cfg.EmptyReplyRetries)
	}
}
