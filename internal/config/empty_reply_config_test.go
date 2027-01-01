package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeEmptyReplyConfigFile(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "runtime.json")
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestEmptyReplyRetriesConfigLoadAndNilSemantics(t *testing.T) {
	f, err := LoadExplicit(writeEmptyReplyConfigFile(t, `{}`))
	if err != nil {
		t.Fatal(err)
	}
	if f.EmptyReplyRetries != nil {
		t.Fatalf("expected emptyReplyRetries unset: %+v", f.EmptyReplyRetries)
	}
	f, err = LoadExplicit(writeEmptyReplyConfigFile(t, `{"emptyReplyRetries": 0}`))
	if err != nil {
		t.Fatal(err)
	}
	if f.EmptyReplyRetries == nil || *f.EmptyReplyRetries != 0 {
		t.Fatalf("unexpected loaded emptyReplyRetries: %+v", f.EmptyReplyRetries)
	}
}

func TestEmptyReplyRetriesConfigValidationBounds(t *testing.T) {
	for _, tc := range []struct {
		body    string
		wantErr bool
	}{
		{`{"emptyReplyRetries": 0}`, false},
		{`{"emptyReplyRetries": 5}`, false},
		{`{"emptyReplyRetries": -1}`, true},
		{`{"emptyReplyRetries": 6}`, true},
	} {
		_, err := LoadExplicit(writeEmptyReplyConfigFile(t, tc.body))
		if tc.wantErr && (err == nil || !strings.Contains(err.Error(), "emptyReplyRetries")) {
			t.Fatalf("LoadExplicit(%s) error = %v, want emptyReplyRetries error", tc.body, err)
		}
		if !tc.wantErr && err != nil {
			t.Fatalf("LoadExplicit(%s) error = %v, want nil", tc.body, err)
		}
	}
}

func TestEmptyReplyRetriesConfigMergeDeepClones(t *testing.T) {
	n := 0
	dst, src := &File{}, &File{EmptyReplyRetries: &n}
	Merge(dst, src)
	*src.EmptyReplyRetries = 99
	if dst.EmptyReplyRetries == nil || *dst.EmptyReplyRetries != 0 || dst.EmptyReplyRetries == src.EmptyReplyRetries {
		t.Fatalf("Merge did not deep-clone emptyReplyRetries: %+v", dst.EmptyReplyRetries)
	}
}
