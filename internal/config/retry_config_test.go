package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeRetryConfigFile(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "runtime.json")
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestMaxLLMAttemptsConfigLoadAndNilSemantics(t *testing.T) {
	f, err := LoadExplicit(writeRetryConfigFile(t, `{}`))
	if err != nil {
		t.Fatal(err)
	}
	if f.MaxLLMAttempts != nil {
		t.Fatalf("expected maxLLMAttempts unset: %+v", f.MaxLLMAttempts)
	}
	f, err = LoadExplicit(writeRetryConfigFile(t, `{"maxLLMAttempts": 1}`))
	if err != nil {
		t.Fatal(err)
	}
	if f.MaxLLMAttempts == nil || *f.MaxLLMAttempts != 1 {
		t.Fatalf("unexpected loaded maxLLMAttempts: %+v", f.MaxLLMAttempts)
	}
}

func TestMaxLLMAttemptsConfigValidationBounds(t *testing.T) {
	for _, tc := range []struct {
		body    string
		wantErr bool
	}{
		{`{"maxLLMAttempts": 0}`, false},
		{`{"maxLLMAttempts": 1}`, false},
		{`{"maxLLMAttempts": 20}`, false},
		{`{"maxLLMAttempts": -1}`, true},
		{`{"maxLLMAttempts": 21}`, true},
	} {
		_, err := LoadExplicit(writeRetryConfigFile(t, tc.body))
		if tc.wantErr && (err == nil || !strings.Contains(err.Error(), "maxLLMAttempts")) {
			t.Fatalf("LoadExplicit(%s) error = %v, want maxLLMAttempts error", tc.body, err)
		}
		if !tc.wantErr && err != nil {
			t.Fatalf("LoadExplicit(%s) error = %v, want nil", tc.body, err)
		}
	}
}

func TestMaxLLMAttemptsConfigMergeDeepClones(t *testing.T) {
	n := 7
	dst, src := &File{}, &File{MaxLLMAttempts: &n}
	Merge(dst, src)
	*src.MaxLLMAttempts = 99
	if dst.MaxLLMAttempts == nil || *dst.MaxLLMAttempts != 7 || dst.MaxLLMAttempts == src.MaxLLMAttempts {
		t.Fatalf("Merge did not deep-clone maxLLMAttempts: %+v", dst.MaxLLMAttempts)
	}
	zero := 0
	Merge(dst, &File{MaxLLMAttempts: &zero})
	if dst.MaxLLMAttempts == nil || *dst.MaxLLMAttempts != 0 {
		t.Fatalf("explicit zero maxLLMAttempts must override through pointer merge: %+v", dst.MaxLLMAttempts)
	}
}
