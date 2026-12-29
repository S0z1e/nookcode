package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeCompactionConfigFile(t *testing.T, body string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "runtime.json")
	if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestCompactionToolsConfigLoad(t *testing.T) {
	f, err := LoadExplicit(writeCompactionConfigFile(t, `{}`))
	if err != nil {
		t.Fatal(err)
	}
	if f.CompactThreshold != nil || f.ToolOutputPruning != nil || f.CompactGapPass != nil {
		t.Fatalf("expected nil defaults: %+v", f)
	}
	f, err = LoadExplicit(writeCompactionConfigFile(t, `{"compactThreshold":0.45,"toolOutputPruning":false,"compactGapPass":false}`))
	if err != nil {
		t.Fatal(err)
	}
	if f.CompactThreshold == nil || *f.CompactThreshold != 0.45 ||
		f.ToolOutputPruning == nil || *f.ToolOutputPruning || f.CompactGapPass == nil || *f.CompactGapPass {
		t.Fatalf("explicit values not preserved: %+v", f)
	}
}

func TestCompactionToolsConfigValidation(t *testing.T) {
	cases := []struct{ field, wantErr string }{
		{`"compactThreshold": 0`, ""},
		{`"compactThreshold": 0.3`, ""},
		{`"compactThreshold": 0.95`, ""},
		{`"compactThreshold": -0.2`, "compactThreshold"},
		{`"compactThreshold": 1`, "compactThreshold"},
		{`"compactThreshold": 1.2`, "compactThreshold"},
		{`"toolOutputPruning": false`, ""},
		{`"toolOutputPruning": "no"`, "toolOutputPruning"},
		{`"compactGapPass": false`, ""},
		{`"compactGapPass": "yes"`, "compactGapPass"},
	}
	for _, tc := range cases {
		t.Run(strings.NewReplacer(`"`, "", `:`, ``).Replace(tc.field), func(t *testing.T) {
			_, err := LoadExplicit(writeCompactionConfigFile(t, `{`+tc.field+`}`))
			if tc.wantErr == "" && err != nil {
				t.Fatalf("LoadExplicit(%s) error = %v, want nil", tc.field, err)
			}
			if tc.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tc.wantErr)) {
				t.Fatalf("LoadExplicit(%s) error = %v, want containing %q", tc.field, err, tc.wantErr)
			}
		})
	}
}

func TestCompactionToolsConfigMergeDeepClones(t *testing.T) {
	ct := 0.55
	b1, b2 := false, false
	src := &File{CompactThreshold: &ct, ToolOutputPruning: &b1, CompactGapPass: &b2}
	dst := &File{}
	Merge(dst, src)
	ct = 0.9
	b1, b2 = true, true
	if dst.CompactThreshold == nil || *dst.CompactThreshold != 0.55 ||
		dst.ToolOutputPruning == nil || *dst.ToolOutputPruning || dst.CompactGapPass == nil || *dst.CompactGapPass {
		t.Fatalf("Merge did not deep-clone compaction/tool pruning fields: %+v", dst)
	}
}
