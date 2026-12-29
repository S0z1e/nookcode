package config

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestConfigInputAllowsVideo(t *testing.T) {
	for _, tc := range []struct {
		name  string
		input string
		want  []string
	}{
		{"text image video", `["text","image","video"]`, []string{"text", "image", "video"}},
		{"text video", `["text","video"]`, []string{"text", "video"}},
		{"video only", `["video"]`, []string{"video"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			path := filepath.Join(dir, "config.json")
			raw := `{"providers":{"magpie":{"baseUrl":"https://example.com/v1","api":"chat","apiKey":"k","models":[{"id":"m","input":` + tc.input + `}]}}}`
			if err := os.WriteFile(path, []byte(raw), 0o600); err != nil {
				t.Fatal(err)
			}
			f, err := LoadExplicit(path)
			if err != nil {
				t.Fatalf("LoadExplicit rejected video input %s: %v", tc.input, err)
			}
			mdl := f.Providers["magpie"].Models[0]
			if !reflect.DeepEqual(mdl.Input, tc.want) {
				t.Fatalf("model.Input = %v, want %v", mdl.Input, tc.want)
			}
		})
	}
}

func TestConfigInputRejectsUnknownModalityAndKeepsStrictFields(t *testing.T) {
	for _, mod := range []string{"audio", "file"} {
		dir := t.TempDir()
		path := filepath.Join(dir, "config.json")
		raw := `{"providers":{"x":{"baseUrl":"https://example.com","models":[{"id":"m","input":["text","` + mod + `"]}]}}}`
		if err := os.WriteFile(path, []byte(raw), 0o600); err != nil {
			t.Fatal(err)
		}
		_, err := LoadExplicit(path)
		if err == nil {
			t.Fatalf("input containing %q must be rejected", mod)
		}
		if !strings.Contains(err.Error(), `input "`+mod+`"`) || !strings.Contains(err.Error(), "use text, image or video") {
			t.Fatalf("error %q should name the bad modality and list text, image or video", err.Error())
		}
	}

	dir := t.TempDir()
	path := filepath.Join(dir, "unknown-field.json")
	raw := `{"providers":{"x":{"baseUrl":"https://example.com","models":[{"id":"m","input":["text","video"],"videoDetail":"high"}]}}}`
	if err := os.WriteFile(path, []byte(raw), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadExplicit(path); err == nil {
		t.Fatal("unknown model field must still be rejected under DisallowUnknownFields")
	}
}
