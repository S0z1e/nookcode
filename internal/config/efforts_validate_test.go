package config

import (
	"slices"
	"testing"
)

func TestValidateNormalizesModelEffortsAndWritesBack(t *testing.T) {
	f := &File{
		Providers: map[string]Provider{
			"mock": {
				BaseURL: "https://example.com/v1",
				API:     "chat",
				Models: []Model{
					{ID: "reasoning", Efforts: []string{" High ", "low", "LOW", "medium", "high", "low"}},
					{ID: "default-list", Efforts: nil},
				},
			},
		},
	}

	for pass := 0; pass < 2; pass++ {
		if err := Validate(f); err != nil {
			t.Fatalf("Validate pass %d failed: %v", pass+1, err)
		}
		got := f.Providers["mock"].Models[0].Efforts
		if !slices.Equal(got, []string{"low", "medium", "high"}) {
			t.Fatalf("Validate pass %d Models[0].Efforts = %v, want [low medium high]", pass+1, got)
		}
		if got := f.Providers["mock"].Models[1].Efforts; len(got) != 0 {
			t.Fatalf("Validate pass %d Models[1].Efforts = %v, want empty", pass+1, got)
		}
	}

	for _, tc := range []struct {
		name    string
		efforts []string
		want    string
	}{
		{"unsupported level", []string{"low", "ultra"}, `provider "mock" model "reasoning": efforts "ultra": use low, medium, or high`},
		{"empty entry", []string{""}, `provider "mock" model "reasoning": efforts "": use low, medium, or high`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bad := &File{
				Providers: map[string]Provider{
					"mock": {
						BaseURL: "https://example.com/v1",
						API:     "chat",
						Models:  []Model{{ID: "reasoning", Efforts: tc.efforts}},
					},
				},
			}
			err := Validate(bad)
			if err == nil {
				t.Fatalf("Validate(%v) succeeded, want error %q", tc.efforts, tc.want)
			}
			if err.Error() != tc.want {
				t.Fatalf("Validate(%v) error = %q, want %q", tc.efforts, err.Error(), tc.want)
			}
		})
	}
}
