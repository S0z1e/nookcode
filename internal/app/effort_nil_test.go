package app

import "testing"

func TestSetSessionEffortNilConfigReturnsError(t *testing.T) {
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("SetSessionEffort panicked on nil Cfg: %v", r)
		}
	}()

	a := &App{}
	for _, value := range []string{"high", ""} {
		got, err := a.SetSessionEffort(value)
		if err == nil {
			t.Errorf("SetSessionEffort(%q) on nil Cfg returned (%q, nil), want error", value, got)
			continue
		}
		if err.Error() != "no config loaded" {
			t.Errorf("SetSessionEffort(%q) on nil Cfg error = %q, want %q", value, err.Error(), "no config loaded")
		}
	}
}
