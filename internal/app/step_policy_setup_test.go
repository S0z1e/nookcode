package app

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSetupStepAndRetryPolicyPlumbing(t *testing.T) {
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
	explicit := write("step.json", `{`+provider+`,
		"maxSteps": 30,
		"stepReminderRemaining": 8, "stepCapOverAction": "extend", "stepCapExtendSteps": 12,
		"earlyFinishAction": "verify", "maxLLMAttempts": 1, "emptyReplyRetries": 0
	}`)
	a, err := Setup(Params{Root: root, ConfigPath: explicit})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()
	c := a.Cfg
	if c.StepReminderRemaining != 8 || c.StepCapOverAction != "extend" || c.StepCapExtendSteps != 12 || c.EarlyFinishAction != "verify" {
		t.Fatalf("step budget config not plumbed: %+v", c)
	}
	if limit, limited := c.EffectiveMaxSteps(); !limited || limit != 30 {
		t.Fatalf("EffectiveMaxSteps = (%d, %v), want (30, true)", limit, limited)
	}
	if c.MaxLLMAttempts != 1 || c.EmptyReplyRetries == nil || *c.EmptyReplyRetries != 0 {
		t.Fatalf("retry config not plumbed: %+v", c)
	}

	def := write("step-default.json", `{`+provider+`,"maxSteps":0}`)
	b, err := Setup(Params{Root: root, ConfigPath: def})
	if err != nil {
		t.Fatal(err)
	}
	defer b.Store.Close()
	if limit, limited := b.Cfg.EffectiveMaxSteps(); limited || limit != 0 {
		t.Fatalf("maxSteps=0 must be unlimited, got (%d, %v)", limit, limited)
	}
	if b.Cfg.StepReminderRemaining != 0 || b.Cfg.StepCapOverAction != "" || b.Cfg.StepCapExtendSteps != 0 ||
		b.Cfg.EarlyFinishAction != "" || b.Cfg.EmptyReplyRetries != nil || b.Cfg.MaxLLMAttempts != 0 {
		t.Fatalf("default step/retry values = %+v", b.Cfg)
	}
	zeroExtend := write("step-zero.json", `{`+provider+`,"stepCapExtendSteps":0}`)
	z, err := Setup(Params{Root: root, ConfigPath: zeroExtend})
	if err != nil {
		t.Fatal(err)
	}
	defer z.Store.Close()
	if z.Cfg.StepCapExtendSteps != 0 {
		t.Fatalf("explicit stepCapExtendSteps=0 must resolve to the default (0), got %d", z.Cfg.StepCapExtendSteps)
	}
}
