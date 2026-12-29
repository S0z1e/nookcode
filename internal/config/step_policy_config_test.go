package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeStepPolicyConfigFile(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "runtime.json")
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestStepPolicyConfigLoadAndNilSemantics(t *testing.T) {
	f, err := LoadExplicit(writeStepPolicyConfigFile(t, `{}`))
	if err != nil {
		t.Fatal(err)
	}
	if f.StepReminderRemaining != nil || f.StepCapExtendSteps != nil || f.MaxLLMAttempts != nil ||
		f.EmptyReplyRetries != nil || f.StepCapOverAction != "" || f.EarlyFinishAction != "" {
		t.Fatalf("expected step/retry fields unset: %+v", f)
	}

	f, err = LoadExplicit(writeStepPolicyConfigFile(t, `{
		"stepReminderRemaining": 25,
		"stepCapOverAction": "extend",
		"stepCapExtendSteps": 15,
		"earlyFinishAction": "verify",
		"maxLLMAttempts": 1,
		"emptyReplyRetries": 0
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if f.StepReminderRemaining == nil || *f.StepReminderRemaining != 25 ||
		f.StepCapOverAction != "extend" || f.StepCapExtendSteps == nil || *f.StepCapExtendSteps != 15 || f.EarlyFinishAction != "verify" ||
		f.MaxLLMAttempts == nil || *f.MaxLLMAttempts != 1 ||
		f.EmptyReplyRetries == nil || *f.EmptyReplyRetries != 0 {
		t.Fatalf("unexpected loaded step/retry fields: %+v", f)
	}
}

func TestStepPolicyConfigValidationBounds(t *testing.T) {
	cases := []struct{ field, wantErr string }{
		{`"maxSteps": 0`, ""},
		{`"maxSteps": -1`, "maxSteps"},
		{`"stepReminderRemaining": 0`, ""},
		{`"stepReminderRemaining": 10000`, ""},
		{`"stepReminderRemaining": -1`, "stepReminderRemaining"},
		{`"stepReminderRemaining": 10001`, "stepReminderRemaining"},
		{`"stepCapOverAction": "wrapup"`, ""},
		{`"stepCapOverAction": "extend"`, ""},
		{`"stepCapOverAction": "remind"`, "stepCapOverAction"},
		{`"stepCapExtendSteps": 0`, ""},
		{`"stepCapExtendSteps": 1000`, ""},
		{`"stepCapExtendSteps": -1`, "stepCapExtendSteps"},
		{`"stepCapExtendSteps": 1001`, "stepCapExtendSteps"},
		{`"earlyFinishAction": "allow"`, ""},
		{`"earlyFinishAction": "verify"`, ""},
		{`"earlyFinishAction": "block"`, "earlyFinishAction"},
		{`"maxLLMAttempts": 1`, ""},
		{`"maxLLMAttempts": 20`, ""},
		{`"maxLLMAttempts": -1`, "maxLLMAttempts"},
		{`"maxLLMAttempts": 21`, "maxLLMAttempts"},
		{`"emptyReplyRetries": 0`, ""},
		{`"emptyReplyRetries": 5`, ""},
		{`"emptyReplyRetries": -1`, "emptyReplyRetries"},
		{`"emptyReplyRetries": 6`, "emptyReplyRetries"},
	}
	for _, tc := range cases {
		t.Run(strings.NewReplacer(`"`, "", `:`, ``).Replace(tc.field), func(t *testing.T) {
			_, err := LoadExplicit(writeStepPolicyConfigFile(t, `{`+tc.field+`}`))
			if tc.wantErr == "" && err != nil {
				t.Fatalf("LoadExplicit(%s) error = %v, want nil", tc.field, err)
			}
			if tc.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tc.wantErr)) {
				t.Fatalf("LoadExplicit(%s) error = %v, want containing %q", tc.field, err, tc.wantErr)
			}
		})
	}
}

func TestStepPolicyConfigMergeDeepClones(t *testing.T) {
	i1, i2, i3 := 7, 0, 12
	dst, src := &File{}, &File{
		StepReminderRemaining: &i1,
		StepCapOverAction:     "wrapup",
		StepCapExtendSteps:    &i3,
		EarlyFinishAction:     "verify",
		EmptyReplyRetries:     &i2,
	}
	Merge(dst, src)
	*src.StepReminderRemaining = 99
	*src.EmptyReplyRetries = 99
	*src.StepCapExtendSteps = 99
	src.StepCapOverAction = "extend"
	src.EarlyFinishAction = "allow"
	if dst.StepReminderRemaining == nil || *dst.StepReminderRemaining != 7 || dst.StepReminderRemaining == src.StepReminderRemaining ||
		dst.EmptyReplyRetries == nil || *dst.EmptyReplyRetries != 0 ||
		dst.StepCapOverAction != "wrapup" || dst.StepCapExtendSteps == nil || *dst.StepCapExtendSteps != 12 ||
		dst.StepCapExtendSteps == src.StepCapExtendSteps || dst.EarlyFinishAction != "verify" {
		t.Fatalf("Merge did not deep-clone step/retry fields: %+v", dst)
	}
	zero := 0
	Merge(dst, &File{StepCapExtendSteps: &zero})
	if dst.StepCapExtendSteps == nil || *dst.StepCapExtendSteps != 0 {
		t.Fatalf("explicit zero stepCapExtendSteps must override through pointer merge: %+v", dst)
	}
}
