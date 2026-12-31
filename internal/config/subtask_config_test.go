package config

import (
	"strings"
	"testing"
)

func TestSubtaskLimitsParseMergeAndValidate(t *testing.T) {
	dir := t.TempDir()
	global, err := LoadExplicit(write(t, dir, "global.json", `{"subtaskMaxSteps":{"explore":30,"coder":60},"subtaskTimeoutSeconds":900}`))
	if err != nil {
		t.Fatal(err)
	}
	project, err := LoadExplicit(write(t, dir, "project.json", `{"subtaskMaxSteps":{"coder":120}}`))
	if err != nil {
		t.Fatal(err)
	}
	before := *global.SubtaskMaxSteps.Coder
	Merge(global, project)
	steps := global.SubtaskMaxSteps
	if steps == nil || steps.Explore == nil || *steps.Explore != 30 || steps.Reviewer != nil || *steps.Coder != 120 {
		t.Fatalf("merged steps = %+v", steps)
	}
	if global.SubtaskTimeoutSeconds == nil || *global.SubtaskTimeoutSeconds != 900 {
		t.Fatalf("timeout = %v", global.SubtaskTimeoutSeconds)
	}
	*project.SubtaskMaxSteps.Coder = 7
	if *global.SubtaskMaxSteps.Coder != 120 || before != 60 {
		t.Fatal("merge must clone, not alias, the source values")
	}

	for literal, want := range map[string]string{
		`{"subtaskMaxSteps":{"explore":0}}`:      "subtaskMaxSteps.explore must be between 1 and 500",
		`{"subtaskMaxSteps":{"reviewer":501}}`:   "subtaskMaxSteps.reviewer must be between 1 and 500",
		`{"subtaskMaxSteps":{"tester":5}}`:       "unknown field",
		`{"subtaskTimeoutSeconds":5}`:            "subtaskTimeoutSeconds must be between 30",
		`{"subtaskMaxSteps":{"coder":"twenty"}}`: "cannot unmarshal",
	} {
		if _, err := LoadExplicit(write(t, t.TempDir(), "config.json", literal)); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s error = %v, want %q", literal, err, want)
		}
	}
}
