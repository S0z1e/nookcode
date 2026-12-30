package app

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"nook/internal/agent"
)

func TestSetupWiresSubtaskLimitsAndAgentTypes(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("OPENAI_API_KEY", "test-key")
	root := t.TempDir()
	cfg := `{"providers":{"p":{"apiKey":"$OPENAI_API_KEY","baseUrl":"https://api.example.com/v1","api":"chat","model":"m"}},
		"subtaskMaxSteps":{"coder":60},"subtaskTimeoutSeconds":900}`
	if err := os.MkdirAll(filepath.Join(home, ".nook"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(home, ".nook", "config.json"), []byte(cfg), 0o600); err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(root, ".agents", "agents")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "go-reviewer.md"), []byte("---\ndescription: Reviews Go\nprofile: reviewer\n---\nBe strict."), 0o644); err != nil {
		t.Fatal(err)
	}

	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()
	if a.Cfg.SubtaskMaxSteps != (agent.SubtaskSteps{Coder: 60}) || a.Cfg.SubtaskTimeout != 900*time.Second {
		t.Fatalf("limits = %+v %v", a.Cfg.SubtaskMaxSteps, a.Cfg.SubtaskTimeout)
	}
	if len(a.Cfg.SubagentTypes) != 1 || a.Cfg.SubagentTypes[0].Name != "go-reviewer" {
		t.Fatalf("agent types = %+v", a.Cfg.SubagentTypes)
	}
	if !strings.Contains(a.Cfg.System, "- go-reviewer (reviewer): Reviews Go") {
		t.Fatalf("system prompt lacks the agent listing:\n%s", a.Cfg.System)
	}

	untrusted, err := Setup(Params{WorkspaceTrust: "untrust", Root: root, MaxSteps: 5})
	if err != nil {
		t.Fatal(err)
	}
	defer untrusted.Store.Close()
	if len(untrusted.Cfg.SubagentTypes) != 0 || strings.Contains(untrusted.Cfg.System, "go-reviewer") {
		t.Fatal("an untrusted workspace loaded project agent types")
	}
}
