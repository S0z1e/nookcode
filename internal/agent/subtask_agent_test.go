package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"nook/internal/agentdef"
	"nook/internal/approvalmode"
	"nook/internal/llm"
	"nook/internal/tools"
)

var testAgents = []agentdef.Definition{
	{Name: "fixer", Description: "fixes", Prompt: "FIXER-PROMPT", Tools: []string{"read", "edit"}},
	{Name: "security", Description: "reviews", Prompt: "SECURITY-PROMPT", Tools: []string{"read", "grep", "lsp"}},
}

func childRequestTools(t *testing.T, body string) []string {
	t.Helper()
	var names []string
	for _, d := range decodeSubtaskRequest(t, body).Tools {
		names = append(names, d.Function.Name)
	}
	return names
}

// The child gets the type's prompt and only the tools both the type and the
// parent have.
func TestDelegateCustomAgent(t *testing.T) {
	srv, calls := scriptedServer(t, func(i int, _ scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("d1", tools.DelegateTool, `{"task":"check","context":"","agent":"security"}`)
		case 1:
			return 200, textSSE("[done] clean")
		default:
			return 200, textSSE("parent done")
		}
	})
	defer srv.Close()
	c := subtaskConfig(t)
	c.Agents = testAgents
	c.Tools = FilterDisabledTools(ToolDefs(), []string{"grep"})
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128}
	if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "go"}}); err != nil {
		t.Fatal(err)
	}
	child := (*calls)[1].body
	if !strings.Contains(child, "SECURITY-PROMPT") || !strings.Contains(child, "do not modify files") || !strings.Contains(child, "You started fresh") {
		t.Fatalf("child prompt = %s", child)
	}
	if got := strings.Join(childRequestTools(t, child), ","); got != "read,lsp" {
		t.Fatalf("child tools = %s", got)
	}
}

func TestDelegateCustomAgentRefusals(t *testing.T) {
	c := subtaskConfig(t)
	c.Agents = testAgents
	try := func(args string) error {
		t.Helper()
		_, _, _, _, err := c.delegate(context.Background(), llm.ToolInvocation{ID: "i", ToolCallID: "t", ToolName: tools.DelegateTool}, args, approvalIntent{}, nil)
		return err
	}
	for args, want := range map[string]string{
		`{"task":"x","context":"","agent":"nope"}`:                         "unknown agent",
		`{"task":"x","context":"","agent":"security","profile":"explore"}`: "not both",
		`{"task":"x","context":"","agent":"security","writable":true}`:     "read-only",
		`{"task":"x","context":"","agent":"fixer"}`:                        "requires writable=true",
	} {
		if err := try(args); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: err = %v, want %q", args, err, want)
		}
	}
	c.ToolMode = ToolModePlan
	if err := try(`{"task":"x","context":"","agent":"fixer","writable":true}`); err == nil || !strings.Contains(err.Error(), "read-only mode") {
		t.Fatalf("plan mode: err = %v", err)
	}
	c.ToolMode = ToolModeDefault
	c.Tools = FilterDisabledTools(ToolDefs(), []string{"read", "grep", "lsp"})
	if err := try(`{"task":"x","context":"","agent":"security"}`); err == nil || !strings.Contains(err.Error(), "no tool") {
		t.Fatalf("no tools: err = %v", err)
	}
}

// A writable project type edits inside a worktree and hands back a patch.
func TestDelegateWritableProjectAgentReturnsPatch(t *testing.T) {
	repo := initTestGitRepo(t)
	c := &Config{Exec: &tools.Executor{Root: repo, OutputDir: t.TempDir()}, Tools: ToolDefs(), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)
	dir := filepath.Join(repo, ".agents", "agents")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	body := "---\ndescription: greets\ntools: read, edit\n---\nGREETER-PROMPT\n"
	if err := os.WriteFile(filepath.Join(dir, "greeter.md"), []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	defs, errs := agentdef.Discover(repo, true)
	if len(errs) != 0 {
		t.Fatal(errs)
	}
	c.Agents = defs
	args, _ := json.Marshal(map[string]any{"task": "greet the team", "context": "", "agent": "greeter", "writable": true})
	srv, calls := scriptedServer(t, func(i int, _ scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("d1", tools.DelegateTool, string(args))
		case 1:
			return 200, toolCallSSE("e1", "edit", `{"path":"hello.txt","oldText":"hello world","newText":"hello team"}`)
		case 2:
			return 200, textSSE("[done] edited")
		default:
			return 200, textSSE("parent done")
		}
	})
	defer srv.Close()
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128}
	if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "go"}}); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(childRequestTools(t, (*calls)[1].body), ","); got != "read,edit" {
		t.Fatalf("child tools = %s", got)
	}
	r := savedSubtask(t, c)
	if r.Status != "completed" || !strings.Contains(r.Result, "hello.txt") || !strings.Contains(r.Result, ".patch") {
		t.Fatalf("receipt %+v", r)
	}
	if got, _ := os.ReadFile(filepath.Join(repo, "hello.txt")); string(got) != "hello world\n" {
		t.Fatalf("parent workspace changed: %q", got)
	}
}

func TestAgentDefinitionsAreProtected(t *testing.T) {
	root := t.TempDir()
	for _, p := range []string{".agents/agents/x.md", ".agents/agents"} {
		if !tools.IsProtectedWorkspacePath(root, p) {
			t.Errorf("%s is not protected", p)
		}
	}
}
