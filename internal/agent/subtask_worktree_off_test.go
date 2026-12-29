package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"nook/internal/approvalmode"
	"nook/internal/llm"
	"nook/internal/plugins"
	"nook/internal/tools"
)

func TestSubtaskWorktreeDisabledSpecAndPrompts(t *testing.T) {
	defs, prompt, _ := subtaskToolsAndPrompt(delegateProfileCoder, true, ToolDefs(), false, false)
	if !strings.Contains(prompt, "runs in the main working directory and edits files directly; keep_worktree is ignored") ||
		strings.Contains(prompt, "isolated temporary git worktree") || strings.Contains(prompt, "parent working tree is untouched") {
		t.Fatalf("worktree-off prompt lies or lacks main-root notice: %s", prompt)
	}
	for _, d := range defs {
		if d.Function.Name == tools.DelegateTool && !strings.Contains(d.Function.Description, "keep_worktree is ignored") {
			t.Fatalf("child delegate description not updated: %s", d.Function.Description)
		}
	}
	_, wtPrompt, _ := subtaskToolsAndPrompt(delegateProfileCoder, true, ToolDefs(), false, true)
	if !strings.Contains(wtPrompt, "isolated temporary git worktree") {
		t.Fatalf("worktree-on prompt lost isolation notice: %s", wtPrompt)
	}

	c := &Config{
		Exec:            &tools.Executor{Root: t.TempDir()},
		Tools:           ApplySubtaskWorktreeToolDescription(ToolDefs(), false),
		SubtaskWorktree: subtaskWorktreeBoolPtr(false),
	}
	openSubtaskTestSession(t, c)
	c.Client = testChildClient()
	spec, err := c.investigationSpec(c.Session, llm.ToolInvocation{}, nil, approvalIntent{}, nil, delegateProfileCoder, plugins.InvestigationHooks{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !spec.Writable || spec.WorktreeRoot != "" {
		t.Fatalf("worktree-off coder spec = Writable:%v WorktreeRoot:%q, want Writable:true WorktreeRoot:''", spec.Writable, spec.WorktreeRoot)
	}
}

func TestSubtaskWorktreeDisabledCoderEditsMainNonGitWorkspace(t *testing.T) {
	dir := t.TempDir() // deliberately NOT a git repository
	c := &Config{
		Exec:            &tools.Executor{Root: dir},
		Tools:           ApplySubtaskWorktreeToolDescription(ToolDefs(), false),
		Mode:            approvalmode.Auto,
		SubtaskWorktree: subtaskWorktreeBoolPtr(false),
	}
	openSubtaskTestSession(t, c)

	var childBody, parentFinalBody string
	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("del-main", tools.DelegateTool, `{"task":"write direct.txt","context":"","writable":true,"keep_worktree":true}`)
		case 1:
			childBody = req.body
			return 200, toolCallSSE("child-write", "write", `{"path":"direct.txt","content":"edited in main root\n"}`)
		case 2:
			return 200, textSSE("coder finished writing direct.txt")
		case 3:
			parentFinalBody = req.body
			return 200, textSSE("parent received coder report")
		default:
			return 500, "{}"
		}
	})
	defer srv.Close()
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128}

	ans, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "delegate direct edit"}})
	if err != nil || ans != "parent received coder report" {
		t.Fatalf("Run = (%q, %v)", ans, err)
	}
	got, err := os.ReadFile(filepath.Join(dir, "direct.txt"))
	if err != nil || string(got) != "edited in main root\n" {
		t.Fatalf("main workspace file = %q, err=%v", got, err)
	}
	if !strings.Contains(childBody, "runs in the main working directory and edits files directly; keep_worktree is ignored") {
		t.Fatalf("child system prompt did not state main-root execution: %s", childBody)
	}
	if strings.Contains(parentFinalBody, "[Worktree Summary]") {
		t.Fatalf("worktree summary emitted when worktree disabled: %s", parentFinalBody)
	}

	// Parent final request JSON stays valid.
	var reqPayload map[string]any
	if err := json.Unmarshal([]byte(parentFinalBody), &reqPayload); err != nil {
		t.Fatal(err)
	}
}

func subtaskWorktreeBoolPtr(b bool) *bool { return &b }

func TestSubtaskWorktreeDisabledRejectsTaskIDBeforeSpawn(t *testing.T) {
	c := &Config{
		Exec:            &tools.Executor{Root: t.TempDir()},
		Tools:           append(ToolDefs(), tools.TeamToolDefs()...),
		Mode:            approvalmode.Auto,
		SubtaskWorktree: subtaskWorktreeBoolPtr(false),
	}
	openSubtaskTestSession(t, c)
	_, _, _, _, err := c.delegate(context.Background(), llm.ToolInvocation{ID: "inv-taskid", ToolCallID: "c1", ToolName: tools.DelegateTool},
		`{"task":"work","context":"","writable":true,"task_id":"task-1"}`, approvalIntent{}, nil)
	if err == nil {
		t.Fatal("task_id with subtaskWorktree=false must be rejected")
	}
	if !strings.Contains(err.Error(), "subtaskWorktree=false") {
		t.Fatalf("task_id rejection error = %q, want mention of subtaskWorktree=false", err)
	}
}

func TestApplySubtaskWorktreeToolDescriptionIsCanonicalAndIdempotent(t *testing.T) {
	base := ToolDefs()
	for _, enabled := range []bool{false, true, false} {
		base = ApplySubtaskWorktreeToolDescription(base, enabled)
		base = ApplySubtaskWorktreeToolDescription(base, enabled)
		var got string
		for _, d := range base {
			if d.Function.Name == tools.DelegateTool {
				got = d.Function.Description
			}
		}
		if want := tools.DelegateToolDescription(enabled); got != want {
			t.Fatalf("worktreeEnabled=%v description is not canonical:\n got: %s\nwant: %s", enabled, got, want)
		}
	}
}
