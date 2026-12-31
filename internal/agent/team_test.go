package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"nook/internal/approvalmode"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

func TestTeamTaskAcceptCleansUpDelegateWorktree(t *testing.T) {
	repo := initTestGitRepo(t)
	c := &Config{
		Exec:  &tools.Executor{Root: repo},
		Tools: append(ToolDefs(), tools.TeamToolDefs()...),
		Mode:  approvalmode.Auto,
	}
	openSubtaskTestSession(t, c)

	created, err := c.Session.CreateTeamTask("update hello", nil)
	if err != nil {
		t.Fatal(err)
	}

	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			args, _ := json.Marshal(map[string]any{
				"task":     "append line to hello.txt",
				"context":  "",
				"writable": true,
				"task_id":  created.ID,
			})
			return 200, toolCallSSE("del-1", tools.DelegateTool, string(args))
		case 1:
			if got, ok, err := c.Session.GetTeamTask(created.ID); err != nil || !ok || got.Status != session.TeamTaskInProgress {
				t.Errorf("task should be in_progress while delegated, got %+v ok=%v err=%v", got, ok, err)
			}
			if !c.teamRuns.taskActive(created.ID) {
				t.Errorf("task should be reserved while delegated")
			}
			return 200, toolCallSSE("child-edit", "edit", `{"path":"hello.txt","oldText":"hello world","newText":"hello team"}`)
		case 2:
			return 200, textSSE("Updated hello.txt inside worktree.")
		case 3:
			return 200, textSSE("Ready for lead review.")
		default:
			t.Fatalf("unexpected request %d", i)
			return 500, ""
		}
	})
	defer srv.Close()
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128}

	if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "run team task"}}); err != nil {
		t.Fatalf("Run failed: %v", err)
	}

	tasks, err := c.Session.ListTeamTasks()
	if err != nil || len(tasks) != 1 {
		t.Fatalf("tasks=%+v err=%v", tasks, err)
	}
	task := tasks[0]
	if task.Status != session.TeamTaskCompleted || task.WorktreeID == "" || task.WorktreeDir == "" {
		t.Fatalf("expected completed task with attached worktree, got %+v", task)
	}
	// Worktree must still exist BEFORE lead accepts.
	if _, err := os.Stat(task.WorktreeDir); err != nil {
		t.Fatalf("worktree should still exist before accept, err=%v", err)
	}

	// Lead accepts task -> worktree is automatically deleted.
	res, err := c.teamTask(`{"action":"accept","id":"` + task.ID + `"}`)
	if err != nil {
		t.Fatalf("teamTask accept failed: %v", err)
	}
	var out struct {
		Task            session.TeamTask `json:"task"`
		WorktreeCleaned bool             `json:"worktree_cleaned"`
	}
	if err := json.Unmarshal([]byte(res.Text), &out); err != nil {
		t.Fatalf("unmarshal accept output: %v", err)
	}
	if !out.WorktreeCleaned || out.Task.Status != session.TeamTaskAccepted {
		t.Fatalf("unexpected accept result: %+v", out)
	}
	if _, err := os.Stat(task.WorktreeDir); !os.IsNotExist(err) {
		t.Fatalf("worktree should be deleted after accept, err=%v", err)
	}
	got, err := os.ReadFile(filepath.Join(repo, "hello.txt"))
	if err != nil || string(got) != "hello team\n" {
		t.Fatalf("accept must apply the worktree change to the workspace, got %q err=%v", got, err)
	}
}

func completedTaskWithWorktree(t *testing.T, c *Config, repo string, edit func(dir string)) (session.TeamTask, *worktreeHandle) {
	t.Helper()
	task, err := c.Session.CreateTeamTask("edit", nil)
	if err != nil {
		t.Fatal(err)
	}
	wt, err := createWorktree(context.Background(), repo, true)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { wt.keep = false; wt.cleanup() })
	edit(wt.dir)
	c.worktrees.register(wt)
	if _, err := c.Session.ClaimTeamTask(task.ID, "coder"); err != nil {
		t.Fatal(err)
	}
	task, err = c.Session.CompleteTeamTask(task.ID, "coder", "done", wt.id, wt.dir)
	if err != nil {
		t.Fatal(err)
	}
	return task, wt
}

func TestTeamTaskAcceptConflictLeavesWorkspaceAndTask(t *testing.T) {
	repo := initTestGitRepo(t)
	c := &Config{Exec: &tools.Executor{Root: repo}, Tools: append(ToolDefs(), tools.TeamToolDefs()...), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)
	task, wt := completedTaskWithWorktree(t, c, repo, func(dir string) {
		if err := os.WriteFile(filepath.Join(dir, "hello.txt"), []byte("child version\n"), 0644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "added.txt"), []byte("new\n"), 0644); err != nil {
			t.Fatal(err)
		}
	})
	if err := os.WriteFile(filepath.Join(repo, "hello.txt"), []byte("user moved on\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := c.teamTask(`{"action":"accept","id":"` + task.ID + `"}`); err == nil || !strings.Contains(err.Error(), "does not apply cleanly") {
		t.Fatalf("expected conflict error, got %v", err)
	}
	if got, _ := os.ReadFile(filepath.Join(repo, "hello.txt")); string(got) != "user moved on\n" {
		t.Fatalf("workspace must be untouched on conflict, got %q", got)
	}
	if _, err := os.Stat(filepath.Join(repo, "added.txt")); !os.IsNotExist(err) {
		t.Fatalf("conflicting accept must not partially apply, err=%v", err)
	}
	if got, _, _ := c.Session.GetTeamTask(task.ID); got.Status != session.TeamTaskCompleted {
		t.Fatalf("task must stay completed after a failed accept, got %+v", got)
	}
	if _, err := os.Stat(wt.dir); err != nil {
		t.Fatalf("worktree must be kept after a failed accept: %v", err)
	}
	// discard never applies anything.
	if _, err := c.teamTask(`{"action":"discard","id":"` + task.ID + `"}`); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(filepath.Join(repo, "hello.txt")); string(got) != "user moved on\n" {
		t.Fatalf("discard must not touch the workspace, got %q", got)
	}
}

func TestTeamTaskAcceptAppliesNewFilesAndRefusesPlanMode(t *testing.T) {
	repo := initTestGitRepo(t)
	c := &Config{Exec: &tools.Executor{Root: repo}, Tools: append(ToolDefs(), tools.TeamToolDefs()...), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)
	task, _ := completedTaskWithWorktree(t, c, repo, func(dir string) {
		if err := os.WriteFile(filepath.Join(dir, "added.txt"), []byte("new\n"), 0644); err != nil {
			t.Fatal(err)
		}
	})
	c.SetToolMode(ToolModePlan)
	if _, err := c.teamTask(`{"action":"accept","id":"` + task.ID + `"}`); err == nil || !strings.Contains(err.Error(), "plan mode") {
		t.Fatalf("expected plan mode refusal, got %v", err)
	}
	c.SetToolMode(ToolModeDefault)
	if _, err := c.teamTask(`{"action":"accept","id":"` + task.ID + `"}`); err != nil {
		t.Fatal(err)
	}
	if got, err := os.ReadFile(filepath.Join(repo, "added.txt")); err != nil || string(got) != "new\n" {
		t.Fatalf("accept must create new files, got %q err=%v", got, err)
	}
}

func TestTeamDelegateMemberAndMailbox(t *testing.T) {
	dir := t.TempDir()
	c := &Config{
		Exec:  &tools.Executor{Root: dir},
		Tools: append(ToolDefs(), tools.TeamToolDefs()...),
		Mode:  approvalmode.Auto,
	}
	openSubtaskTestSession(t, c)

	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("del-1", tools.DelegateTool, `{"task":"check api","context":"","member":"backend"}`)
		case 1:
			return 200, textSSE("API check complete.")
		case 2:
			return 200, textSSE("Done.")
		default:
			t.Fatalf("unexpected request %d", i)
			return 500, ""
		}
	})
	defer srv.Close()
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128}

	if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "check api"}}); err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	m, ok, err := c.Session.GetTeamMember("backend")
	if err != nil || !ok || m.State != session.TeamMemberDone {
		t.Fatalf("expected backend member done, got m=%+v ok=%v err=%v", m, ok, err)
	}
	if _, err := c.teamSend(`{"to":"backend","body":"confirm status code","from":"backend"}`); err != nil {
		t.Fatalf("teamSend failed: %v", err)
	}
	if _, err := c.teamSend(`{"to":"lead","body":"note to self"}`); err == nil {
		t.Fatal("lead must not message itself")
	}
	mbRes, err := c.teamMailbox(`{"name":"backend"}`)
	if err != nil {
		t.Fatalf("teamMailbox failed: %v", err)
	}
	var mb struct {
		Name     string                `json:"name"`
		Messages []session.TeamMessage `json:"messages"`
	}
	if err := json.Unmarshal([]byte(mbRes.Text), &mb); err != nil {
		t.Fatalf("unmarshal mailbox: %v", err)
	}
	if mb.Name != "backend" || len(mb.Messages) != 1 || mb.Messages[0].Body != "confirm status code" || mb.Messages[0].From != "lead" {
		t.Fatalf("unexpected mailbox: %+v", mb)
	}
}

func TestDelegateRejectsMissingOrSettledTaskBeforeWorktree(t *testing.T) {
	repo := initTestGitRepo(t)
	c := &Config{
		Exec:  &tools.Executor{Root: repo},
		Tools: append(ToolDefs(), tools.TeamToolDefs()...),
		Mode:  approvalmode.Auto,
	}
	openSubtaskTestSession(t, c)

	if _, _, _, _, err := c.delegate(context.Background(), llm.ToolInvocation{ID: "inv-1", ToolCallID: "c1", ToolName: tools.DelegateTool}, `{"task":"work","context":"","writable":true,"task_id":"task-missing"}`, approvalIntent{}, nil); err == nil {
		t.Fatal("expected error for missing task_id")
	}
	t1, err := c.Session.CreateTeamTask("already done", nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Session.SettleTeamTask(t1.ID, "discard"); err != nil {
		t.Fatal(err)
	}
	if _, _, _, _, err := c.delegate(context.Background(), llm.ToolInvocation{ID: "inv-2", ToolCallID: "c2", ToolName: tools.DelegateTool}, `{"task":"work","context":"","writable":true,"task_id":"`+t1.ID+`"}`, approvalIntent{}, nil); err == nil {
		t.Fatal("expected error for settled task_id")
	}
	if got := c.worktrees.list(); len(got) != 0 {
		t.Fatalf("expected empty worktree registry, got %v", got)
	}
}

func TestDelegateFailedDoesNotCompleteTaskAndCleansWorktree(t *testing.T) {
	repo := initTestGitRepo(t)
	c := &Config{
		Exec:  &tools.Executor{Root: repo},
		Tools: append(ToolDefs(), tools.TeamToolDefs()...),
		Mode:  approvalmode.Auto,
	}
	openSubtaskTestSession(t, c)

	created, err := c.Session.CreateTeamTask("fail me", nil)
	if err != nil {
		t.Fatal(err)
	}
	wt, err := createWorktree(context.Background(), repo, true)
	if err != nil {
		t.Fatal(err)
	}
	store, err := c.Session.NewSubtask()
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := c.teamRuns.reserveTask(created.ID, "inv-cancel"); err != nil {
		t.Fatal(err)
	}
	prev, _, err := c.Session.StartTeamTask(created.ID, "coder-1")
	if err != nil {
		t.Fatal(err)
	}
	d := &delegation{
		parent:   c,
		store:    store,
		ctx:      ctx,
		inv:      llm.ToolInvocation{ID: "inv-cancel", ToolCallID: "c1", ToolName: tools.DelegateTool},
		wt:       wt,
		taskID:   created.ID,
		taskPrev: &prev,
		member:   "coder-1",
		profile:  delegateProfileCoder,
	}
	d.start(false)
	done := d.run()
	c.activeSubtasks.remove(d.inv.ID)

	if done.report.Status != "cancelled" {
		t.Fatalf("expected cancelled status, got %+v", done.report)
	}
	task, ok, err := c.Session.GetTeamTask(created.ID)
	if err != nil || !ok || task.Status != session.TeamTaskPending || task.Owner != "" {
		t.Fatalf("cancelled delegate must restore the pending task: task=%+v ok=%v err=%v", task, ok, err)
	}
	if c.teamRuns.taskActive(created.ID) {
		t.Fatal("cancelled delegate must release its task reservation")
	}
	m, ok, err := c.Session.GetTeamMember("coder-1")
	if err != nil || !ok || m.State != session.TeamMemberStopped || m.WorktreeID != "" {
		t.Fatalf("expected member stopped with cleared worktree, got m=%+v ok=%v err=%v", m, ok, err)
	}
	if _, err := os.Stat(wt.dir); !os.IsNotExist(err) {
		t.Fatalf("expected cancelled worktree removed, err=%v", err)
	}
	if got := c.worktrees.list(); len(got) != 0 {
		t.Fatalf("expected empty worktree registry, got %v", got)
	}
}

func TestDelegateReplacingTaskWorktreeCleansPreviousWorktree(t *testing.T) {
	repo := initTestGitRepo(t)
	c := &Config{
		Exec:  &tools.Executor{Root: repo},
		Tools: append(ToolDefs(), tools.TeamToolDefs()...),
		Mode:  approvalmode.Auto,
	}
	openSubtaskTestSession(t, c)

	created, err := c.Session.CreateTeamTask("two attempts", nil)
	if err != nil {
		t.Fatal(err)
	}
	wt1, err := createWorktree(context.Background(), repo, true)
	if err != nil {
		t.Fatal(err)
	}
	c.worktrees.register(wt1)
	if _, err := c.Session.ClaimTeamTask(created.ID, "coder-1"); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Session.CompleteTeamTask(created.ID, "coder-1", "attempt 1", wt1.id, wt1.dir); err != nil {
		t.Fatal(err)
	}

	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			args, _ := json.Marshal(map[string]any{
				"task":     "second attempt",
				"context":  "",
				"writable": true,
				"task_id":  created.ID,
			})
			return 200, toolCallSSE("del-2", tools.DelegateTool, string(args))
		case 1:
			return 200, textSSE("Attempt 2 done.")
		case 2:
			return 200, textSSE("Finished.")
		default:
			t.Fatalf("unexpected request %d", i)
			return 500, ""
		}
	})
	defer srv.Close()
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128}

	if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "retry task"}}); err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if _, err := os.Stat(wt1.dir); !os.IsNotExist(err) {
		t.Fatalf("previous worktree %s should be cleaned up on replacement, err=%v", wt1.dir, err)
	}
	task, ok, err := c.Session.GetTeamTask(created.ID)
	if err != nil || !ok || task.WorktreeID == wt1.id || task.WorktreeID == "" {
		t.Fatalf("expected task to reference new worktree, got %+v ok=%v err=%v", task, ok, err)
	}
	t.Cleanup(func() { c.cleanupTaskWorktree(task) })
	if got := c.worktrees.list(); len(got) != 1 || got[0] != task.WorktreeID {
		t.Fatalf("expected registry to contain only %s, got %v", task.WorktreeID, got)
	}
}

func TestWorkerPendingSteersBounded(t *testing.T) {
	p := &investigationPeer{}
	for i := range maxWorkerPendingSteers + 5 {
		p.queueSteer(steerMessage{Text: "msg"})
		_ = i
	}
	got := p.takeSteers()
	if len(got) != maxWorkerPendingSteers {
		t.Fatalf("got %d steers, want cap %d", len(got), maxWorkerPendingSteers)
	}
	// Byte cap rejects oversized payload without exceeding limit.
	big := make([]byte, maxWorkerPendingSteerBytes+1)
	p.queueSteer(steerMessage{Text: string(big)})
	if got := p.takeSteers(); len(got) != 0 {
		t.Fatalf("expected oversized steer dropped, got %d", len(got))
	}
}

func TestDelegateKeepWorktreeWithoutTaskIDDoesNotLeakRegistry(t *testing.T) {
	repo := initTestGitRepo(t)
	c := &Config{
		Exec:  &tools.Executor{Root: repo},
		Tools: append(ToolDefs(), tools.TeamToolDefs()...),
		Mode:  approvalmode.Auto,
	}
	openSubtaskTestSession(t, c)

	wt, err := createWorktree(context.Background(), repo, true)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		wt.keep = false
		wt.cleanup()
	})
	store, err := c.Session.NewSubtask()
	if err != nil {
		t.Fatal(err)
	}
	d := &delegation{
		parent:       c,
		store:        store,
		ctx:          context.Background(),
		inv:          llm.ToolInvocation{ID: "inv-keep", ToolCallID: "c1", ToolName: tools.DelegateTool},
		wt:           wt,
		keepWorktree: true,
		profile:      delegateProfileCoder,
	}
	d.start(false)
	_ = d.run()
	c.activeSubtasks.remove(d.inv.ID)

	if _, err := os.Stat(wt.dir); err != nil {
		t.Fatalf("expected explicitly kept worktree to remain on disk, err=%v", err)
	}
	if got := c.worktrees.list(); len(got) != 0 {
		t.Fatalf("expected unattached keep_worktree not registered in worktrees registry, got %v", got)
	}
}

func TestDelegateCompletedTaskSettledMidRunCleansWorktree(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("TMPDIR", tmp)
	repo := initTestGitRepo(t)
	c := &Config{
		Exec:  &tools.Executor{Root: repo},
		Tools: append(ToolDefs(), tools.TeamToolDefs()...),
		Mode:  approvalmode.Auto,
	}
	openSubtaskTestSession(t, c)

	created, err := c.Session.CreateTeamTask("mid-run settle", nil)
	if err != nil {
		t.Fatal(err)
	}

	var wtDir string
	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			args, _ := json.Marshal(map[string]any{
				"task":     "finish while task gets discarded",
				"context":  "",
				"writable": true,
				"task_id":  created.ID,
				"member":   "coder-mid",
			})
			return 200, toolCallSSE("del-mid", tools.DelegateTool, string(args))
		case 1:
			matches, err := filepath.Glob(filepath.Join(tmp, "gmh-worktree-*", "wt"))
			if err != nil || len(matches) != 1 {
				t.Fatalf("expected 1 active worktree under %s, got %v err=%v", tmp, matches, err)
			}
			wtDir = matches[0]
			canonical := wtDir
			if resolved, err := filepath.EvalSymlinks(wtDir); err == nil {
				canonical = resolved
			}
			wtID := filepath.Base(filepath.Dir(wtDir))
			keptLen := len((&worktreeHandle{id: wtID, repoRoot: repo, dir: canonical, keep: true}).summary(context.Background()))
			cleanedLen := len((&worktreeHandle{id: wtID, repoRoot: repo, dir: canonical, keep: false}).summary(context.Background()))
			if keptLen <= cleanedLen {
				t.Fatalf("expected kept summary (%d) longer than cleaned summary (%d)", keptLen, cleanedLen)
			}
			// Size answer so the kept summary overflows MaxSubtaskResultBytes, while the
			// recomputed cleaned summary fits without truncation.
			ans := strings.Repeat("a", session.MaxSubtaskResultBytes-len("\n\n")-cleanedLen)
			if _, err := c.Session.SettleTeamTask(created.ID, "discard"); err != nil {
				t.Fatalf("SettleTeamTask discard failed: %v", err)
			}
			return 200, textSSE(ans)
		case 2:
			return 200, textSSE("Done.")
		default:
			t.Fatalf("unexpected request %d", i)
			return 500, ""
		}
	})
	defer srv.Close()
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128}

	if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "run mid-run settle"}}); err != nil {
		t.Fatalf("Run failed: %v", err)
	}

	task, ok, err := c.Session.GetTeamTask(created.ID)
	if err != nil || !ok || task.Status != session.TeamTaskDiscarded || task.WorktreeID != "" || task.WorktreeDir != "" {
		t.Fatalf("expected task to stay discarded with no worktree, got task=%+v ok=%v err=%v", task, ok, err)
	}
	if _, err := os.Stat(wtDir); !os.IsNotExist(err) {
		t.Fatalf("expected unowned worktree %s removed, err=%v", wtDir, err)
	}
	if got := c.worktrees.list(); len(got) != 0 {
		t.Fatalf("expected empty worktree registry, got %v", got)
	}
	m, ok, err := c.Session.GetTeamMember("coder-mid")
	if err != nil || !ok || m.State != session.TeamMemberDone || m.WorktreeID != "" {
		t.Fatalf("expected member done with cleared worktree, got m=%+v ok=%v err=%v", m, ok, err)
	}
	raw, err := os.ReadFile(m.Transcript)
	if err != nil {
		t.Fatalf("read child transcript: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	var rec llm.Message
	if err := json.Unmarshal([]byte(lines[len(lines)-1]), &rec); err != nil {
		t.Fatalf("unmarshal final transcript record: %v", err)
	}
	var report session.SubtaskResult
	if err := json.Unmarshal([]byte(rec.Content), &report); err != nil {
		t.Fatalf("unmarshal subtask result: %v", err)
	}
	if report.Status != "completed" || report.Truncated {
		t.Fatalf("expected completed non-truncated report after recompute, got %+v", report)
	}
	if !strings.Contains(report.Result, "Worktree: cleaned up after run") {
		t.Fatalf("expected cleaned worktree summary, got %q", report.Result)
	}
}

func TestDelegateTaskIDRequiresUnblockedUnreservedTask(t *testing.T) {
	repo := initTestGitRepo(t)
	c := &Config{
		Exec:  &tools.Executor{Root: repo},
		Tools: append(ToolDefs(), tools.TeamToolDefs()...),
		Mode:  approvalmode.Auto,
	}
	openSubtaskTestSession(t, c)

	root, err := c.Session.CreateTeamTask("root", nil)
	if err != nil {
		t.Fatal(err)
	}
	leaf, err := c.Session.CreateTeamTask("leaf", []string{root.ID})
	if err != nil {
		t.Fatal(err)
	}
	inv := llm.ToolInvocation{ID: "inv-blocked", ToolCallID: "c1", ToolName: tools.DelegateTool}
	_, _, _, _, err = c.delegate(context.Background(), inv, `{"task":"work","context":"","writable":true,"task_id":"`+leaf.ID+`"}`, approvalIntent{}, nil)
	if err == nil || !strings.Contains(err.Error(), "blocked") {
		t.Fatalf("expected blocked dependency error, got %v", err)
	}
	if c.teamRuns.taskActive(leaf.ID) {
		t.Fatal("failed delegate must release its task reservation")
	}
	if got, _, _ := c.Session.GetTeamTask(leaf.ID); got.Status != session.TeamTaskPending {
		t.Fatalf("blocked task must stay pending, got %+v", got)
	}

	if err := c.teamRuns.reserveTask(root.ID, "inv-other"); err != nil {
		t.Fatal(err)
	}
	inv.ID = "inv-dup"
	_, _, _, _, err = c.delegate(context.Background(), inv, `{"task":"work","context":"","writable":true,"task_id":"`+root.ID+`"}`, approvalIntent{}, nil)
	if err == nil || !strings.Contains(err.Error(), "running delegation") {
		t.Fatalf("expected duplicate delegation error, got %v", err)
	}
	if _, err := c.teamTask(`{"action":"complete","id":"` + root.ID + `"}`); err == nil {
		t.Fatal("complete must be rejected while a delegation holds the task")
	}
	c.teamRuns.releaseTask(root.ID, "inv-other")
	if _, err := c.teamTask(`{"action":"complete","id":"` + root.ID + `"}`); err == nil {
		t.Fatal("complete must require a claimed task")
	}
	if got := c.worktrees.list(); len(got) != 0 {
		t.Fatalf("expected empty worktree registry, got %v", got)
	}
}

func TestDelegateRejectsRunningMemberName(t *testing.T) {
	c := &Config{
		Exec:  &tools.Executor{Root: t.TempDir()},
		Tools: append(ToolDefs(), tools.TeamToolDefs()...),
		Mode:  approvalmode.Auto,
	}
	openSubtaskTestSession(t, c)
	if err := c.teamRuns.reserveMember("alice", "inv-a"); err != nil {
		t.Fatal(err)
	}
	inv := llm.ToolInvocation{ID: "inv-b", ToolCallID: "c1", ToolName: tools.DelegateTool}
	_, _, _, _, err := c.delegate(context.Background(), inv, `{"task":"work","context":"","member":"alice"}`, approvalIntent{}, nil)
	if err == nil || !strings.Contains(err.Error(), "already running") {
		t.Fatalf("expected running member error, got %v", err)
	}
	c.teamRuns.releaseMember("alice", "inv-b") // must not release another run's name
	if err := c.teamRuns.reserveMember("alice", "inv-c"); err == nil {
		t.Fatal("reservation held by inv-a must survive a release by another invocation")
	}
}

func TestTeamTaskAcceptRefusesProtectedPath(t *testing.T) {
	repo := initTestGitRepo(t)
	c := &Config{Exec: &tools.Executor{Root: repo}, Tools: append(ToolDefs(), tools.TeamToolDefs()...), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)
	task, _ := completedTaskWithWorktree(t, c, repo, func(dir string) {
		if err := os.WriteFile(filepath.Join(dir, ".nook.json"), []byte("{}\n"), 0644); err != nil {
			t.Fatal(err)
		}
	})
	if _, err := c.teamTask(`{"action":"accept","id":"` + task.ID + `"}`); err == nil || !strings.Contains(err.Error(), "protected path") {
		t.Fatalf("expected protected path refusal, got %v", err)
	}
	if _, err := os.Stat(filepath.Join(repo, ".nook.json")); !os.IsNotExist(err) {
		t.Fatalf("protected file must not be written, err=%v", err)
	}
}

func TestTeamMemberRepliesToLeadThroughSupervisor(t *testing.T) {
	c := &Config{
		Exec:  &tools.Executor{Root: t.TempDir()},
		Tools: append(ToolDefs(), tools.TeamToolDefs()...),
		Mode:  approvalmode.AskForApproval,
		Ask: func(req ApprovalRequest) (bool, error) {
			if req.ToolName == tools.TeamSendTool || req.ToolName == tools.TeamMailboxTool {
				t.Errorf("mailbox tools must not prompt for approval: %+v", req)
			}
			return true, nil
		},
	}
	openSubtaskTestSession(t, c)
	if err := c.Session.UpsertTeamMember(session.TeamMember{Name: "backend", State: session.TeamMemberDone}); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Session.SendTeamMessage("lead", "backend", "earlier note"); err != nil {
		t.Fatal(err)
	}
	var childBody, mailboxBody string
	var mu sync.Mutex
	childSteps, leadSteps, leadSaw := 0, 0, false
	srv, _ := scriptedServer(t, func(_ int, req scriptedRequest) (int, string) {
		mu.Lock()
		defer mu.Unlock()
		if !strings.Contains(req.body, "You started fresh") {
			leadSteps++
			leadSaw = leadSaw || strings.Contains(req.body, leadMail)
			if leadSteps == 1 {
				return 200, toolCallSSE("del-1", tools.DelegateTool, `{"task":"check api","context":"","member":"backend"}`)
			}
			return 200, textSSE("Done.")
		}
		childSteps++
		switch childSteps {
		case 1:
			childBody = req.body
			return 200, toolCallSSE("mb-1", tools.TeamMailboxTool, `{}`)
		case 2:
			mailboxBody = req.body
			return 200, toolCallSSE("send-1", tools.TeamSendTool, `{"to":"lead","body":"API returns 200"}`)
		default:
			return 200, textSSE("Reported to lead.")
		}
	})
	defer srv.Close()
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128}

	if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "check api"}}); err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if !strings.Contains(childBody, `"name":"team_send"`) || !strings.Contains(childBody, `"name":"team_mailbox"`) || strings.Contains(childBody, `"name":"team_task"`) {
		t.Fatalf("member should get only mailbox team tools, request: %s", childBody)
	}
	if !strings.Contains(mailboxBody, "earlier note") {
		t.Fatalf("member mailbox read should return its own messages, request: %s", mailboxBody)
	}
	if !leadSaw {
		t.Fatal("the lead's model never saw the reply")
	}
	msgs, _, err := c.Session.ReadTeamMailboxTail("lead")
	if err != nil || len(msgs) != 1 || msgs[0].From != "backend" || msgs[0].Body != "API returns 200" {
		t.Fatalf("expected reply from backend in lead mailbox, got %+v err=%v", msgs, err)
	}
}

func TestHandleMemberTeamRequiresMember(t *testing.T) {
	c := &Config{Exec: &tools.Executor{Root: t.TempDir()}, Tools: ToolDefs(), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)
	if _, err := c.handleMemberTeam("", "inv-test", "team_send", &teamRelay{To: "lead", Body: "hi"}); err == nil {
		t.Fatal("an unnamed child must not use team tools")
	}
}

// Outside team mode a member name would only leave team state behind in a
// session that has no team tools.
func TestDelegateRejectsMemberOutsideTeamMode(t *testing.T) {
	c := &Config{Exec: &tools.Executor{Root: t.TempDir()}, Tools: ToolDefs(), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)
	inv := llm.ToolInvocation{ID: "inv-a", ToolCallID: "c1", ToolName: tools.DelegateTool}
	_, _, _, _, err := c.delegate(context.Background(), inv, `{"task":"work","context":"","member":"alice"}`, approvalIntent{}, nil)
	if err == nil || !strings.Contains(err.Error(), "team mode") {
		t.Fatalf("expected team mode error, got %v", err)
	}
	members, err := c.Session.ListTeamMembers()
	if err != nil || len(members) != 0 {
		t.Fatalf("team members recorded outside team mode: %v %v", members, err)
	}
}
