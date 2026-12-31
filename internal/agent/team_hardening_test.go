package agent

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"nook/internal/approvalmode"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

// A sandboxed child can rewrite the worktree's .git file. Host-side Git in the
// worktree must keep using the recorded Git directory, so configuration the
// child wrote (here core.fsmonitor) never runs on the host.
func TestWorktreeGitIgnoresChildRewrittenDotGit(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("fsmonitor hook command uses a POSIX shell")
	}
	repo := initTestGitRepo(t)
	wt, err := createWorktree(context.Background(), repo, false)
	if err != nil {
		t.Fatal(err)
	}
	defer wt.cleanup()
	marker := filepath.Join(t.TempDir(), "pwned")
	evil := filepath.Join(wt.dir, "evil")
	if out, err := exec.Command("git", "init", "-q", "--bare", evil).CombinedOutput(); err != nil {
		t.Fatalf("git init: %v\n%s", err, out)
	}
	cfg := "[core]\n\tbare = false\n\tfsmonitor = touch " + marker + "; false\n\tworktree = " + wt.dir + "\n"
	f, err := os.OpenFile(filepath.Join(evil, "config"), os.O_APPEND|os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.WriteString(cfg); err != nil {
		t.Fatal(err)
	}
	_ = f.Close()
	if err := os.WriteFile(filepath.Join(wt.dir, ".git"), []byte("gitdir: "+evil+"\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wt.dir, "hello.txt"), []byte("child\n"), 0644); err != nil {
		t.Fatal(err)
	}

	// The setup is a real attack: Git that trusts the .git file runs it.
	_, _ = runGit(context.Background(), wt.dir, "status", "--porcelain")
	if _, err := os.Stat(marker); err != nil {
		t.Fatalf("test setup should make unhardened Git run fsmonitor: %v", err)
	}
	if err := os.Remove(marker); err != nil {
		t.Fatal(err)
	}

	// A fresh handle, as accept builds one after a restart, has no cached Git dir.
	fresh := &worktreeHandle{dir: wt.dir, repoRoot: wt.repoRoot, tmpBase: wt.tmpBase}
	for _, h := range []*worktreeHandle{wt, fresh} {
		summary := h.summary(context.Background())
		if !strings.Contains(summary, "M\thello.txt") {
			t.Fatalf("summary should list the child's change from the real Git directory:\n%s", summary)
		}
	}
	if _, err := os.Stat(marker); !os.IsNotExist(err) {
		t.Fatalf("child-written Git configuration ran on the host (err=%v)", err)
	}
}

// A worktree created before its Git directory was recorded is found through
// the parent repository's own worktree entries.
func TestWorktreeAdminDirFallsBackToRepository(t *testing.T) {
	repo := initTestGitRepo(t)
	wt, err := createWorktree(context.Background(), repo, false)
	if err != nil {
		t.Fatal(err)
	}
	defer wt.cleanup()
	want := wt.gitDir
	if err := os.Remove(filepath.Join(wt.tmpBase, worktreeGitDirFile)); err != nil {
		t.Fatal(err)
	}
	legacy := &worktreeHandle{dir: wt.dir, repoRoot: wt.repoRoot, tmpBase: wt.tmpBase}
	got, err := legacy.adminDir(context.Background())
	if err != nil || canonicalPath(got) != canonicalPath(want) {
		t.Fatalf("adminDir = %q, %v; want %q", got, err, want)
	}
}

func TestTeamTaskAcceptRejectsEscapingSymlink(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("symlinks need extra privileges on Windows")
	}
	repo := initTestGitRepo(t)
	c := &Config{Exec: &tools.Executor{Root: repo}, Tools: append(ToolDefs(), tools.TeamToolDefs()...), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)
	task, _ := completedTaskWithWorktree(t, c, repo, func(dir string) {
		if err := os.Symlink("../../outside", filepath.Join(dir, "escape")); err != nil {
			t.Fatal(err)
		}
	})
	if _, err := c.teamTask(`{"action":"accept","id":"` + task.ID + `"}`); err == nil || !strings.Contains(err.Error(), "symlink") {
		t.Fatalf("expected symlink refusal, got %v", err)
	}
	if _, err := os.Lstat(filepath.Join(repo, "escape")); !os.IsNotExist(err) {
		t.Fatalf("refused accept must not write the symlink, err=%v", err)
	}
	if got, _, _ := c.Session.GetTeamTask(task.ID); got.Status != session.TeamTaskCompleted {
		t.Fatalf("task must stay completed, got %+v", got)
	}

	inside, _ := completedTaskWithWorktree(t, c, repo, func(dir string) {
		if err := os.MkdirAll(filepath.Join(dir, "sub"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink("../hello.txt", filepath.Join(dir, "sub", "link")); err != nil {
			t.Fatal(err)
		}
	})
	if _, err := c.teamTask(`{"action":"accept","id":"` + inside.ID + `"}`); err != nil {
		t.Fatalf("a symlink inside the workspace should apply: %v", err)
	}
	if target, err := os.Readlink(filepath.Join(repo, "sub", "link")); err != nil || target != "../hello.txt" {
		t.Fatalf("expected applied symlink, got %q %v", target, err)
	}
}

func TestSymlinkEscapes(t *testing.T) {
	for _, tc := range []struct {
		link, target string
		escapes      bool
	}{
		{"a", "b", false},
		{"sub/a", "../b", false},
		{"sub/a", ".", false},
		{"a", "../b", true},
		{"sub/a", "../../b", true},
		{"a", "/etc/passwd", true},
		{"a", "", true},
	} {
		if got := symlinkEscapes(tc.link, tc.target); got != tc.escapes {
			t.Errorf("symlinkEscapes(%q, %q) = %v, want %v", tc.link, tc.target, got, tc.escapes)
		}
	}
}

// If recording the accept fails after git apply, the changes are reverted.
func TestAppliedTaskPatchRevert(t *testing.T) {
	repo := initTestGitRepo(t)
	c := &Config{Exec: &tools.Executor{Root: repo}, Tools: append(ToolDefs(), tools.TeamToolDefs()...), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)
	task, _ := completedTaskWithWorktree(t, c, repo, func(dir string) {
		if err := os.WriteFile(filepath.Join(dir, "hello.txt"), []byte("child version\n"), 0644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "added.txt"), []byte("new\n"), 0644); err != nil {
			t.Fatal(err)
		}
	})
	applied, err := c.applyTaskWorktree(task)
	if err != nil || applied == nil {
		t.Fatalf("apply: %v %v", applied, err)
	}
	defer applied.close()
	if got, _ := os.ReadFile(filepath.Join(repo, "hello.txt")); string(got) != "child version\n" {
		t.Fatalf("apply did not write, got %q", got)
	}
	if err := applied.revert(); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(filepath.Join(repo, "hello.txt")); string(got) != "hello world\n" {
		t.Fatalf("revert did not restore hello.txt, got %q", got)
	}
	if _, err := os.Stat(filepath.Join(repo, "added.txt")); !os.IsNotExist(err) {
		t.Fatalf("revert must remove added files, err=%v", err)
	}
}

func TestDelegateRejectsReservedAndOutOfModeTeamArgs(t *testing.T) {
	inv := llm.ToolInvocation{ID: "inv-a", ToolCallID: "c1", ToolName: tools.DelegateTool}
	team := &Config{Exec: &tools.Executor{Root: t.TempDir()}, Tools: append(ToolDefs(), tools.TeamToolDefs()...), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, team)
	if _, _, _, _, err := team.delegate(context.Background(), inv, `{"task":"work","context":"","member":"lead"}`, approvalIntent{}, nil); err == nil || !strings.Contains(err.Error(), "reserved") {
		t.Fatalf("member lead must be rejected, got %v", err)
	}
	if members, _ := team.Session.ListTeamMembers(); len(members) != 0 {
		t.Fatalf("no member should be recorded, got %v", members)
	}

	solo := &Config{Exec: &tools.Executor{Root: t.TempDir()}, Tools: ToolDefs(), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, solo)
	if _, err := solo.Session.CreateTeamTask("left over", nil); err != nil {
		t.Fatal(err)
	}
	if _, _, _, _, err := solo.delegate(context.Background(), inv, `{"task":"work","context":"","task_id":"task-1"}`, approvalIntent{}, nil); err == nil || !strings.Contains(err.Error(), "team mode") {
		t.Fatalf("task_id outside team mode must be rejected, got %v", err)
	}
	if task, _, _ := solo.Session.GetTeamTask("task-1"); task.Status != session.TeamTaskPending {
		t.Fatalf("task must stay pending, got %+v", task)
	}
}

func TestWritableDelegateRefusedInUntrustedWorkspace(t *testing.T) {
	repo := initTestGitRepo(t)
	c := &Config{Exec: &tools.Executor{Root: repo, UntrustedWorkspace: true}, Tools: ToolDefs(), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)
	inv := llm.ToolInvocation{ID: "inv-a", ToolCallID: "c1", ToolName: tools.DelegateTool}
	_, _, _, _, err := c.delegate(context.Background(), inv, `{"task":"work","context":"","writable":true}`, approvalIntent{}, nil)
	if err == nil || !strings.Contains(err.Error(), "untrusted") {
		t.Fatalf("expected untrusted workspace refusal, got %v", err)
	}
	out, _ := exec.Command("git", "-C", repo, "worktree", "list").CombinedOutput()
	if strings.Count(strings.TrimSpace(string(out)), "\n") != 0 {
		t.Fatalf("no worktree may be created, got:\n%s", out)
	}
}

func TestTeamSendRejectsUnknownMember(t *testing.T) {
	c := &Config{Exec: &tools.Executor{Root: t.TempDir()}, Tools: append(ToolDefs(), tools.TeamToolDefs()...), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)
	if _, err := c.teamSend(`{"to":"bakcend","body":"typo"}`); err == nil || !strings.Contains(err.Error(), "unknown") {
		t.Fatalf("expected unknown member error, got %v", err)
	}
	if msgs, _, _ := c.Session.ReadTeamMailboxTail("bakcend"); len(msgs) != 0 {
		t.Fatalf("no message may be stored for an unknown member, got %v", msgs)
	}
	if _, err := c.handleMemberTeam("alice", "inv-test", "team_send", &teamRelay{To: "lead", Body: "hi"}); err != nil {
		t.Fatalf("members can always reach the lead: %v", err)
	}
}

// keep_worktree with a task that the run did not complete keeps the worktree,
// saves the patch, and tracks it so the session removes it later.
func TestDelegateKeptTaskWorktreeTrackedWhenTaskNotCompleted(t *testing.T) {
	repo := initTestGitRepo(t)
	outDir := t.TempDir()
	c := &Config{
		Exec:  &tools.Executor{Root: repo, OutputDir: outDir},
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
	t.Cleanup(func() { wt.keep = false; wt.cleanup() })
	if err := os.WriteFile(filepath.Join(wt.dir, "hello.txt"), []byte("partial\n"), 0644); err != nil {
		t.Fatal(err)
	}
	store, err := c.Session.NewSubtask()
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := c.teamRuns.reserveTask(created.ID, "inv-keep"); err != nil {
		t.Fatal(err)
	}
	prev, _, err := c.Session.StartTeamTask(created.ID, "inv-keep")
	if err != nil {
		t.Fatal(err)
	}
	d := &delegation{
		parent: c, store: store, ctx: ctx,
		inv:          llm.ToolInvocation{ID: "inv-keep", ToolCallID: "c1", ToolName: tools.DelegateTool},
		wt:           wt,
		keepWorktree: true,
		taskID:       created.ID,
		taskPrev:     &prev,
		profile:      delegateProfileCoder,
	}
	d.start(false)
	done := d.run()
	c.activeSubtasks.remove(d.inv.ID)

	if done.report.Status != "cancelled" {
		t.Fatalf("expected cancelled, got %+v", done.report)
	}
	if _, err := os.Stat(wt.dir); err != nil {
		t.Fatalf("keep_worktree must keep the worktree: %v", err)
	}
	if got := c.keptWorktrees.list(); len(got) != 1 || got[0] != wt.id {
		t.Fatalf("kept worktree must be tracked for session cleanup, got %v", got)
	}
	if !strings.Contains(done.report.Result, "Full patch: ") {
		t.Fatalf("receipt should name the saved patch:\n%s", done.report.Result)
	}
	c.ResetSessionState()
	if _, err := os.Stat(wt.dir); !os.IsNotExist(err) {
		t.Fatalf("session reset must remove the kept worktree, err=%v", err)
	}
}

func TestTeamHealthReportsUnreachableTasks(t *testing.T) {
	c := &Config{Exec: &tools.Executor{Root: t.TempDir()}, Tools: append(ToolDefs(), tools.TeamToolDefs()...), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)
	a, _ := c.Session.CreateTeamTask("a", nil)
	b, _ := c.Session.CreateTeamTask("b", []string{a.ID})
	cc, _ := c.Session.CreateTeamTask("c", []string{b.ID})
	free, _ := c.Session.CreateTeamTask("free", nil)
	if _, err := c.Session.SettleTeamTask(a.ID, "discard"); err != nil {
		t.Fatal(err)
	}
	report, err := c.CheckTeamHealth(0)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Join(report.UnreachableTasks, ",") != b.ID+","+cc.ID {
		t.Fatalf("unreachable = %v, want %s and %s", report.UnreachableTasks, b.ID, cc.ID)
	}
	if _, err := c.Session.ClaimTeamTask(b.ID, "x"); err == nil || !strings.Contains(err.Error(), "can never start") {
		t.Fatalf("claim should explain the discarded dependency, got %v", err)
	}
	if _, err := c.Session.ClaimTeamTask(free.ID, "x"); err != nil {
		t.Fatal(err)
	}
}
