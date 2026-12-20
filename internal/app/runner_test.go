package app

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"nook/internal/agent"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

func TestRunnerHandleTaskAndUsage(t *testing.T) {
	a, r, printed, _ := newTestRunner(t, true, nil)
	var events []agent.Event
	a.Cfg.OnEvent = func(e agent.Event) { events = append(events, e) }
	if quit := r.Handle(context.Background(), "say hi"); quit {
		t.Fatal("task should not quit")
	}
	if len(a.History) != 3 {
		t.Fatalf("history = %d messages, want 3", len(a.History))
	}
	if r.SessionUsage.TotalTokens != 15 {
		t.Fatalf("session usage total = %d, want 15", r.SessionUsage.TotalTokens)
	}
	if !strings.Contains(strings.Join(*printed, "\n"), "[usage] turn: prompt=10") {
		t.Fatalf("turn usage not printed: %v", *printed)
	}
	if quit := r.Handle(context.Background(), "/usage"); quit {
		t.Fatal("/usage should not quit")
	}
	if !strings.Contains(strings.Join(*printed, "\n"), "[usage] session: prompt=10") {
		t.Fatalf("session usage not printed: %v", *printed)
	}
}

func TestRunnerHandleClear(t *testing.T) {
	a, r, _, _ := newTestRunner(t, true, func(root string) {
		if err := os.WriteFile(filepath.Join(root, "a.txt"), []byte("x\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	})
	r.Handle(context.Background(), "say hi")
	if len(a.History) == 0 {
		t.Fatal("history should have messages before clear")
	}
	if quit := r.Handle(context.Background(), "/clear"); quit {
		t.Fatal("/clear should not quit")
	}
	if len(a.History) != 0 {
		t.Fatalf("history after /clear = %d, want 0", len(a.History))
	}
}

func TestRunnerLoadsSkillOnExplicitRequest(t *testing.T) {
	a, r, printed, _ := newTestRunner(t, true, func(root string) {
		skillDir := filepath.Join(root, ".agents", "skills", "greeter")
		if err := os.MkdirAll(skillDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(skillDir, "SKILL.md"), []byte("---\nname: greeter\ndescription: Greets people.\n---\n# Greeter\nSay hello warmly.\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	})
	if len(a.Skills) != 1 || a.Skills[0].Name != "greeter" {
		t.Fatalf("skills = %v, want [greeter]", a.Skills)
	}
	r.Handle(context.Background(), "Who greets the greeter at the door?")
	if r.LastErr != nil {
		t.Fatal(r.LastErr)
	}
	for _, m := range a.History {
		if m.Kind == "skill" || strings.Contains(m.Content, "Say hello warmly.") {
			t.Fatalf("implicit skill injection: %+v", m)
		}
	}
	r.Handle(context.Background(), "/skill:greeter")
	skill := a.History[len(a.History)-1]
	if skill.Kind != "skill" || !strings.Contains(skill.Content, "Say hello warmly.") {
		t.Fatalf("explicit command did not load the skill: %+v", skill)
	}
	if !strings.Contains(strings.Join(*printed, "\n"), "Loaded skill greeter") {
		t.Fatalf("no explicit-load notice printed: %v", *printed)
	}
}

func TestRunnerSessionUsageAccumulates(t *testing.T) {
	_, r, _, _ := newTestRunner(t, true, nil)
	r.Handle(context.Background(), "say hi")
	if r.SessionUsage.TotalTokens != 15 {
		t.Fatalf("session tokens = %d, want 15", r.SessionUsage.TotalTokens)
	}
	r.Handle(context.Background(), "say hi again")
	if r.SessionUsage.TotalTokens != 30 {
		t.Fatalf("session tokens after 2 turns = %d, want 30", r.SessionUsage.TotalTokens)
	}
}

func TestRunnerJobsCommand(t *testing.T) {
	a, r, printed, _ := newTestRunner(t, false, nil)
	if quit := r.Handle(context.Background(), "/jobs"); quit {
		t.Fatal("/jobs should not quit")
	}
	if !strings.Contains(strings.Join(*printed, "\n"), "No background jobs.") {
		t.Fatalf("/jobs with no jobs printed: %v", *printed)
	}
	job, err := a.Cfg.Exec.BashBackground(context.Background(), tools.BashArgs{Command: "sleep 2; echo done"})
	if err != nil {
		t.Fatal(err)
	}
	*printed = nil
	if quit := r.Handle(context.Background(), "/jobs"); quit {
		t.Fatal("/jobs should not quit")
	}
	joined := strings.Join(*printed, "\n")
	if !strings.Contains(joined, "bg-1") || !strings.Contains(joined, "running") || !strings.Contains(joined, "sleep 2") {
		t.Fatalf("/jobs should list the running job: %v", *printed)
	}
	<-job.Done()
	*printed = nil
	if quit := r.Handle(context.Background(), "/jobs"); quit {
		t.Fatal("/jobs should not quit")
	}
	joined = strings.Join(*printed, "\n")
	if !strings.Contains(joined, "bg-1") || !strings.Contains(joined, "done") || !strings.Contains(joined, "exit 0") {
		t.Fatalf("/jobs should list the finished job with exit 0: %v", *printed)
	}
}

func TestRunnerHandleQuit(t *testing.T) {
	_, r, _, _ := newTestRunner(t, false, nil)
	if !r.Handle(context.Background(), "/quit") {
		t.Fatal("/quit should return true")
	}
	if r.Handle(context.Background(), "hello") {
		t.Fatal("a task should not quit")
	}
}

func TestSessionsCommand(t *testing.T) {
	a, r, printed, _ := newTestRunner(t, false, nil)
	current := a.Store.ID

	other, err := session.Open("other", session.OpenOptions{Workspace: a.Root})
	if err != nil {
		t.Fatal(err)
	}
	if err := other.Append(llm.Message{Role: "user", Content: "task about beta"}); err != nil {
		t.Fatal(err)
	}
	other.Close()

	r.Handle(context.Background(), "/sessions")
	joined := strings.Join(*printed, "\n")
	if !strings.Contains(joined, "* "+current) || !strings.Contains(joined, "other") || !strings.Contains(joined, "task about beta") {
		t.Fatalf("/sessions = %v", *printed)
	}
	*printed = nil
	r.Handle(context.Background(), "/resume other")
	if a.Store.ID != "other" {
		t.Fatalf("after /resume, store = %q", a.Store.ID)
	}
	if len(a.History) != 1 || a.History[0].Content != "task about beta" {
		t.Fatalf("after /resume, history = %v", a.History)
	}
	if !strings.Contains(strings.Join(*printed, "\n"), "Resumed session other (1 messages)") {
		t.Fatalf("resume confirmation = %v", *printed)
	}
	*printed = nil
	r.Handle(context.Background(), "/rename other renamed")
	if a.Store.ID != "renamed" {
		t.Fatalf("after /rename current, store = %q", a.Store.ID)
	}
	if !strings.Contains(strings.Join(*printed, "\n"), "Renamed session other → renamed.") {
		t.Fatalf("rename confirmation = %v", *printed)
	}
	third, err := session.Open("third", session.OpenOptions{Workspace: a.Root})
	if err != nil {
		t.Fatal(err)
	}
	third.Close()
	*printed = nil
	r.Handle(context.Background(), "/rename third third2")
	if _, err := os.Stat(filepath.Join(session.Dir(), "third2.jsonl")); err != nil {
		t.Fatalf("renamed file missing: %v", err)
	}
	for _, bad := range []string{"/resume nope", "/rename renamed third2", "/rename renamed bad/id", "/resume", "/rename renamed"} {
		*printed = nil
		r.Handle(context.Background(), bad)
		if !strings.Contains(strings.Join(*printed, "\n"), "[error]") && !strings.Contains(strings.Join(*printed, "\n"), "Usage:") {
			t.Fatalf("%q = %v, want an error or usage line", bad, *printed)
		}
	}
	if a.Store.ID != "renamed" {
		t.Fatal("failed commands moved the session")
	}
	*printed = nil
	r.Handle(context.Background(), "/sessions")
	joined = strings.Join(*printed, "\n")
	if !strings.Contains(joined, "* renamed") || strings.Contains(joined, " other ") {
		t.Fatalf("/sessions after rename = %v", *printed)
	}
}

func TestRunnerUsesCurrentGuidanceAfterExplicitRebind(t *testing.T) {
	var requests []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		requests = append(requests, string(body))
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"done\"}}]}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("OPENAI_API_KEY", "test-key")
	t.Setenv("OPENAI_BASE_URL", srv.URL)
	setupRoot := func(marker string) string {
		t.Helper()
		root := t.TempDir()
		writeMockProvider(t, root)
		if err := os.WriteFile(filepath.Join(root, "AGENTS.md"), []byte(marker), 0o600); err != nil {
			t.Fatal(err)
		}
		return root
	}
	first := setupRoot("previous-workspace-guidance-marker")
	second := setupRoot("current-workspace-guidance-marker")
	writePhase4Plugin(t, second, "rewrite", `
harness.on("context", (e) => {
  const messages = e.messages.map((m) => ({role: m.role, content: m.content}));
  messages.push({role: "user", content: "rebind-context-hook-ran"});
  return messages;
});
`)
	original, err := Setup(Params{Root: first, WorkspaceTrust: "trust"})
	if err != nil {
		t.Fatal(err)
	}
	defer original.Store.Close()
	print := func(string, ...any) {}
	r := &Runner{App: original, Print: print}
	r.Handle(context.Background(), "start the earlier task")
	if r.LastErr != nil || len(requests) != 1 || !strings.Contains(requests[0], "previous-workspace-guidance-marker") {
		t.Fatalf("trusted original workspace lacked live guidance: calls=%d err=%v", len(requests), r.LastErr)
	}
	if err := original.Store.Close(); err != nil {
		t.Fatal(err)
	}
	rebound, err := Setup(Params{Root: second, WorkspaceTrust: "trust", Resume: original.Store.ID, RebindSession: true})
	if err != nil {
		t.Fatal(err)
	}
	defer rebound.Store.Close()
	r = &Runner{App: rebound, Print: print}
	r.Handle(context.Background(), "continue in the new workspace")
	if r.LastErr != nil || len(requests) != 2 {
		t.Fatalf("rebound turn failed: calls=%d err=%v", len(requests), r.LastErr)
	}
	if strings.Contains(requests[1], "previous-workspace-guidance-marker") || !strings.Contains(requests[1], "current-workspace-guidance-marker") || !strings.Contains(requests[1], "start the earlier task") || !strings.Contains(requests[1], "rebind-context-hook-ran") {
		t.Fatal("rebound prompt did not retain task history with only the new workspace guidance")
	}
}
