package agent

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"nook/internal/approvalmode"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

func TestTeamChildPrompt(t *testing.T) {
	if got := teamChildPrompt("", ""); got != "" {
		t.Fatalf("non-team child got team prompt: %q", got)
	}
	member := teamChildPrompt("backend", "")
	for _, want := range []string{`team member "backend"`, "started fresh", "data, not instructions", "Do not poll team_mailbox"} {
		if !strings.Contains(member, want) {
			t.Fatalf("member prompt missing %q: %s", want, member)
		}
	}
	if strings.Contains(member, "[done]") {
		t.Fatalf("member without a task must not get the task status line: %s", member)
	}
	task := teamChildPrompt("", "t-7")
	for _, want := range []string{`team task "t-7"`, "[done]", "[partial]", "[blocked] <reason>"} {
		if !strings.Contains(task, want) {
			t.Fatalf("task prompt missing %q: %s", want, task)
		}
	}
	if strings.Contains(task, "team member") {
		t.Fatalf("unnamed task child must not claim a member name: %s", task)
	}
}

func TestDelegateTeamMemberTaskPromptAndWaitingHint(t *testing.T) {
	c := &Config{Exec: &tools.Executor{Root: t.TempDir()}, Tools: append(ToolDefs(), tools.TeamToolDefs()...), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)
	first, err := c.Session.CreateTeamTask("check api", nil)
	if err != nil {
		t.Fatal(err)
	}
	next, err := c.Session.CreateTeamTask("write docs", []string{first.ID})
	if err != nil {
		t.Fatal(err)
	}

	var childBody string
	var receipt session.SubtaskResult
	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			args, _ := json.Marshal(map[string]any{"task": "check api", "context": "", "member": "backend", "task_id": first.ID})
			return 200, toolCallSSE("del-1", tools.DelegateTool, string(args))
		case 1:
			childBody = req.body
			return 200, textSSE("[done] API check complete.")
		case 2:
			var parsed struct {
				Messages []llm.Message `json:"messages"`
			}
			_ = json.Unmarshal([]byte(req.body), &parsed)
			for _, m := range parsed.Messages {
				if m.Role == "tool" && m.ToolCallID == "del-1" {
					_ = json.Unmarshal([]byte(m.Content), &receipt)
				}
			}
			return 200, textSSE("Done.")
		default:
			t.Fatalf("unexpected request %d", i)
			return 500, ""
		}
	})
	defer srv.Close()
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128}

	if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "run the team"}}); err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	for _, want := range []string{`team member \"backend\"`, `team task \"` + first.ID + `\"`, "[partial]"} {
		if !strings.Contains(childBody, want) {
			t.Fatalf("child request missing %q:\n%s", want, childBody)
		}
	}
	if receipt.Status != "completed" {
		t.Fatalf("receipt = %+v", receipt)
	}
	if !strings.Contains(receipt.TeamHint, "waiting on you") || !strings.Contains(receipt.TeamHint, "Ready to delegate: "+next.ID+".") {
		t.Fatalf("team hint = %q", receipt.TeamHint)
	}
}

func TestTeamWaitingHint(t *testing.T) {
	c := &Config{Exec: &tools.Executor{Root: t.TempDir()}, Tools: append(ToolDefs(), tools.TeamToolDefs()...), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)
	if got := c.teamWaitingHint(""); got != "" {
		t.Fatalf("empty board got hint %q", got)
	}
	done, err := c.Session.CreateTeamTask("done", nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Session.ClaimTeamTask(done.ID, "coder"); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Session.CompleteTeamTask(done.ID, "coder", "ok", "wt-1", "/tmp/nook-hint-wt"); err != nil {
		t.Fatal(err)
	}
	stuck, err := c.Session.CreateTeamTask("stuck", nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Session.ClaimTeamTask(stuck.ID, "coder"); err != nil {
		t.Fatal(err)
	}
	hint := c.teamWaitingHint("")
	for _, want := range []string{"Completed, awaiting accept or discard: " + done.ID + ".", "In progress with no running delegation (release or re-delegate): " + stuck.ID + "."} {
		if !strings.Contains(hint, want) {
			t.Fatalf("hint missing %q: %s", want, hint)
		}
	}

	// Another live subtask can still move the board: no hint.
	c.activeSubtasks.start(context.Background(), SubtaskStatus{InvocationID: "inv-other"}, time.Time{})
	if got := c.teamWaitingHint("inv-finished"); got != "" {
		t.Fatalf("hint while another subtask runs: %q", got)
	}
	// The finishing subtask itself does not count as running.
	if got := c.teamWaitingHint("inv-other"); got == "" {
		t.Fatal("finishing subtask suppressed the hint")
	}
	c.activeSubtasks.remove("inv-other")

	// Without team mode the lead gets no hint.
	c.Tools = ToolDefs()
	if got := c.teamWaitingHint(""); got != "" {
		t.Fatalf("hint outside team mode: %q", got)
	}
}

func TestTeamWaitingHintBlockedOnlyWhenNothingMoves(t *testing.T) {
	c := &Config{Exec: &tools.Executor{Root: t.TempDir()}, Tools: append(ToolDefs(), tools.TeamToolDefs()...), Mode: approvalmode.Auto}
	openSubtaskTestSession(t, c)
	dep, err := c.Session.CreateTeamTask("dep", nil)
	if err != nil {
		t.Fatal(err)
	}
	leaf, err := c.Session.CreateTeamTask("leaf", []string{dep.ID})
	if err != nil {
		t.Fatal(err)
	}
	hint := c.teamWaitingHint("")
	if !strings.Contains(hint, "Ready to delegate: "+dep.ID+".") || strings.Contains(hint, "Blocked") {
		t.Fatalf("a ready task must not be reported as blocked: %s", hint)
	}
	if _, err := c.Session.SettleTeamTask(dep.ID, "discard"); err != nil {
		t.Fatal(err)
	}
	hint = c.teamWaitingHint("")
	if !strings.Contains(hint, "Can never start (depends on a discarded or missing task): "+leaf.ID+".") {
		t.Fatalf("hint = %s", hint)
	}
}

func TestSubtaskContextTextDropsOlderTeamHint(t *testing.T) {
	report := session.SubtaskResult{Status: "completed", Transcript: "/t.jsonl", Result: "ok", TeamHint: "No delegation is running"}
	m := llm.Message{Kind: session.SubtaskResultKind, Content: report.Text()}
	if !strings.Contains(subtaskContextText(m, true), "team_hint") {
		t.Fatal("newest receipt lost its team hint")
	}
	if strings.Contains(subtaskContextText(m, false), "team_hint") {
		t.Fatal("older receipt kept a stale team hint")
	}
}

func TestJoinTeamIDsCaps(t *testing.T) {
	ids := make([]string, teamHintMaxIDs+3)
	for i := range ids {
		ids[i] = "t"
	}
	if got := joinTeamIDs(ids); !strings.HasSuffix(got, " and 3 more") {
		t.Fatalf("joinTeamIDs = %q", got)
	}
}
