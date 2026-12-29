package session

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestTeamMembersAndMailbox(t *testing.T) {
	setTestHome(t, t.TempDir())
	s, err := New("team-mb-session")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	// Validate member names prevent traversal and bad characters.
	for _, bad := range []string{"", "../evil", "BadCase", "-lead", "a/b"} {
		if err := ValidateTeamMemberName(bad); err == nil {
			t.Errorf("expected invalid member name error for %q", bad)
		}
	}

	if err := s.UpsertTeamMember(TeamMember{
		Name:         "backend",
		Profile:      "coder",
		InvocationID: "inv-1",
		State:        TeamMemberRunning,
	}); err != nil {
		t.Fatal(err)
	}
	m, ok, err := s.GetTeamMember("backend")
	if err != nil || !ok || m.InvocationID != "inv-1" {
		t.Fatalf("unexpected member lookup: m=%+v ok=%v err=%v", m, ok, err)
	}

	if _, err := s.SendTeamMessage("backend", "frontend", "API response field renamed to total_cents"); err != nil {
		t.Fatal(err)
	}
	if _, err := s.SendTeamMessage("", "lead", "ready for review"); err != nil {
		t.Fatal(err)
	}

	feMsgs, err := s.ReadTeamMailbox("frontend")
	if err != nil || len(feMsgs) != 1 || feMsgs[0].From != "backend" {
		t.Fatalf("unexpected frontend mailbox: %+v err=%v", feMsgs, err)
	}
	leadMsgs, err := s.ReadTeamMailbox("")
	if err != nil || len(leadMsgs) != 1 || leadMsgs[0].Body != "ready for review" {
		t.Fatalf("unexpected lead mailbox: %+v err=%v", leadMsgs, err)
	}

	// Reject oversized body.
	if _, err := s.SendTeamMessage("lead", "backend", strings.Repeat("x", maxTeamMessageBytes+1)); err == nil {
		t.Fatal("expected oversized team message error")
	}

	// Tail cap retains only the latest maxTeamMailboxMessages and reports truncated=true.
	total := maxTeamMailboxMessages + 5
	for i := range total {
		if _, err := s.SendTeamMessage("lead", "worker", fmt.Sprintf("msg-%d", i)); err != nil {
			t.Fatal(err)
		}
	}
	tail, truncated, err := s.ReadTeamMailboxTail("worker")
	if err != nil {
		t.Fatal(err)
	}
	if !truncated || len(tail) != maxTeamMailboxMessages {
		t.Fatalf("truncated=%v len=%d want true/%d", truncated, len(tail), maxTeamMailboxMessages)
	}
	if tail[0].Body != "msg-5" || tail[len(tail)-1].Body != fmt.Sprintf("msg-%d", total-1) {
		t.Fatalf("unexpected tail range: first=%q last=%q", tail[0].Body, tail[len(tail)-1].Body)
	}
}

func TestReadTeamMailboxTailSkipsOversizedLine(t *testing.T) {
	setTestHome(t, t.TempDir())
	s, err := New("team-mb-oversized")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	mbDir := filepath.Join(s.familyDirLocked(), teamDirName, teamMailboxDir)
	if err := os.MkdirAll(mbDir, 0700); err != nil {
		t.Fatal(err)
	}
	early, err := json.Marshal(TeamMessage{From: "lead", To: "worker", Body: "early", Timestamp: nowRFC3339()})
	if err != nil {
		t.Fatal(err)
	}
	huge, err := json.Marshal(TeamMessage{From: "lead", To: "worker", Body: strings.Repeat("z", maxTeamMailboxBytes+1024), Timestamp: nowRFC3339()})
	if err != nil {
		t.Fatal(err)
	}
	late, err := json.Marshal(TeamMessage{From: "lead", To: "worker", Body: "late", Timestamp: nowRFC3339()})
	if err != nil {
		t.Fatal(err)
	}
	content := append(append(append(append([]byte{}, early...), '\n'), huge...), '\n')
	content = append(append(content, late...), '\n')
	if err := os.WriteFile(filepath.Join(mbDir, "worker.jsonl"), content, 0600); err != nil {
		t.Fatal(err)
	}

	tail, truncated, err := s.ReadTeamMailboxTail("worker")
	if err != nil {
		t.Fatalf("ReadTeamMailboxTail failed: %v", err)
	}
	if !truncated {
		t.Fatal("expected truncated=true when an oversized line is skipped")
	}
	if len(tail) != 1 || tail[0].Body != "late" {
		t.Fatalf("expected only trailing message after oversized line, got %+v", tail)
	}
}

func TestUpdateTeamMemberIfIgnoresStaleInvocation(t *testing.T) {
	setTestHome(t, t.TempDir())
	s, err := New("team-cas")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.UpsertTeamMember(TeamMember{Name: "alice", InvocationID: "inv-2", State: TeamMemberRunning}); err != nil {
		t.Fatal(err)
	}
	if err := s.UpdateTeamMemberIf("inv-1", TeamMember{Name: "alice", InvocationID: "inv-1", State: TeamMemberDone}); err != nil {
		t.Fatal(err)
	}
	m, _, _ := s.GetTeamMember("alice")
	if m.InvocationID != "inv-2" || m.State != TeamMemberRunning {
		t.Fatalf("stale update overwrote newer run: %+v", m)
	}
	if err := s.UpdateTeamMemberIf("inv-2", TeamMember{Name: "alice", InvocationID: "inv-2", State: TeamMemberDone}); err != nil {
		t.Fatal(err)
	}
	if m, _, _ := s.GetTeamMember("alice"); m.State != TeamMemberDone {
		t.Fatalf("matching update not applied: %+v", m)
	}
}

func TestReadTeamMailboxTailSkipsCorruptLine(t *testing.T) {
	setTestHome(t, t.TempDir())
	s, err := New("team-mb-corrupt")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if _, err := s.SendTeamMessage("lead", "worker", "first"); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(s.familyDirLocked(), teamDirName, teamMailboxDir, "worker.jsonl")
	f, err := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0600)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.WriteString(`{"from":"lead","to":"wor` + "\n"); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := s.SendTeamMessage("lead", "worker", "second"); err != nil {
		t.Fatal(err)
	}
	msgs, truncated, err := s.ReadTeamMailboxTail("worker")
	if err != nil {
		t.Fatalf("corrupt line must not fail the read: %v", err)
	}
	if !truncated || len(msgs) != 2 || msgs[0].Body != "first" || msgs[1].Body != "second" {
		t.Fatalf("expected both valid messages and truncated=true, got %+v truncated=%v", msgs, truncated)
	}
}

func TestSendTeamMessageCompactsFullMailbox(t *testing.T) {
	setTestHome(t, t.TempDir())
	s, err := New("team-mb-compact")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	body := strings.Repeat("x", maxTeamMessageBytes-16)
	n := maxTeamMailboxFileBytes/maxTeamMessageBytes + 20
	for i := range n {
		if _, err := s.SendTeamMessage("lead", "worker", fmt.Sprintf("%05d%s", i, body)); err != nil {
			t.Fatal(err)
		}
	}
	path := filepath.Join(s.familyDirLocked(), teamDirName, teamMailboxDir, "worker.jsonl")
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Size() > maxTeamMailboxFileBytes {
		t.Fatalf("mailbox file is %d bytes, over the %d cap", info.Size(), maxTeamMailboxFileBytes)
	}
	msgs, _, err := s.ReadTeamMailboxTail("worker")
	if err != nil || len(msgs) == 0 {
		t.Fatalf("read after compaction: %d msgs, %v", len(msgs), err)
	}
	if last := msgs[len(msgs)-1].Body; !strings.HasPrefix(last, fmt.Sprintf("%05d", n-1)) {
		t.Fatalf("newest message must survive compaction, got prefix %q", last[:5])
	}
	data, _ := os.ReadFile(path)
	for i, line := range strings.Split(strings.TrimSpace(string(data)), "\n") {
		var m TeamMessage
		if err := json.Unmarshal([]byte(line), &m); err != nil {
			t.Fatalf("line %d is not a whole message after compaction: %v", i, err)
		}
	}
}
