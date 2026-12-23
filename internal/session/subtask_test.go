package session

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"nook/internal/llm"
)

func TestSubtaskTranscriptFollowsParentArtifactLifetime(t *testing.T) {
	setTestHome(t, t.TempDir())
	parent, err := New("parent")
	if err != nil {
		t.Fatal(err)
	}
	defer parent.Close()
	child, err := parent.NewSubtask()
	if err != nil {
		t.Fatal(err)
	}
	defer child.Close()
	img := llm.Image{MediaType: "image/png", Data: base64.StdEncoding.EncodeToString([]byte("child image"))}
	if err := child.Append(llm.Message{Role: "user", Images: []llm.Image{img}}); err != nil {
		t.Fatal(err)
	}
	history, err := child.Load()
	if err != nil || len(history) != 1 || len(history[0].Images) != 1 {
		t.Fatalf("child history=%v err=%v", history, err)
	}
	blob := filepath.Join(imageBlobDir(), history[0].Images[0].Digest)
	now := time.Now()
	old := now.Add(-2 * artifactRetention)
	if err := os.Chtimes(blob, old, old); err != nil {
		t.Fatal(err)
	}
	if err := child.Close(); err != nil {
		t.Fatal(err)
	}
	sessions, err := List()
	if err != nil || len(sessions) != 1 || sessions[0].ID != parent.ID {
		t.Fatalf("session list=%v err=%v", sessions, err)
	}
	if err := RenameSession(child.ID, "renamed-child"); err == nil {
		t.Fatal("renamed a parent-owned transcript")
	}
	if err := parent.Rename("renamed-parent"); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(child.Path); err != nil {
		t.Fatal(err)
	}
	if report, err := PruneArtifacts(context.Background(), now); err != nil || report.DeletedBlobs != 0 {
		t.Fatalf("prune with live subtask: %+v err=%v", report, err)
	}
	if err := parent.Close(); err != nil {
		t.Fatal(err)
	}
	if err := DeleteSession(parent.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(child.Path); !os.IsNotExist(err) {
		t.Fatalf("subtask survived deletion: %v", err)
	}
	// The deleted parent is restorable, so its child's image stays referenced.
	if report, err := PruneArtifacts(context.Background(), now); err != nil || report.DeletedBlobs != 0 {
		t.Fatalf("prune with recoverable delete: %+v err=%v", report, err)
	}
	entries, err := ListTrash()
	if err != nil || len(entries) != 1 {
		t.Fatalf("trash entries = %+v, %v", entries, err)
	}
	if err := PurgeTrash(entries[0].ID); err != nil {
		t.Fatal(err)
	}
	if report, err := PruneArtifacts(context.Background(), now); err != nil || report.DeletedBlobs != 1 {
		t.Fatalf("prune after trash purge: %+v err=%v", report, err)
	}
}

func TestInterruptedSubtaskSettledOnceOnReopen(t *testing.T) {
	setTestHome(t, t.TempDir())
	store, err := New("parent")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	call := llm.ToolCall{ID: "call", Type: "function", Function: llm.FunctionCall{Name: "delegate", Arguments: "{}"}}
	inv := llm.ToolInvocation{ID: "inv", ToolCallID: call.ID, ToolName: call.Function.Name, OriginalArguments: "{}", Arguments: "{}"}
	if err := store.Append(llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{call}}); err != nil {
		t.Fatal(err)
	}
	if err := store.RecordInvocation(inv); err != nil {
		t.Fatal(err)
	}
	child, err := store.NewSubtask()
	if err != nil {
		t.Fatal(err)
	}
	transcript := child.Path
	// A legacy transcript may end at an assistant answer, even one whose
	// text looks like a terminal receipt for the right invocation.
	draft := SubtaskResult{Status: "completed", InvocationID: inv.ID, Transcript: transcript, Result: "partial answer"}
	if err := child.Append(llm.Message{Role: "assistant", Content: draft.Text()}); err != nil {
		t.Fatal(err)
	}
	if err := child.Close(); err != nil {
		t.Fatal(err)
	}
	if err := store.RecordSubtaskStart(inv, transcript); err != nil {
		t.Fatal(err)
	}
	check := func(want string) {
		t.Helper()
		history, err := Load(store.ID)
		if err != nil || len(history) != 2 {
			t.Fatalf("history=%+v err=%v", history, err)
		}
		m := history[1]
		var report SubtaskResult
		if err := json.Unmarshal([]byte(m.Content), &report); err != nil || report.Status != want || report.Result != "" || report.Transcript != transcript || m.InvocationID != inv.ID || m.ToolError != (want == "interrupted") {
			t.Fatalf("history result=%+v err=%v", m, err)
		}
	}
	check("pending")
	if err := store.Close(); err != nil {
		t.Fatal(err)
	}
	var size int64
	for i := range 2 {
		reopened, err := Open(store.ID, OpenOptions{Existing: true})
		if err != nil {
			t.Fatal(err)
		}
		check("interrupted")
		if err := reopened.Close(); err != nil {
			t.Fatal(err)
		}
		info, err := os.Stat(store.Path)
		if err != nil {
			t.Fatal(err)
		}
		if i == 1 && info.Size() != size {
			t.Fatal("second reopen appended another result")
		}
		size = info.Size()
	}
}

func TestFinalizedSubtaskRequiresMatchingCompleteRecord(t *testing.T) {
	setTestHome(t, t.TempDir())
	parent, err := New("parent")
	if err != nil {
		t.Fatal(err)
	}
	defer parent.Close()
	for _, status := range []string{"completed", "cancelled", "failed"} {
		t.Run(status, func(t *testing.T) {
			child, err := parent.NewSubtask()
			if err != nil {
				t.Fatal(err)
			}
			defer child.Close()
			report := SubtaskResult{InvocationID: "inv", Transcript: child.Path, Status: status, Result: "exact result"}
			invalid := report
			invalid.Result = strings.Repeat("x", MaxSubtaskResultBytes+1)
			if err := child.FinalizeSubtask(invalid); err == nil {
				t.Fatal("finalized an oversized result")
			}
			if err := child.FinalizeSubtask(report); err != nil {
				t.Fatal(err)
			}
			if history, err := child.Load(); err != nil || len(history) != 0 {
				t.Fatalf("internal marker entered child conversation: %v err=%v", history, err)
			}
			if err := child.Close(); err != nil {
				t.Fatal(err)
			}
			if got, err := parent.finalizedSubtask("other", child.Path); err != nil || got != nil {
				t.Fatalf("used another invocation's record: %v err=%v", got, err)
			}
			got, err := parent.finalizedSubtask(report.InvocationID, child.Path)
			if err != nil || got == nil || *got != report {
				t.Fatalf("finalized result=%v err=%v", got, err)
			}
			info, err := os.Stat(child.Path)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.Truncate(child.Path, info.Size()-8); err != nil {
				t.Fatal(err)
			}
			if got, err := parent.finalizedSubtask(report.InvocationID, child.Path); err != nil || got != nil {
				t.Fatalf("used a torn final record: %v err=%v", got, err)
			}
		})
	}
}
