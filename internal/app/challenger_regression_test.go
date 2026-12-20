package app

import (
	"context"
	"encoding/json"
	"os"
	"reflect"
	"strings"
	"testing"

	"nook/internal/agent"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

// TestRegressionIncrementalTailRepairParityWithSessionLoad verifies that
// syncHistoryAfterTurn produces the exact same History as session.Load
// (including RepairToolBatches ordering) when a tail contains interleaved
// non-turn-start user messages inside an open tool batch or out-of-order tool
// results.
func TestRegressionIncrementalTailRepairParityWithSessionLoad(t *testing.T) {
	cases := []struct {
		name string
		tail []llm.Message
	}{
		{
			name: "interleaved_user_inside_open_tool_batch",
			tail: []llm.Message{
				{
					Role: "assistant",
					ToolCalls: []llm.ToolCall{
						{ID: "c1", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{"path":"a"}`}},
						{ID: "c2", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{"path":"b"}`}},
					},
				},
				{Role: "tool", ToolCallID: "c1", Content: "res1"},
				{Role: "user", Kind: "image", Content: "[image]"},
				{Role: "tool", ToolCallID: "c2", Content: "res2"},
			},
		},
		{
			name: "out_of_order_tool_results",
			tail: []llm.Message{
				{
					Role: "assistant",
					ToolCalls: []llm.ToolCall{
						{ID: "c1", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{"path":"a"}`}},
						{ID: "c2", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{"path":"b"}`}},
					},
				},
				{Role: "tool", ToolCallID: "c2", Content: "res2"},
				{Role: "tool", ToolCallID: "c1", Content: "res1"},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("HOME", t.TempDir())
			t.Setenv("USERPROFILE", t.TempDir())
			root := t.TempDir()
			store, err := session.Open("reg-tail-"+tc.name, session.OpenOptions{Workspace: root})
			if err != nil {
				t.Fatal(err)
			}
			defer store.Close()

			task := llm.Message{Role: "user", Kind: "task", Content: "run"}
			if err := store.Append(task); err != nil {
				t.Fatal(err)
			}
			preInfo, err := os.Stat(store.Path)
			if err != nil {
				t.Fatal(err)
			}
			for _, m := range tc.tail {
				if err := store.Append(m); err != nil {
					t.Fatal(err)
				}
			}

			a := &App{Root: root, Store: store, History: []llm.Message{task}}
			r := &Runner{App: a, Print: func(string, ...any) {}}
			if err := r.syncHistoryAfterTurn(preInfo, nil, false); err != nil {
				t.Fatalf("syncHistoryAfterTurn: %v", err)
			}
			want, err := session.Load(store.ID)
			if err != nil {
				t.Fatalf("session.Load: %v", err)
			}
			if !reflect.DeepEqual(a.History, want) {
				gotJSON, _ := json.Marshal(a.History)
				wantJSON, _ := json.Marshal(want)
				t.Fatalf("incremental sync diverged from session.Load:\ngot:  %s\nwant: %s", gotJSON, wantJSON)
			}
		})
	}
}

// TestRegressionTurnContextAppendFailureClearsPersistedAttachments verifies that
// when Store.Append(userMsg) succeeds and Store.Append(turnContext) fails,
// persisted PendingImages/PendingFiles are cleared (preventing duplication on
// retry), History includes userMsg, pendingReminder stays intact, and Turns is
// not incremented.
func TestRegressionTurnContextAppendFailureClearsPersistedAttachments(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USERPROFILE", t.TempDir())
	root := t.TempDir()
	writeTestPNG(t, root, "pic.png")
	if err := os.WriteFile(root+"/note.txt", []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}
	store, err := session.Open("reg-tc-fail", session.OpenOptions{Workspace: root})
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	exec := &tools.Executor{Root: root, ImageInput: true}
	a := &App{
		Root:         root,
		Store:        store,
		ContextLimit: 10_000_000,
		Cfg: &agent.Config{
			Exec:         exec,
			Session:      store,
			ContextLimit: 10_000_000,
		},
	}
	if _, err := a.AttachImage("pic.png"); err != nil {
		t.Fatal(err)
	}
	if _, err := a.AttachFile("note.txt"); err != nil {
		t.Fatal(err)
	}
	// Oversized pendingReminder forces Store.Append(turnContext) to fail the
	// 4 MiB record limit right after Store.Append(userMsg) succeeds.
	a.pendingReminder = strings.Repeat("r", 4<<20)

	r := &Runner{App: a, Print: func(string, ...any) {}}
	r.runOnce(context.Background(), "describe both")

	if r.LastErr == nil || !strings.Contains(r.LastErr.Error(), "save turn context") {
		t.Fatalf("LastErr = %v, want save turn context error", r.LastErr)
	}
	if len(a.PendingImages) != 0 || len(a.PendingFiles) != 0 {
		t.Fatalf("attachments not cleared after userMsg persisted: images=%d files=%d", len(a.PendingImages), len(a.PendingFiles))
	}
	if r.Turns != 0 {
		t.Fatalf("Turns = %d, want 0 after failed turnContext append", r.Turns)
	}
	if a.pendingReminder == "" {
		t.Fatal("pendingReminder was cleared despite failed turnContext append")
	}
	if len(a.History) != 1 || a.History[0].Kind != "task" {
		t.Fatalf("History = %+v, want [userMsg]", a.History)
	}
	disk, err := session.Load(store.ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(disk) != 1 || disk[0].Kind != "task" {
		t.Fatalf("disk history = %+v, want [userMsg]", disk)
	}
}
