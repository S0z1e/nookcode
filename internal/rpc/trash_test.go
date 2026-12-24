package rpc

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"nook/internal/llm"
	"nook/internal/session"
)

func TestRPCTrashLifecycle(t *testing.T) {
	d, _, _, _ := startTestDriver(t, "auto", nil)
	defer d.quit(t)

	other, err := session.Open("trash-target", session.OpenOptions{})
	if err != nil {
		t.Fatalf("session.Open: %v", err)
	}
	if err := other.Append(llm.Message{Role: "user", Content: "to be trashed"}); err != nil {
		t.Fatalf("Append: %v", err)
	}
	other.Close()

	// Inject a corrupt entry so we verify RPC surfaces it too.
	corruptDir := filepath.Join(session.TrashDir(), "bad-entry")
	if err := os.MkdirAll(corruptDir, 0700); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}
	if err := os.WriteFile(filepath.Join(corruptDir, "manifest.json"), []byte("corrupt"), 0600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	d.query(t, "del", "delete_session", map[string]any{"session": "trash-target"})

	resp := d.query(t, "list", "list_trash", nil)
	raw, _ := json.Marshal(resp)
	var listData struct {
		Entries []trashRow `json:"entries"`
	}
	if err := json.Unmarshal(raw, &listData); err != nil {
		t.Fatalf("Unmarshal list_trash: %v", err)
	}
	if len(listData.Entries) != 2 {
		t.Fatalf("expected 2 trash entries, got %+v", listData.Entries)
	}
	var healthyID string
	var sawCorrupt bool
	for _, e := range listData.Entries {
		if e.ID == "bad-entry" && e.Corrupt {
			sawCorrupt = true
		} else if e.SessionID == "trash-target" && !e.Corrupt {
			healthyID = e.ID
		}
	}
	if !sawCorrupt || healthyID == "" {
		t.Fatalf("unexpected trash entries: %+v", listData.Entries)
	}

	// Restore healthy entry.
	d.query(t, "restore", "restore_trash", map[string]any{"trash_id": healthyID})

	// Purge corrupt entry.
	d.query(t, "purge", "purge_trash", map[string]any{"trash_id": "bad-entry"})

	// Purge expired (0).
	d.query(t, "exp", "purge_expired_trash", nil)
}
