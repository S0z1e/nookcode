package session

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"nook/internal/llm"
)

func TestDeleteArchivesToTrashAndRestore(t *testing.T) {
	setTestHome(t, t.TempDir())

	store, err := Open("alpha", OpenOptions{})
	if err != nil {
		t.Fatalf("Open(alpha): %v", err)
	}
	if err := store.Append(llm.Message{Role: "user", Content: "hello trash"}); err != nil {
		t.Fatalf("Append: %v", err)
	}
	if err := store.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	if err := DeleteSession("alpha"); err != nil {
		t.Fatalf("DeleteSession(alpha): %v", err)
	}

	// Invisible to normal session listing.
	sessions, err := List()
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if len(sessions) != 0 {
		t.Fatalf("expected 0 active sessions, got %d", len(sessions))
	}

	// Present in trash with non-zero bytes.
	trashed, err := ListTrash()
	if err != nil {
		t.Fatalf("ListTrash: %v", err)
	}
	if len(trashed) != 1 {
		t.Fatalf("expected 1 trash entry, got %d", len(trashed))
	}
	entry := trashed[0]
	if entry.SessionID != "alpha" || entry.Corrupt || entry.Bytes <= 0 {
		t.Fatalf("unexpected trash entry: %+v", entry)
	}

	// Restore brings the session back and removes the trash entry.
	restoredID, err := RestoreTrash(entry.ID)
	if err != nil {
		t.Fatalf("RestoreTrash: %v", err)
	}
	if restoredID != "alpha" {
		t.Fatalf("restoredID = %q, want alpha", restoredID)
	}
	msgs, err := Load("alpha")
	if err != nil {
		t.Fatalf("Load(alpha): %v", err)
	}
	if len(msgs) != 1 || msgs[0].Content != "hello trash" {
		t.Fatalf("unexpected restored messages: %+v", msgs)
	}
	trashed, err = ListTrash()
	if err != nil {
		t.Fatalf("ListTrash after restore: %v", err)
	}
	if len(trashed) != 0 {
		t.Fatalf("expected 0 trash entries after restore, got %d", len(trashed))
	}
}

func TestRestoreTrashConflictLeavesNoPartialState(t *testing.T) {
	setTestHome(t, t.TempDir())

	store, err := Open("conflict", OpenOptions{})
	if err != nil {
		t.Fatalf("Open(conflict): %v", err)
	}
	if err := store.Append(llm.Message{Role: "user", Content: "old version"}); err != nil {
		t.Fatalf("Append: %v", err)
	}
	store.Close()

	if err := DeleteSession("conflict"); err != nil {
		t.Fatalf("DeleteSession: %v", err)
	}
	trashed, err := ListTrash()
	if err != nil || len(trashed) != 1 {
		t.Fatalf("ListTrash: %v, len=%d", err, len(trashed))
	}
	trashID := trashed[0].ID

	// Create a new session with the same ID.
	store2, err := Open("conflict", OpenOptions{})
	if err != nil {
		t.Fatalf("Open(conflict) 2: %v", err)
	}
	if err := store2.Append(llm.Message{Role: "user", Content: "new version"}); err != nil {
		t.Fatalf("Append 2: %v", err)
	}
	store2.Close()

	// Restore must fail without overwriting the existing session or leaving orphaned .operations data.
	if _, err := RestoreTrash(trashID); err == nil {
		t.Fatalf("expected conflict error on RestoreTrash, got nil")
	}

	// Existing session untouched.
	msgs, err := Load("conflict")
	if err != nil || len(msgs) != 1 || msgs[0].Content != "new version" {
		t.Fatalf("existing session corrupted: %+v, err=%v", msgs, err)
	}
	// Trash entry still intact.
	trashed, err = ListTrash()
	if err != nil || len(trashed) != 1 || trashed[0].Corrupt {
		t.Fatalf("trash entry damaged after conflict: %+v, err=%v", trashed, err)
	}
	// No orphaned .operations/<nonce>.data.
	if _, err := os.Lstat(filepath.Join(Dir(), ".operations", trashID+".data")); !os.IsNotExist(err) {
		t.Fatalf("expected no orphaned operation data, got err=%v", err)
	}
}

func TestArchiveTrashCrashRecoveryIdempotency(t *testing.T) {
	setTestHome(t, t.TempDir())

	store, err := Open("crashy", OpenOptions{})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if err := store.Append(llm.Message{Role: "user", Content: "crash recovery test payload"}); err != nil {
		t.Fatalf("Append: %v", err)
	}
	store.Close()

	m, err := sessionManifest("crashy")
	if err != nil {
		t.Fatalf("sessionManifest: %v", err)
	}
	op, err := prepareOperation("delete", "crashy", "", m)
	if err != nil {
		t.Fatalf("prepareOperation: %v", err)
	}
	if err := reconcileOperation(op, true); err != nil {
		t.Fatalf("reconcileOperation: %v", err)
	}

	// Simulate crash AFTER data/ was moved to TrashDir/<nonce>/data, BEFORE manifest.json was written.
	entryDir := filepath.Join(TrashDir(), op.Nonce)
	if err := os.MkdirAll(entryDir, 0700); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}
	if err := os.Rename(filepath.Join(Dir(), operationData(op)), filepath.Join(entryDir, "data")); err != nil {
		t.Fatalf("Rename: %v", err)
	}

	// Recovery should complete archiveTrash without writing Bytes: 0.
	if _, err := recoverOperations("crashy"); err != nil {
		t.Fatalf("recoverOperations: %v", err)
	}
	trashed, err := ListTrash()
	if err != nil || len(trashed) != 1 {
		t.Fatalf("ListTrash: %v, len=%d", err, len(trashed))
	}
	if trashed[0].Bytes <= 0 {
		t.Fatalf("expected non-zero Bytes after crash recovery, got %d", trashed[0].Bytes)
	}
	firstDeletedAt := trashed[0].DeletedAt
	firstBytes := trashed[0].Bytes

	// Calling archiveTrash again must preserve existing manifest Bytes and DeletedAt.
	if err := archiveTrash(op); err != nil {
		t.Fatalf("second archiveTrash: %v", err)
	}
	trashed2, err := ListTrash()
	if err != nil || len(trashed2) != 1 {
		t.Fatalf("ListTrash 2: %v, len=%d", err, len(trashed2))
	}
	if trashed2[0].Bytes != firstBytes || !trashed2[0].DeletedAt.Equal(firstDeletedAt) {
		t.Fatalf("archiveTrash overwrote manifest: got (%d, %v), want (%d, %v)",
			trashed2[0].Bytes, trashed2[0].DeletedAt, firstBytes, firstDeletedAt)
	}
}

func TestTrashCorruptAndPurgeAndExpiry(t *testing.T) {
	setTestHome(t, t.TempDir())

	// Create two sessions and delete them.
	for _, id := range []string{"s-old", "s-new"} {
		st, err := Open(id, OpenOptions{})
		if err != nil {
			t.Fatalf("Open(%s): %v", id, err)
		}
		_ = st.Append(llm.Message{Role: "user", Content: "msg " + id})
		st.Close()
		if err := DeleteSession(id); err != nil {
			t.Fatalf("DeleteSession(%s): %v", id, err)
		}
	}

	// Inject a corrupt trash entry.
	corruptDir := filepath.Join(TrashDir(), "corrupt-entry")
	if err := os.MkdirAll(corruptDir, 0700); err != nil {
		t.Fatalf("MkdirAll corrupt: %v", err)
	}
	if err := os.WriteFile(filepath.Join(corruptDir, "manifest.json"), []byte("{not-json"), 0600); err != nil {
		t.Fatalf("WriteFile corrupt: %v", err)
	}

	list, err := ListTrash()
	if err != nil {
		t.Fatalf("ListTrash: %v", err)
	}
	if len(list) != 3 {
		t.Fatalf("expected 3 trash entries (2 healthy + 1 corrupt), got %d", len(list))
	}
	var oldID, newID string
	var sawCorrupt bool
	for _, e := range list {
		if e.ID == "corrupt-entry" {
			if !e.Corrupt {
				t.Fatalf("expected corrupt-entry to have Corrupt=true")
			}
			sawCorrupt = true
		} else if e.SessionID == "s-old" {
			oldID = e.ID
		} else if e.SessionID == "s-new" {
			newID = e.ID
		}
	}
	if !sawCorrupt || oldID == "" || newID == "" {
		t.Fatalf("missing expected entries in ListTrash: %+v", list)
	}

	// Backdate s-old manifest by 31 days.
	oldManifestPath := filepath.Join(TrashDir(), oldID, "manifest.json")
	raw, err := os.ReadFile(oldManifestPath)
	if err != nil {
		t.Fatalf("ReadFile old manifest: %v", err)
	}
	var m trashManifest
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	m.DeletedAt = time.Now().UTC().Add(-(TrashTTL + 24*time.Hour))
	updated, _ := json.Marshal(m)
	if err := os.WriteFile(oldManifestPath, updated, 0600); err != nil {
		t.Fatalf("WriteFile backdated manifest: %v", err)
	}

	// PurgeExpiredTrash removes only s-old, keeping s-new and corrupt-entry.
	purged, reclaimed, err := PurgeExpiredTrash(time.Now())
	if err != nil {
		t.Fatalf("PurgeExpiredTrash: %v", err)
	}
	if purged != 1 || reclaimed <= 0 {
		t.Fatalf("PurgeExpiredTrash = (%d, %d), want (1, >0)", purged, reclaimed)
	}

	// Corrupt entry can be purged manually.
	if err := PurgeTrash("corrupt-entry"); err != nil {
		t.Fatalf("PurgeTrash(corrupt-entry): %v", err)
	}

	// Only s-new remains.
	list, err = ListTrash()
	if err != nil {
		t.Fatalf("ListTrash final: %v", err)
	}
	if len(list) != 1 || list[0].ID != newID {
		t.Fatalf("expected only %s remaining, got %+v", newID, list)
	}
}

func TestRetentionPreservesTrashedSessionImagesUntilExpired(t *testing.T) {
	setTestHome(t, t.TempDir())

	// Create an image blob older than 7 days.
	digest := strings.Repeat("a", 64)
	blobDir := imageBlobDir()
	if err := os.MkdirAll(blobDir, 0700); err != nil {
		t.Fatalf("MkdirAll blobDir: %v", err)
	}
	blobPath := filepath.Join(blobDir, digest)
	if err := os.WriteFile(blobPath, []byte("fake-image-bytes"), 0600); err != nil {
		t.Fatalf("WriteFile blob: %v", err)
	}
	oldTime := time.Now().Add(-10 * 24 * time.Hour)
	if err := os.Chtimes(blobPath, oldTime, oldTime); err != nil {
		t.Fatalf("Chtimes: %v", err)
	}

	// Reference the image in a session, then delete (trash) the session.
	st, err := Open("img-sess", OpenOptions{})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if err := st.Append(llm.Message{Role: "user", Content: digest}); err != nil {
		t.Fatalf("Append: %v", err)
	}
	st.Close()
	if err := DeleteSession("img-sess"); err != nil {
		t.Fatalf("DeleteSession: %v", err)
	}

	// PruneArtifacts must NOT delete the blob while the session is in trash.
	report, err := PruneArtifacts(context.Background(), time.Now())
	if err != nil {
		t.Fatalf("PruneArtifacts (active trash): %v", err)
	}
	if report.DeletedBlobs != 0 {
		t.Fatalf("expected 0 deleted blobs while in trash, got %d", report.DeletedBlobs)
	}
	if _, err := os.Stat(blobPath); err != nil {
		t.Fatalf("expected blob to still exist: %v", err)
	}

	// Advance time past TrashTTL (31 days): PruneArtifacts should purge expired trash AND reclaim the blob.
	future := time.Now().Add(TrashTTL + 24*time.Hour)
	report, err = PruneArtifacts(context.Background(), future)
	if err != nil {
		t.Fatalf("PruneArtifacts (expired trash): %v", err)
	}
	if report.PurgedTrash != 1 || report.DeletedBlobs != 1 {
		t.Fatalf("expected PurgedTrash=1, DeletedBlobs=1, got %+v", report)
	}
	if _, err := os.Stat(blobPath); !os.IsNotExist(err) {
		t.Fatalf("expected blob to be deleted after trash expiry, got err=%v", err)
	}
}
