package session

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestDeleteSessionArchivesToTrashAndRestores(t *testing.T) {
	setTestHome(t, t.TempDir())
	s, err := New("gone")
	if err != nil {
		t.Fatal(err)
	}
	writeMsgs(t, s, "task to delete")
	if err := s.Audit(map[string]string{"kind": "test"}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.ArchiveCopy("gone-pre-compact-120000"); err != nil {
		t.Fatal(err)
	}
	s.Close()

	if err := DeleteSession("gone"); err != nil {
		t.Fatalf("DeleteSession: %v", err)
	}
	if _, err := os.Stat(filepath.Join(Dir(), "gone.jsonl")); !os.IsNotExist(err) {
		t.Fatalf("transcript still visible after delete: %v", err)
	}
	entries, err := ListTrash()
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 || entries[0].SessionID != "gone" || entries[0].Artifacts == 0 || entries[0].Bytes == 0 {
		t.Fatalf("trash entries = %+v", entries)
	}

	if err := RestoreTrash(entries[0].ID); err != nil {
		t.Fatalf("RestoreTrash: %v", err)
	}
	data, err := os.ReadFile(filepath.Join(Dir(), "gone.jsonl"))
	if err != nil {
		t.Fatalf("transcript not restored: %v", err)
	}
	if !strings.Contains(string(data), "task to delete") {
		t.Fatalf("restored transcript lost content: %s", data)
	}
	if _, err := os.Stat(filepath.Join(Dir(), "gone-audit.jsonl")); err != nil {
		t.Fatalf("audit sidecar not restored: %v", err)
	}
	if entries, err := ListTrash(); err != nil || len(entries) != 0 {
		t.Fatalf("trash after restore = %+v, %v", entries, err)
	}

	// A second delete can be purged for good.
	if err := DeleteSession("gone"); err != nil {
		t.Fatal(err)
	}
	entries, err = ListTrash()
	if err != nil || len(entries) != 1 {
		t.Fatalf("trash entries = %+v, %v", entries, err)
	}
	if err := PurgeTrash(entries[0].ID); err != nil {
		t.Fatalf("PurgeTrash: %v", err)
	}
	if _, err := os.Stat(filepath.Join(Dir(), "gone.jsonl")); !os.IsNotExist(err) {
		t.Fatalf("purged session reappeared: %v", err)
	}
	if entries, _ := ListTrash(); len(entries) != 0 {
		t.Fatalf("trash after purge = %+v", entries)
	}
	if err := RestoreTrash("does-not-exist"); err == nil {
		t.Fatal("restoring an unknown entry should fail")
	}
}

func TestRestoreTrashRefusesToOverwrite(t *testing.T) {
	setTestHome(t, t.TempDir())
	s, err := New("dup")
	if err != nil {
		t.Fatal(err)
	}
	writeMsgs(t, s, "first incarnation")
	s.Close()
	if err := DeleteSession("dup"); err != nil {
		t.Fatal(err)
	}
	entries, err := ListTrash()
	if err != nil || len(entries) != 1 {
		t.Fatalf("trash entries = %+v, %v", entries, err)
	}
	reborn, err := New("dup")
	if err != nil {
		t.Fatal(err)
	}
	writeMsgs(t, reborn, "second incarnation")
	reborn.Close()
	if err := RestoreTrash(entries[0].ID); err == nil {
		t.Fatal("restore must refuse to overwrite an existing session")
	}
	data, err := os.ReadFile(filepath.Join(Dir(), "dup.jsonl"))
	if err != nil || !strings.Contains(string(data), "second incarnation") {
		t.Fatalf("existing session changed: %s, %v", data, err)
	}
	if err := PurgeTrash(entries[0].ID); err != nil {
		t.Fatal(err)
	}
}

func TestPurgeTrashBefore(t *testing.T) {
	setTestHome(t, t.TempDir())
	s, err := New("old")
	if err != nil {
		t.Fatal(err)
	}
	writeMsgs(t, s, "old session")
	s.Close()
	if err := DeleteSession("old"); err != nil {
		t.Fatal(err)
	}
	if n, err := PurgeTrashBefore(time.Now().Add(-time.Hour)); err != nil || n != 0 {
		t.Fatalf("future cutoff purged %d, %v", n, err)
	}
	if n, err := PurgeTrashBefore(time.Now().Add(time.Hour)); err != nil || n != 1 {
		t.Fatalf("purged %d, %v; want 1", n, err)
	}
	if entries, _ := ListTrash(); len(entries) != 0 {
		t.Fatalf("trash after retention = %+v", entries)
	}
}

func TestListTrashToleratesCorruptEntries(t *testing.T) {
	setTestHome(t, t.TempDir())
	s, err := New("healthy")
	if err != nil {
		t.Fatal(err)
	}
	writeMsgs(t, s, "healthy session")
	s.Close()
	if err := DeleteSession("healthy"); err != nil {
		t.Fatal(err)
	}
	// Simulate a crash between creating an entry directory and writing its
	// manifest.
	corrupt := filepath.Join(trashRoot(), "CORRUPTENTRY0000")
	if err := os.MkdirAll(corrupt, 0o700); err != nil {
		t.Fatal(err)
	}
	entries, err := ListTrash()
	if err != nil {
		t.Fatalf("one corrupt entry hid the whole trash: %v", err)
	}
	if len(entries) != 2 {
		t.Fatalf("entries = %+v", entries)
	}
	foundCorrupt := false
	for _, e := range entries {
		if e.ID == "CORRUPTENTRY0000" {
			foundCorrupt = e.Corrupt
		}
	}
	if !foundCorrupt {
		t.Fatalf("corrupt entry not reported: %+v", entries)
	}
	if err := RestoreTrash("CORRUPTENTRY0000"); err == nil {
		t.Fatal("restoring a corrupt entry should fail")
	}
	if err := PurgeTrash("CORRUPTENTRY0000"); err != nil {
		t.Fatalf("purge corrupt entry: %v", err)
	}
	if _, err := os.Stat(corrupt); !os.IsNotExist(err) {
		t.Fatalf("corrupt entry not removed: %v", err)
	}
}

func TestPruneArtifactsPurgesExpiredTrash(t *testing.T) {
	setTestHome(t, t.TempDir())
	s, err := New("expired")
	if err != nil {
		t.Fatal(err)
	}
	writeMsgs(t, s, "expired session")
	s.Close()
	if err := DeleteSession("expired"); err != nil {
		t.Fatal(err)
	}
	entries, err := ListTrash()
	if err != nil || len(entries) != 1 {
		t.Fatalf("trash entries = %+v, %v", entries, err)
	}
	ageTrashEntry(t, entries[0].ID, time.Now().Add(-40*24*time.Hour))

	paths, err := retentionPaths()
	if err != nil {
		t.Fatal(err)
	}
	sawTrash := false
	for _, p := range paths {
		if strings.HasPrefix(p, trashRoot()) {
			sawTrash = true
			break
		}
	}
	if !sawTrash {
		t.Fatal("retention scan does not cover trash data")
	}

	report, err := PruneArtifacts(context.Background(), time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if report.PurgedTrash != 1 {
		t.Fatalf("PurgedTrash = %d, want 1", report.PurgedTrash)
	}
	if entries, _ := ListTrash(); len(entries) != 0 {
		t.Fatalf("expired trash survived: %+v", entries)
	}
}

func ageTrashEntry(t *testing.T, id string, at time.Time) {
	t.Helper()
	entry := trashEntryPath(id)
	manifest, err := readTrashManifest(entry)
	if err != nil {
		t.Fatal(err)
	}
	manifest.DeletedAt = at
	data, err := json.Marshal(manifest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(entry, trashManifest), data, 0o600); err != nil {
		t.Fatal(err)
	}
}
