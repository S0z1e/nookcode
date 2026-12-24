package session

import (
	"crypto/rand"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// TrashTTL is the retention period for trashed sessions before they are
// eligible for automatic expiry via PurgeExpiredTrash or PruneArtifacts.
const TrashTTL = 30 * 24 * time.Hour

// TrashEntry describes one archived session in the trash directory.
type TrashEntry struct {
	ID        string    `json:"id"`
	SessionID string    `json:"session_id,omitempty"`
	DeletedAt time.Time `json:"deleted_at,omitempty"`
	ExpiresAt time.Time `json:"expires_at,omitempty"`
	Bytes     int64     `json:"bytes,omitempty"`
	Corrupt   bool      `json:"corrupt,omitempty"`
	Error     string    `json:"error,omitempty"`
}

type trashManifest struct {
	Version   int               `json:"version"`
	ID        string            `json:"id"`
	SessionID string            `json:"session_id"`
	DeletedAt time.Time         `json:"deleted_at"`
	Bytes     int64             `json:"bytes"`
	Operation artifactOperation `json:"operation"`
}

// TrashDir returns the directory where deleted sessions are archived,
// beside Dir() (~/.nook/trash/sessions) so it is invisible to normal listing.
func TrashDir() string {
	return filepath.Join(filepath.Dir(Dir()), "trash", "sessions")
}

func ensureTrashDir() (string, error) {
	dir := TrashDir()
	if err := os.MkdirAll(dir, 0700); err != nil {
		return "", err
	}
	return dir, nil
}

func validateTrashID(id string) error {
	if id == "" || id == "." || id == ".." || strings.HasPrefix(id, ".") || filepath.Base(id) != id || strings.ContainsAny(id, `/\`) {
		return fmt.Errorf("invalid trash id %q", id)
	}
	return nil
}

func trashDirSize(path string) int64 {
	var total int64
	_ = filepath.WalkDir(path, func(_ string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		if info, err := d.Info(); err == nil {
			total += info.Size()
		}
		return nil
	})
	return total
}

func writeTrashManifest(entryDir string, m trashManifest) error {
	data, err := json.Marshal(m)
	if err != nil {
		return err
	}
	if len(data) > 4<<20 {
		return fmt.Errorf("trash manifest exceeds limit")
	}
	root, err := os.OpenRoot(entryDir)
	if err != nil {
		return err
	}
	defer root.Close()
	temp := ".manifest-" + rand.Text()
	f, err := root.OpenFile(temp, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	defer root.Remove(temp)
	if _, err := f.Write(data); err != nil {
		f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	if err := root.Rename(temp, "manifest.json"); err != nil {
		return err
	}
	return syncRecoveryDirectory(entryDir)
}

func readTrashManifest(entryDir, expectedID string) (trashManifest, error) {
	var m trashManifest
	path := filepath.Join(entryDir, "manifest.json")
	f, err := os.OpenFile(path, os.O_RDONLY|metadataReadFlags, 0)
	if err != nil {
		return m, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return m, err
	}
	if !st.Mode().IsRegular() || st.Size() > 4<<20 {
		return m, fmt.Errorf("invalid trash manifest")
	}
	data, err := io.ReadAll(io.LimitReader(f, (4<<20)+1))
	if err != nil {
		return m, err
	}
	if err := json.Unmarshal(data, &m); err != nil {
		return m, err
	}
	if m.Version != 1 || m.ID != expectedID || !validBackupID(m.ID) || m.DeletedAt.IsZero() {
		return m, fmt.Errorf("invalid trash manifest fields")
	}
	if m.Operation.Kind != "delete" || m.Operation.Nonce != m.ID || m.Operation.OldID != m.SessionID {
		return m, fmt.Errorf("trash manifest operation mismatch")
	}
	if err := validateOperation(m.Operation); err != nil {
		return m, err
	}
	dataPath := filepath.Join(entryDir, "data")
	dst, err := os.Lstat(dataPath)
	if err != nil {
		return m, fmt.Errorf("trash data missing: %w", err)
	}
	if !dst.IsDir() {
		return m, fmt.Errorf("trash data is not a directory")
	}
	return m, nil
}

// archiveTrash moves a completed delete operation's quarantined data into
// TrashDir()/<nonce>/data and writes its manifest.json. It is idempotent across
// crashes: if data/ was already moved before a crash, Bytes is computed from
// data/ (and an already-written valid manifest is preserved without overwriting).
func archiveTrash(op artifactOperation) error {
	if op.Kind != "delete" {
		return nil
	}
	trashDir, err := ensureTrashDir()
	if err != nil {
		return err
	}
	entryDir := filepath.Join(trashDir, op.Nonce)
	if err := os.MkdirAll(entryDir, 0700); err != nil {
		return err
	}
	srcData := filepath.Join(Dir(), operationData(op))
	dstData := filepath.Join(entryDir, "data")

	_, dstErr := os.Lstat(dstData)
	if os.IsNotExist(dstErr) {
		if err := os.Rename(srcData, dstData); err != nil {
			return err
		}
		if err := syncRecoveryDirectory(entryDir); err != nil {
			return err
		}
		if err := syncRecoveryDirectory(filepath.Join(Dir(), ".operations")); err != nil {
			return err
		}
	} else if dstErr != nil {
		return dstErr
	}

	// If a valid manifest already exists (crash after manifest write, before
	// cleanupOperation), keep it intact rather than overwriting DeletedAt/Bytes.
	if _, err := readTrashManifest(entryDir, op.Nonce); err == nil {
		return nil
	}

	m := trashManifest{
		Version:   1,
		ID:        op.Nonce,
		SessionID: op.OldID,
		DeletedAt: time.Now().UTC(),
		Bytes:     trashDirSize(dstData),
		Operation: op,
	}
	if err := writeTrashManifest(entryDir, m); err != nil {
		return err
	}
	return syncRecoveryDirectory(trashDir)
}

// ListTrash lists all entries in TrashDir() newest-first. Corrupt manifests are
// surfaced with Corrupt: true without blocking healthy entries.
func ListTrash() ([]TrashEntry, error) {
	unlock, err := lockManagement()
	if err != nil {
		return nil, err
	}
	defer unlock()
	if _, err := recoverOperations(); err != nil {
		return nil, err
	}

	dir := TrashDir()
	entries, err := os.ReadDir(dir)
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}

	out := make([]TrashEntry, 0, len(entries))
	for _, entry := range entries {
		name := entry.Name()
		if !entry.IsDir() || strings.HasPrefix(name, ".") {
			continue
		}
		entryDir := filepath.Join(dir, name)
		m, err := readTrashManifest(entryDir, name)
		if err != nil {
			out = append(out, TrashEntry{
				ID:      name,
				Corrupt: true,
				Error:   err.Error(),
			})
			continue
		}
		out = append(out, TrashEntry{
			ID:        m.ID,
			SessionID: m.SessionID,
			DeletedAt: m.DeletedAt,
			ExpiresAt: m.DeletedAt.Add(TrashTTL),
			Bytes:     m.Bytes,
		})
	}

	sort.SliceStable(out, func(i, j int) bool {
		if out[i].Corrupt != out[j].Corrupt {
			return !out[i].Corrupt
		}
		if !out[i].DeletedAt.Equal(out[j].DeletedAt) {
			return out[i].DeletedAt.After(out[j].DeletedAt)
		}
		return out[i].ID < out[j].ID
	})
	return out, nil
}

// RestoreTrash restores a trashed session back into Dir(). It performs a
// pre-flight conflict check before moving trash data into .operations/ so a
// failed restore never leaves partial state or orphaned operation data, and
// replays moves in reverse order (transcript first) for crash idempotency.
func RestoreTrash(id string) (string, error) {
	if err := validateTrashID(id); err != nil {
		return "", err
	}
	unlock, err := lockManagement()
	if err != nil {
		return "", err
	}
	defer unlock()
	if _, err := recoverOperations(); err != nil {
		return "", err
	}

	entryDir := filepath.Join(TrashDir(), id)
	if _, err := os.Lstat(entryDir); os.IsNotExist(err) {
		return "", fmt.Errorf("unknown trash entry %q", id)
	} else if err != nil {
		return "", err
	}

	m, err := readTrashManifest(entryDir, id)
	if err != nil {
		return "", fmt.Errorf("corrupt trash entry %q: %w", id, err)
	}
	op := m.Operation

	writer, err := acquireWriter(op.OldID)
	if err != nil {
		return "", err
	}
	defer writer.Close()

	if op.Header != nil && op.Header.OutputID != "" {
		if err := recoverOutputOperations(op.Header.OutputID); err != nil {
			return "", err
		}
		output, err := acquireOutputWriter(op.Header, op.OldID)
		if err != nil {
			return "", err
		}
		defer output.Close()
	}

	// Pre-flight conflict check: verify none of op.Moves collide with an
	// existing session artifact before moving trashData into .operations/.
	trashData := filepath.Join(entryDir, "data")
	for _, move := range op.Moves {
		if _, err := os.Lstat(filepath.Join(Dir(), move.From)); err == nil {
			return "", fmt.Errorf("cannot restore session %q: %q already exists", op.OldID, move.From)
		} else if !os.IsNotExist(err) {
			return "", err
		}
		if _, err := os.Lstat(filepath.Join(trashData, move.From)); err != nil {
			return "", fmt.Errorf("trash entry %q missing artifact %q: %w", id, move.From, err)
		}
	}

	if _, err := metadataDirectory(".operations", true); err != nil {
		return "", err
	}
	opData := filepath.Join(Dir(), operationData(op))
	if _, err := os.Lstat(opData); err == nil {
		return "", fmt.Errorf("operation data %q already exists", operationData(op))
	} else if !os.IsNotExist(err) {
		return "", err
	}

	if err := os.Rename(trashData, opData); err != nil {
		return "", err
	}
	if err := syncRecoveryDirectory(filepath.Join(Dir(), ".operations")); err != nil {
		return "", err
	}
	if err := syncRecoveryDirectory(entryDir); err != nil {
		return "", err
	}

	// Replay moves in reverse order (transcript first) so restore is idempotent
	// after a crash.
	if err := reconcileOperation(op, false); err != nil {
		return "", err
	}
	if err := os.RemoveAll(opData); err != nil {
		return "", err
	}
	if err := syncRecoveryDirectory(filepath.Join(Dir(), ".operations")); err != nil {
		return "", err
	}
	if err := os.RemoveAll(entryDir); err != nil {
		return "", err
	}
	if err := syncRecoveryDirectory(TrashDir()); err != nil {
		return "", err
	}
	return op.OldID, nil
}

// PurgeTrash permanently removes a single trash entry (including corrupt ones).
func PurgeTrash(id string) error {
	if err := validateTrashID(id); err != nil {
		return err
	}
	unlock, err := lockManagement()
	if err != nil {
		return err
	}
	defer unlock()

	dir := TrashDir()
	root, err := os.OpenRoot(dir)
	if os.IsNotExist(err) {
		return fmt.Errorf("unknown trash entry %q", id)
	}
	if err != nil {
		return err
	}
	defer root.Close()

	if _, err := root.Lstat(id); os.IsNotExist(err) {
		return fmt.Errorf("unknown trash entry %q", id)
	} else if err != nil {
		return err
	}
	if err := root.RemoveAll(id); err != nil {
		return err
	}
	return syncRecoveryDirectory(dir)
}

// PurgeExpiredTrash permanently removes trash entries older than TrashTTL.
func PurgeExpiredTrash(now time.Time) (int, int64, error) {
	unlock, err := lockManagement()
	if err != nil {
		return 0, 0, err
	}
	defer unlock()
	return purgeExpiredTrashLocked(now)
}

func purgeExpiredTrashLocked(now time.Time) (int, int64, error) {
	dir := TrashDir()
	entries, err := os.ReadDir(dir)
	if os.IsNotExist(err) {
		return 0, 0, nil
	}
	if err != nil {
		return 0, 0, err
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return 0, 0, err
	}
	defer root.Close()

	var purged int
	var reclaimed int64
	for _, entry := range entries {
		name := entry.Name()
		if !entry.IsDir() || strings.HasPrefix(name, ".") {
			continue
		}
		m, err := readTrashManifest(filepath.Join(dir, name), name)
		if err != nil {
			continue
		}
		if m.DeletedAt.Add(TrashTTL).After(now) {
			continue
		}
		if err := root.RemoveAll(name); err != nil {
			return purged, reclaimed, err
		}
		purged++
		reclaimed += m.Bytes
	}
	if purged > 0 {
		if err := syncRecoveryDirectory(dir); err != nil {
			return purged, reclaimed, err
		}
	}
	return purged, reclaimed, nil
}
