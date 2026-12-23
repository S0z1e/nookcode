package session

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"time"
)

// A session delete is recoverable: the delete operation's rollback data (the
// moved artifacts plus the plan that describes them) is kept in a trash entry
// instead of being removed. Restoring replays the plan backwards, which is the
// same code path a failed delete uses to roll itself back.
const (
	trashVersion    = 1
	trashManifest   = "manifest.json"
	trashDataDir    = "data"
	trashDefaultTTL = 30 * 24 * time.Hour
)

// TrashEntry describes one recoverable session deletion.
type TrashEntry struct {
	ID        string    `json:"id"`
	SessionID string    `json:"sessionId"`
	DeletedAt time.Time `json:"deletedAt"`
	Artifacts int       `json:"artifacts"`
	Bytes     int64     `json:"bytes"`
	// Corrupt marks an entry whose manifest cannot be read. It is listed so
	// the user can purge it, and it never blocks the healthy entries.
	Corrupt bool `json:"corrupt,omitempty"`
}

type trashManifestFile struct {
	Version   int               `json:"version"`
	DeletedAt time.Time         `json:"deletedAt"`
	Bytes     int64             `json:"bytes"`
	Operation artifactOperation `json:"operation"`
}

// trashRoot lives beside the sessions directory, not inside it, so session
// listing and artifact scans never see trash entries.
func trashRoot() string {
	return filepath.Join(filepath.Dir(Dir()), "trash", "sessions")
}

func trashEntryPath(id string) string { return filepath.Join(trashRoot(), id) }

// validTrashID keeps a user-supplied id inside the trash directory. Entry
// names come from operation nonces, but a leftover directory may be named
// anything, so this is about path safety rather than the nonce format.
func validTrashID(id string) bool {
	return id != "" && id != "." && id != ".." &&
		filepath.IsLocal(id) && filepath.Base(id) == id
}

// archiveTrash moves a completed delete operation's rollback data into trash.
// It is idempotent: a crash between moving the data and removing the plan is
// finished on the next recovery pass.
func archiveTrash(op artifactOperation) error {
	entry := trashEntryPath(op.Nonce)
	if err := os.MkdirAll(entry, 0o700); err != nil {
		return err
	}
	source := filepath.Join(Dir(), operationData(op))
	dest := filepath.Join(entry, trashDataDir)
	var size int64
	if _, err := os.Lstat(source); err == nil {
		size, err = treeSize(source)
		if err != nil {
			return err
		}
		if _, err := os.Lstat(dest); err == nil {
			return fmt.Errorf("trash entry %s already holds data", op.Nonce)
		}
	} else if !os.IsNotExist(err) {
		return err
	}
	manifest := trashManifestFile{Version: trashVersion, DeletedAt: time.Now().UTC(), Bytes: size, Operation: op}
	data, err := json.Marshal(manifest)
	if err != nil {
		return err
	}
	tmp := filepath.Join(entry, trashManifest+".tmp")
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return err
	}
	if f, err := os.OpenFile(tmp, os.O_RDWR, 0); err == nil {
		_ = f.Sync()
		_ = f.Close()
	}
	if err := os.Rename(tmp, filepath.Join(entry, trashManifest)); err != nil {
		return err
	}
	if err := syncRecoveryDirectory(entry); err != nil {
		return err
	}

	if _, err := os.Lstat(source); err == nil {
		if err := os.Rename(source, dest); err != nil {
			return err
		}
		if err := syncRecoveryDirectory(entry); err != nil {
			return err
		}
	}

	// Only now is the plan safe to drop.
	if err := os.Remove(operationPath(op)); err != nil && !os.IsNotExist(err) {
		return err
	}
	if err := syncRecoveryDirectory(filepath.Join(Dir(), ".operations")); err != nil {
		return err
	}
	if _, err := os.Lstat(dest); os.IsNotExist(err) {
		// Nothing was preserved (for example the delete plan was already
		// cleaned up); do not leave an empty entry behind.
		return os.RemoveAll(entry)
	}
	return nil
}

func readTrashManifest(entry string) (trashManifestFile, error) {
	var manifest trashManifestFile
	data, err := os.ReadFile(filepath.Join(entry, trashManifest))
	if err != nil {
		return manifest, err
	}
	if err := json.Unmarshal(data, &manifest); err != nil {
		return manifest, fmt.Errorf("corrupt trash manifest %s: %w", entry, err)
	}
	if manifest.Version != trashVersion || !validBackupID(manifest.Operation.Nonce) {
		return manifest, fmt.Errorf("unsupported trash manifest %s", entry)
	}
	return manifest, nil
}

// ListTrash returns recoverable deletions, newest first. Malformed entries are
// reported instead of silently disappearing.
func ListTrash() ([]TrashEntry, error) {
	unlock, err := lockManagement()
	if err != nil {
		return nil, err
	}
	defer unlock()
	dirs, err := os.ReadDir(trashRoot())
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	entries := make([]TrashEntry, 0, len(dirs))
	for _, dir := range dirs {
		if !dir.IsDir() {
			continue
		}
		entry := trashEntryPath(dir.Name())
		manifest, err := readTrashManifest(entry)
		if err != nil {
			// One torn entry must not make the whole trash unreachable.
			entries = append(entries, TrashEntry{ID: dir.Name(), Corrupt: true})
			continue
		}
		entries = append(entries, TrashEntry{
			ID:        dir.Name(),
			SessionID: manifest.Operation.OldID,
			DeletedAt: manifest.DeletedAt,
			Artifacts: len(manifest.Operation.Moves),
			Bytes:     manifest.Bytes,
		})
	}
	sort.Slice(entries, func(i, j int) bool {
		if !entries[i].DeletedAt.Equal(entries[j].DeletedAt) {
			return entries[i].DeletedAt.After(entries[j].DeletedAt)
		}
		return entries[i].ID < entries[j].ID
	})
	return entries, nil
}

// RestoreTrash puts a deleted session's artifacts back and removes the trash
// entry. It refuses to overwrite an existing session.
func RestoreTrash(id string) error {
	if !validTrashID(id) {
		return fmt.Errorf("invalid trash id %q", id)
	}
	unlock, err := lockManagement()
	if err != nil {
		return err
	}
	defer unlock()
	entry := trashEntryPath(id)
	manifest, err := readTrashManifest(entry)
	if err != nil {
		return err
	}
	op := manifest.Operation
	if err := ValidateSessionID(op.OldID); err != nil {
		return err
	}
	if _, err := os.Lstat(operationPath(op)); err == nil {
		return fmt.Errorf("trash entry %s has a pending operation; recover it first", id)
	}
	writer, err := acquireWriter(op.OldID)
	if err != nil {
		return err
	}
	defer writer.Close()

	opData := filepath.Join(Dir(), operationData(op))
	trashData := filepath.Join(entry, trashDataDir)
	if _, err := os.Lstat(trashData); err == nil {
		if _, err := os.Lstat(opData); err == nil {
			return fmt.Errorf("restore %s: operation data already exists", id)
		}
		if err := os.Rename(trashData, opData); err != nil {
			return err
		}
	} else if !os.IsNotExist(err) {
		return err
	}

	// No operation plan is written during restore: recovery must never see a
	// half-restored delete and finish it as a deletion. Moves run in reverse
	// order so the transcript (always last in the plan) is restored first,
	// which claims the session id and blocks a new session from inheriting
	// orphaned sidecars. reconcileMove is idempotent, so a crashed restore is
	// simply retried.
	for i := len(op.Moves) - 1; i >= 0; i-- {
		move := op.Moves[i]
		if _, err := os.Lstat(filepath.Join(Dir(), move.To)); err == nil {
			if _, err := os.Lstat(filepath.Join(Dir(), move.From)); err == nil {
				return fmt.Errorf("cannot restore %s: %q already exists", id, move.From)
			}
		}
		if err := reconcileMove(move, false); err != nil {
			return err
		}
	}
	if op.Header != nil && op.Header.OutputID != "" {
		if err := saveArtifactRegistry(op.Header, op.Before); err != nil {
			return err
		}
	}
	if err := os.RemoveAll(opData); err != nil {
		return err
	}
	if err := os.RemoveAll(entry); err != nil {
		return err
	}
	return syncRecoveryDirectory(trashRoot())
}

// PurgeTrash permanently removes one trash entry.
func PurgeTrash(id string) error {
	if !validTrashID(id) {
		return fmt.Errorf("invalid trash id %q", id)
	}
	unlock, err := lockManagement()
	if err != nil {
		return err
	}
	defer unlock()
	return purgeTrashLocked(id)
}

func purgeTrashLocked(id string) error {
	if _, err := os.Lstat(filepath.Join(Dir(), ".operations", id+".json")); err == nil {
		return fmt.Errorf("trash entry %s has a pending operation; recover it first", id)
	}
	entry := trashEntryPath(id)
	if _, err := os.Lstat(entry); os.IsNotExist(err) {
		return fmt.Errorf("unknown trash entry %q", id)
	}
	if err := os.RemoveAll(entry); err != nil {
		return err
	}
	return syncRecoveryDirectory(trashRoot())
}

// PurgeTrashBefore removes entries deleted before cutoff. It returns how many
// entries were purged and is used by retention.
func PurgeTrashBefore(cutoff time.Time) (int, error) {
	unlock, err := lockManagement()
	if err != nil {
		return 0, err
	}
	defer unlock()
	return purgeTrashBeforeLocked(cutoff)
}

func purgeTrashBeforeLocked(cutoff time.Time) (int, error) {
	dirs, err := os.ReadDir(trashRoot())
	if os.IsNotExist(err) {
		return 0, nil
	}
	if err != nil {
		return 0, err
	}
	purged := 0
	for _, dir := range dirs {
		if !dir.IsDir() {
			continue
		}
		manifest, err := readTrashManifest(trashEntryPath(dir.Name()))
		if err != nil {
			// Corrupt entries are left for an explicit purge.
			continue
		}
		if !manifest.DeletedAt.Before(cutoff) {
			continue
		}
		if err := purgeTrashLocked(dir.Name()); err != nil {
			return purged, err
		}
		purged++
	}
	return purged, nil
}

// PurgeExpiredTrash applies the default trash retention.
func PurgeExpiredTrash(now time.Time) (int, error) {
	return PurgeTrashBefore(now.Add(-trashDefaultTTL))
}

func treeSize(path string) (int64, error) {
	var total int64
	err := filepath.WalkDir(path, func(_ string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		info, err := d.Info()
		if err != nil {
			return err
		}
		total += info.Size()
		return nil
	})
	return total, err
}
