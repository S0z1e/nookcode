package tools

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"sync"
)

const (
	maxUndoTurns      = 20
	maxUndoFileBytes  = 8 << 20  // 8 MiB per file snapshot
	maxUndoTotalBytes = 64 << 20 // 64 MiB total across retained turns
)

type fileSnapshot struct {
	existed bool
	mode    os.FileMode
	data    []byte
}

type turnSnapshot struct {
	files map[string]fileSnapshot // absPath -> state before first modification in this turn
	bytes int64
}

// UndoStack records pre-modification file snapshots grouped by turn so the user
// can revert the last turn's file changes with /undo.
type UndoStack struct {
	mu         sync.Mutex
	turns      []*turnSnapshot
	current    *turnSnapshot
	totalBytes int64
}

// BeginTurn starts a new undo turn bucket. Empty turns are discarded when the
// next turn begins or when UndoLastTurn runs.
func (u *UndoStack) BeginTurn() {
	if u == nil {
		return
	}
	u.mu.Lock()
	defer u.mu.Unlock()
	u.flushCurrentLocked()
	u.current = &turnSnapshot{files: make(map[string]fileSnapshot)}
}

func (u *UndoStack) flushCurrentLocked() {
	if u.current != nil && len(u.current.files) > 0 {
		u.turns = append(u.turns, u.current)
		u.evictLocked()
	} else if u.current != nil {
		u.totalBytes -= u.current.bytes
	}
	u.current = nil
}

func (u *UndoStack) evictLocked() {
	for len(u.turns) > maxUndoTurns {
		u.totalBytes -= u.turns[0].bytes
		u.turns[0] = nil
		u.turns = u.turns[1:]
	}
	for len(u.turns) > 1 && u.totalBytes > maxUndoTotalBytes {
		u.totalBytes -= u.turns[0].bytes
		u.turns[0] = nil
		u.turns = u.turns[1:]
	}
	if u.totalBytes < 0 {
		u.totalBytes = 0
	}
}

// RecordBeforeModify captures the file's current state (or absence) if it has
// not yet been recorded in the active turn. Symlinks and files exceeding
// maxUndoFileBytes are skipped to keep snapshots safe and memory-bounded.
func (u *UndoStack) RecordBeforeModify(absPath string) {
	if commit := u.stageBeforeModify(absPath); commit != nil {
		commit()
	}
}

// stageBeforeModify captures the pre-modification snapshot of absPath without
// mutating the active turn yet. Callers invoke the returned commit function
// only after the underlying file mutation succeeds, preventing failed writes
// from poisoning the undo stack.
func (u *UndoStack) stageBeforeModify(absPath string) func() {
	if u == nil || absPath == "" {
		return nil
	}
	u.mu.Lock()
	if u.current != nil {
		if _, seen := u.current.files[absPath]; seen {
			u.mu.Unlock()
			return nil
		}
	}
	u.mu.Unlock()

	var snap fileSnapshot
	info, err := os.Lstat(absPath)
	if err != nil {
		if !os.IsNotExist(err) {
			return nil
		}
		snap = fileSnapshot{existed: false}
	} else {
		if !info.Mode().IsRegular() || info.Size() > maxUndoFileBytes {
			return nil
		}
		f, err := os.Open(absPath)
		if err != nil {
			return nil
		}
		data, err := io.ReadAll(io.LimitReader(f, maxUndoFileBytes+1))
		_ = f.Close()
		if err != nil || int64(len(data)) > maxUndoFileBytes {
			return nil
		}
		snap = fileSnapshot{
			existed: true,
			mode:    info.Mode().Perm(),
			data:    data,
		}
	}

	return func() {
		u.mu.Lock()
		defer u.mu.Unlock()
		if u.current == nil {
			u.current = &turnSnapshot{files: make(map[string]fileSnapshot)}
		}
		if _, seen := u.current.files[absPath]; seen {
			return
		}
		u.current.files[absPath] = snap
		u.current.bytes += int64(len(snap.data))
		u.totalBytes += int64(len(snap.data))
		u.evictLocked()
	}
}

// Clear drops all recorded turn snapshots (for example, when switching sessions).
func (u *UndoStack) Clear() {
	if u == nil {
		return
	}
	u.mu.Lock()
	u.turns = nil
	u.current = nil
	u.totalBytes = 0
	u.mu.Unlock()
}

// Len returns the number of undoable turns currently recorded.
func (u *UndoStack) Len() int {
	if u == nil {
		return 0
	}
	u.mu.Lock()
	defer u.mu.Unlock()
	n := len(u.turns)
	if u.current != nil && len(u.current.files) > 0 {
		n++
	}
	return n
}

// UndoLastTurn restores all files modified in the most recent non-empty turn
// and returns the list of restored/removed absolute paths.
func (u *UndoStack) UndoLastTurn() ([]string, error) {
	if u == nil {
		return nil, fmt.Errorf("undo is not enabled")
	}
	u.mu.Lock()
	u.flushCurrentLocked()
	if len(u.turns) == 0 {
		u.mu.Unlock()
		return nil, fmt.Errorf("nothing to undo")
	}
	last := u.turns[len(u.turns)-1]
	u.turns[len(u.turns)-1] = nil
	u.turns = u.turns[:len(u.turns)-1]
	u.totalBytes -= last.bytes
	if u.totalBytes < 0 {
		u.totalBytes = 0
	}
	u.mu.Unlock()

	paths := make([]string, 0, len(last.files))
	for p := range last.files {
		paths = append(paths, p)
	}
	sort.Strings(paths)

	var restored []string
	for _, p := range paths {
		if info, lerr := os.Lstat(p); lerr == nil && info.Mode()&os.ModeSymlink != 0 {
			return restored, fmt.Errorf("refusing to undo through symlink %s", p)
		}
		snap := last.files[p]
		if !snap.existed {
			if err := os.Remove(p); err != nil && !os.IsNotExist(err) {
				return restored, fmt.Errorf("remove %s: %w", p, err)
			}
			restored = append(restored, p)
			continue
		}
		if err := os.MkdirAll(filepath.Dir(p), 0755); err != nil {
			return restored, fmt.Errorf("mkdir for %s: %w", p, err)
		}
		mode := snap.mode
		if mode == 0 {
			mode = 0644
		}
		if err := os.WriteFile(p, snap.data, mode); err != nil {
			return restored, fmt.Errorf("restore %s: %w", p, err)
		}
		restored = append(restored, p)
	}
	return restored, nil
}
