package tools

import (
	"path/filepath"
	"sort"
)

// readSnapshot is the known version of a file for line edits: the
// digest of the content the version was established against, plus
// which lines were actually shown to the model by read windows
// while that digest was current. Grep hits deliberately do not
// register: they are not digest-bound, so a hit from one file
// version could otherwise authorise edits against another. A line edit must target
// shown lines, so a windowed read no longer authorises blind edits
// to unseen lines via the full-file hash alone. full means the
// whole file was shown or authored (full read, write overwrite);
// shown ranges are then irrelevant.
type readSnapshot struct {
	digest [32]byte
	shown  []lineRange
	full   bool
}

// lineRange is an inclusive 1-based line interval.
type lineRange struct {
	start, end int
}

// maxShownRanges bounds snapshot memory over a long session of
// paging. Adjacent ranges merge, so reaching the cap
// takes thousands of disjoint windows; past it the shown set is
// dropped (conservative: line edits then require a fresh read)
// rather than growing without bound.
const maxShownRanges = 1024

func (s readSnapshot) covers(start, end int) bool {
	if s.full {
		return true
	}
	for _, r := range s.shown {
		if r.start <= start && end <= r.end {
			return true
		}
	}
	return false
}

func (e *Executor) snapshotPath(path string) string {
	if !filepath.IsAbs(path) {
		path = filepath.Join(e.Root, filepath.Clean(path))
	}
	return filepath.Clean(path)
}

// resetSnapshots clears all known versions on session switch.
func (e *Executor) resetSnapshots() {
	e.snapshotsMu.Lock()
	e.snapshots = nil
	e.snapshotsMu.Unlock()
}

func (e *Executor) lookupSnapshot(path string) (readSnapshot, bool) {
	e.snapshotsMu.Lock()
	defer e.snapshotsMu.Unlock()
	snap, ok := e.snapshots[e.snapshotPath(path)]
	snap.shown = append([]lineRange(nil), snap.shown...)
	return snap, ok
}

func (e *Executor) storeSnapshot(path string, snap readSnapshot) {
	e.snapshotsMu.Lock()
	defer e.snapshotsMu.Unlock()
	if e.snapshots == nil {
		e.snapshots = map[string]readSnapshot{}
	}
	e.snapshots[e.snapshotPath(path)] = snap
}

func (e *Executor) invalidateSnapshot(path string) {
	e.snapshotsMu.Lock()
	defer e.snapshotsMu.Unlock()
	delete(e.snapshots, e.snapshotPath(path))
}

// rememberSnapshotAuthored records a version whose entire content
// the model authored (write create/overwrite, apply_patch add), so
// every line counts as shown.
func (e *Executor) rememberSnapshotAuthored(path string, digest [32]byte) {
	e.storeSnapshot(path, readSnapshot{digest: digest, full: true})
}

// rememberSnapshotDigestOnly records a known version with no shown
// lines: the content changed in ways whose line mapping is not
// tracked (apply_patch update/move), so line edits require a fresh
// read of the target lines.
func (e *Executor) rememberSnapshotDigestOnly(path string, digest [32]byte) {
	e.storeSnapshot(path, readSnapshot{digest: digest})
}

// recordReadSnapshot merges a successful read window into the
// snapshot for digest. Shown ranges from an earlier read of the
// same digest are preserved, so paging through a file accumulates
// coverage; a different digest replaces the entry, since ranges
// shown for other content prove nothing about this version.
func (e *Executor) recordReadSnapshot(path string, digest [32]byte, shown *lineRange, full bool) {
	e.snapshotsMu.Lock()
	defer e.snapshotsMu.Unlock()
	if e.snapshots == nil {
		e.snapshots = map[string]readSnapshot{}
	}
	p := e.snapshotPath(path)
	snap, ok := e.snapshots[p]
	if !ok || snap.digest != digest {
		snap = readSnapshot{digest: digest}
	}
	snap.full = snap.full || full
	if shown != nil && !snap.full {
		snap.shown = addShownRange(snap.shown, *shown)
	}
	e.snapshots[p] = snap
}

// rememberSnapshotEdited records the version after an edit that
// replaced old lines [oldStart, oldEnd] and shifted later lines by
// delta. Prior shown ranges are preserved and shifted; authored is
// the fully-authored line interval of the replacement, if any.
// full survives: a fully shown file stays fully known after an
// edit the model itself made.
func (e *Executor) rememberSnapshotEdited(path string, digest [32]byte, prior readSnapshot, oldStart, oldEnd, delta int, authored *lineRange) {
	snap := readSnapshot{digest: digest, full: prior.full}
	if !snap.full {
		snap.shown = adjustShownRanges(prior.shown, oldStart, oldEnd, delta)
		if authored != nil {
			snap.shown = addShownRange(snap.shown, *authored)
		}
	}
	e.storeSnapshot(path, snap)
}

// addShownRange inserts r into a sorted, merged range list.
func addShownRange(ranges []lineRange, r lineRange) []lineRange {
	if r.end < r.start {
		return ranges
	}
	ranges = append(ranges, r)
	sort.Slice(ranges, func(i, j int) bool {
		if ranges[i].start != ranges[j].start {
			return ranges[i].start < ranges[j].start
		}
		return ranges[i].end < ranges[j].end
	})
	merged := ranges[:1]
	for _, cur := range ranges[1:] {
		last := &merged[len(merged)-1]
		if cur.start <= last.end+1 {
			last.end = max(last.end, cur.end)
		} else {
			merged = append(merged, cur)
		}
	}
	if len(merged) > maxShownRanges {
		return nil
	}
	return merged
}

// adjustShownRanges maps shown ranges across an edit replacing
// [oldStart, oldEnd]: portions before keep their numbers, portions
// after shift by delta, and the replaced span itself is dropped
// (the caller re-adds authored lines explicitly).
func adjustShownRanges(ranges []lineRange, oldStart, oldEnd, delta int) []lineRange {
	var out []lineRange
	for _, r := range ranges {
		if r.start < oldStart {
			out = addShownRange(out, lineRange{r.start, min(r.end, oldStart-1)})
		}
		if r.end > oldEnd {
			out = addShownRange(out, lineRange{max(r.start, oldEnd+1) + delta, r.end + delta})
		}
	}
	return out
}
