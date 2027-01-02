package tools

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"strconv"
	"strings"

	"nook/internal/fileguard"
)

type EditArgs struct {
	Path    string `json:"path"`
	OldText string `json:"oldText"`
	NewText string `json:"newText"`
	// StartLine/EndLine are the line-range form (1-based, inclusive):
	// when StartLine > 0 the edit replaces exactly those lines with
	// NewText after validating the last known version and that the
	// target lines were shown by a read (or authored). EndLine 0 means
	// StartLine (one line). A read or full write establishes that
	// version; edits can update it.
	StartLine int `json:"startLine,omitempty"`
	EndLine   int `json:"endLine,omitempty"`
}

func (a EditArgs) validateRange() error {
	if a.StartLine < 0 {
		return &InputError{Err: fmt.Errorf("startLine must be >= 1, got %d in %s", a.StartLine, a.Path)}
	}
	if a.EndLine < 0 {
		return &InputError{Err: fmt.Errorf("endLine must be >= 1, got %d in %s", a.EndLine, a.Path)}
	}
	if a.StartLine == 0 && a.EndLine > 0 {
		return &InputError{Err: fmt.Errorf("endLine requires startLine in %s", a.Path)}
	}
	if a.StartLine > 0 && a.OldText != "" {
		return &InputError{Err: fmt.Errorf("cannot specify both oldText and startLine in %s", a.Path)}
	}
	if a.StartLine == 0 && a.OldText == "" {
		return &InputError{Err: fmt.Errorf("oldText must not be empty in %s", a.Path)}
	}
	if a.StartLine > 0 && a.EndLine != 0 && a.EndLine < a.StartLine {
		return &InputError{Err: fmt.Errorf("endLine %d is before startLine %d in %s", a.EndLine, a.StartLine, a.Path)}
	}
	return nil
}

// splitFileLines splits file content into lines without terminators.
// A trailing newline does not create an extra line: "a\nb\n" is 2
// lines, and the returned parts keep the trailing "" sentinel so a
// rejoin preserves it.
func splitFileLines(s string) ([]string, int) {
	if s == "" {
		return nil, 0
	}
	parts := strings.Split(s, "\n")
	n := len(parts)
	if strings.HasSuffix(s, "\n") {
		n--
	}
	return parts, n
}

func (e *Executor) Edit(a EditArgs) (string, error) {
	out, _, err := e.edit(a, nil)
	return out, err
}

func (e *Executor) edit(a EditArgs, target *fileguard.Target) (string, string, error) {
	if err := a.validateRange(); err != nil {
		return "", "", err
	}
	e.editMu.Lock()
	defer e.editMu.Unlock()
	if target == nil {
		var err error
		target, err = fileguard.Prepare(e.Root, a.Path)
		if err != nil {
			return "", "", err
		}
		defer target.Close()
	}
	p := e.snapshotPath(a.Path)
	data, err := target.ReadFile()
	if err != nil {
		return "", "", err
	}
	raw := string(data)
	s := strings.ReplaceAll(raw, "\r\n", "\n")
	normOld := strings.ReplaceAll(a.OldText, "\r\n", "\n")
	normNew := strings.ReplaceAll(a.NewText, "\r\n", "\n")
	if a.StartLine > 0 {
		snap, ok := e.lookupSnapshot(p)
		if !ok {
			return "", "", fmt.Errorf("line edit requires a known version of %s; read the target lines before editing", a.Path)
		}
		if sha256.Sum256(data) != snap.digest {
			return "", "", fmt.Errorf("file changed since last read or write: %s; read the target lines again before editing", a.Path)
		}
		return e.editLines(target, p, raw, s, a, normNew, snap)
	}
	if n := strings.Count(s, normOld); n != 1 {
		return "", "", editMatchError(a.Path, s, normOld, n)
	}
	// oldText edits are exempt from the shown-range gate: the exact
	// unique match is its own verification. When the file still
	// matches the known version, shown coverage is carried across
	// the edit with line numbers shifted by the newline delta.
	snap, known := e.lookupSnapshot(p)
	known = known && sha256.Sum256(data) == snap.digest
	start := strings.Index(s, normOld)
	newData := replaceNormalizedRange(raw, start, start+len(normOld), normNew)
	var updateSnapshot func()
	if known {
		oldStart := strings.Count(s[:start], "\n") + 1
		oldEnd := oldStart + strings.Count(normOld, "\n")
		delta := strings.Count(normNew, "\n") - strings.Count(normOld, "\n")
		authored := authoredOldTextRange(oldStart, normNew)
		digest := sha256.Sum256(newData)
		updateSnapshot = func() {
			e.rememberSnapshotEdited(p, digest, snap, oldStart, oldEnd, delta, authored)
		}
	}
	if err := e.writeExisting(target, p, newData, updateSnapshot); err != nil {
		return "", "", err
	}
	return "edited " + a.Path, normOld, nil
}

// editLines replaces lines StartLine..EndLine (1-based, inclusive)
// with normNew. The normalized range excludes the final line separator,
// preserving the file's original separators outside the replacement.
func (e *Executor) editLines(target *fileguard.Target, p, raw, s string, a EditArgs, normNew string, snap readSnapshot) (string, string, error) {
	parts, n := splitFileLines(s)
	end := a.EndLine
	if end == 0 {
		end = a.StartLine
	}
	if end > n {
		return "", "", fmt.Errorf("endLine %d is beyond the last line (%d) in %s", end, n, a.Path)
	}
	if !snap.covers(a.StartLine, end) {
		return "", "", fmt.Errorf("line edit target lines %d-%d in %s were not shown by a read; read them first (read offset=%d) before editing", a.StartLine, end, a.Path, a.StartLine)
	}
	start := 0
	for _, part := range parts[:a.StartLine-1] {
		start += len(part) + 1
	}
	endOffset := start + end - a.StartLine
	for _, part := range parts[a.StartLine-1 : end] {
		endOffset += len(part)
	}
	removed := s[start:endOffset]
	newData := replaceNormalizedRange(raw, start, endOffset, normNew)
	newLines := strings.Count(normNew, "\n") + 1
	delta := newLines - (end - a.StartLine + 1)
	authored := &lineRange{a.StartLine, a.StartLine + newLines - 1}
	digest := sha256.Sum256(newData)
	updateSnapshot := func() {
		e.rememberSnapshotEdited(p, digest, snap, a.StartLine, end, delta, authored)
	}
	if err := e.writeExisting(target, p, newData, updateSnapshot); err != nil {
		return "", "", err
	}
	return "edited " + a.Path, removed, nil
}

// authoredOldTextRange returns the lines an oldText replacement
// fully authors: interior lines of normNew. The first line may
// share its line with text before the match and the last with text
// after it, so neither counts as fully shown.
func authoredOldTextRange(oldStart int, normNew string) *lineRange {
	lines := strings.Count(normNew, "\n")
	if lines == 0 {
		return nil
	}
	end := oldStart + lines - 1
	if end < oldStart+1 {
		return nil
	}
	return &lineRange{oldStart + 1, end}
}

// editMatchError is the oldText failure: the existing greppable
// prefix, plus a diagnostic naming where to look, so the caller can
// fix the call instead of re-reading the whole file blind. The
// diagnostic is capped so a huge file cannot bloat the observation.
func editMatchError(path, content, oldText string, n int) error {
	base := fmt.Sprintf("oldText must match exactly once, got %d matches in %s", n, path)
	if strings.TrimSpace(oldText) == "" {
		return errors.New(base)
	}
	var diag string
	if n == 0 {
		diag = editNoMatchDiag(content, oldText)
	} else {
		diag = editMultiMatchDiag(content, oldText, n)
	}
	if diag == "" {
		return errors.New(base)
	}
	diag = capRunes(diag, 800, "… [diagnostic truncated]")
	return fmt.Errorf("%s; %s", base, diag)
}

// editNoMatchDiag locates a 0-match oldText: first, whether its first
// non-empty line occurs anywhere in the file (even as a substring);
// otherwise the closest-matching region by trimmed-line comparison.
func editNoMatchDiag(content, oldText string) string {
	var first string
	for rem := oldText; ; {
		var line string
		nl := strings.IndexByte(rem, '\n')
		if nl >= 0 {
			line, rem = rem[:nl], rem[nl+1:]
		} else {
			line = rem
		}
		if trimmed := strings.TrimSpace(line); trimmed != "" {
			first = trimmed
			break
		}
		if nl < 0 {
			break
		}
	}
	if first != "" {
		var at []int
		lineNum := 0
		for rem := content; ; {
			var line string
			nl := strings.IndexByte(rem, '\n')
			if nl >= 0 {
				line, rem = rem[:nl], rem[nl+1:]
			} else {
				line = rem
			}
			lineNum++
			if len(line) >= len(first) && strings.Contains(line, first) {
				at = append(at, lineNum)
				if len(at) >= 10 {
					break
				}
			}
			if nl < 0 {
				break
			}
		}
		if len(at) > 0 {
			return fmt.Sprintf("first line %q occurs at line(s) %s — use those lines (startLine/endLine) or copy oldText from there", first, intsString(at))
		}
	}
	return editClosestRegion(content, oldText)
}

// editClosestRegion finds the longest run of oldText's lines (leading
// whitespace ignored on both sides) occurring contiguously in the
// file, and shows that region with line numbers.
func editClosestRegion(content, oldText string) string {
	oldLines := strings.Split(oldText, "\n")
	for i, l := range oldLines {
		oldLines[i] = strings.TrimLeft(l, " \t")
	}
	if content == "" {
		return "no line of oldText matches any line in the file (0 lines total)"
	}
	body := strings.TrimSuffix(content, "\n")
	// Longest contiguous run of oldText's lines (at any offset in
	// oldText) occurring in the file: the region the caller almost
	// wrote. A run must start at oldLines[j], not only at oldLines[0]
	// — a stale oldText usually matches from the second line on.
	oldIndex := make(map[string][]int, len(oldLines))
	for j, line := range oldLines {
		oldIndex[line] = append(oldIndex[line], j)
	}
	prev := make([]int, len(oldLines))
	curr := make([]int, len(oldLines))
	var prevTouched, currTouched []int
	bestStart, bestRun := -1, 0
	n := 0
	rem := body
	for {
		var line string
		nl := strings.IndexByte(rem, '\n')
		if nl >= 0 {
			line, rem = rem[:nl], rem[nl+1:]
		} else {
			line = rem
		}
		trimmed := strings.TrimLeft(line, " \t")
		if js, ok := oldIndex[trimmed]; ok {
			for _, j := range js {
				run := 1
				if j > 0 {
					run = prev[j-1] + 1
				}
				curr[j] = run
				currTouched = append(currTouched, j)
				if run > bestRun {
					bestRun, bestStart = run, n-run+1
				}
			}
			for _, j := range prevTouched {
				prev[j] = 0
			}
			prevTouched = prevTouched[:0]
			prev, curr = curr, prev
			prevTouched, currTouched = currTouched, prevTouched
		} else if len(prevTouched) > 0 {
			for _, j := range prevTouched {
				prev[j] = 0
			}
			prevTouched = prevTouched[:0]
		}
		n++
		if nl < 0 {
			break
		}
	}
	if bestRun == 0 {
		return fmt.Sprintf("no line of oldText matches any line in the file (%d lines total)", n)
	}
	lo := max(0, bestStart-1)
	hi := min(n, min(bestStart+bestRun+1, lo+10))
	var b strings.Builder
	fmt.Fprintf(&b, "closest match (%d of %d lines) around line %d:\n", bestRun, len(oldLines), bestStart+1)
	rem = body
	for i := 0; i < hi; i++ {
		var line string
		nl := strings.IndexByte(rem, '\n')
		if nl >= 0 {
			line, rem = rem[:nl], rem[nl+1:]
		} else {
			line = rem
		}
		if i < lo {
			continue
		}
		line = capRunes(line, 120, "…")
		fmt.Fprintf(&b, "%d: %s\n", i+1, line)
	}
	return strings.TrimRight(b.String(), "\n")
}

// editMultiMatchDiag lists the lines where oldText matches, so the
// caller can disambiguate with a longer oldText or a line range.
func editMultiMatchDiag(content, oldText string, n int) string {
	if oldText == "" {
		return ""
	}
	var at []int
	lineNum := 1
	prev := 0
	for off := 0; ; {
		i := strings.Index(content[off:], oldText)
		if i < 0 {
			break
		}
		abs := off + i
		lineNum += strings.Count(content[prev:abs], "\n")
		prev = abs
		at = append(at, lineNum)
		off = abs + len(oldText)
		if len(at) >= 20 {
			break
		}
	}
	if len(at) == 0 {
		return ""
	}
	s := "matches at line(s) " + intsString(at)
	if n > len(at) {
		s += fmt.Sprintf(" (and %d more)", n-len(at))
	}
	return s
}

// diffDetail renders an edit as a small -/+ diff: the removed lines,
// then the added lines. No context lines — the replaced block is
// the whole change.
func diffDetail(oldText, newText string) string {
	oldText = strings.ReplaceAll(oldText, "\r\n", "\n")
	newText = strings.ReplaceAll(newText, "\r\n", "\n")
	var b strings.Builder
	for _, l := range strings.Split(strings.TrimRight(oldText, "\n"), "\n") {
		b.WriteString("− " + l + "\n")
	}
	for _, l := range strings.Split(strings.TrimRight(newText, "\n"), "\n") {
		b.WriteString("+ " + l + "\n")
	}
	return capDetail(strings.TrimRight(b.String(), "\n"))
}

func intsString(ns []int) string {
	var b strings.Builder
	b.Grow(len(ns) * 5)
	var buf [24]byte
	for i, v := range ns {
		if i > 0 {
			b.WriteString(", ")
		}
		b.Write(strconv.AppendInt(buf[:0], int64(v), 10))
	}
	return b.String()
}
