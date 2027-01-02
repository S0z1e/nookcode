package tools

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"strings"

	"nook/internal/fileguard"
)

const ApplyPatchTool = "apply_patch"

type ApplyPatchArgs struct {
	Patch string `json:"patch"`
}

type patchOpKind int

const (
	patchOpAdd patchOpKind = iota
	patchOpUpdate
	patchOpDelete
)

type patchHunk struct {
	header string // optional text after "@@"
	lines  []patchLine
	eof    bool
}

type patchLine struct {
	op   byte // ' ', '-', '+'
	text string
}

type patchOp struct {
	kind   patchOpKind
	path   string
	moveTo string
	add    []string
	hunks  []patchHunk
}

// PatchTargetPaths extracts every target path (including Move to destinations)
// from a patch string for pre-execution protected-path checks.
func PatchTargetPaths(patch string) []string {
	ops, err := parseApplyPatch(patch)
	if err != nil {
		// Fall back to scanning header lines so even a malformed patch
		// targeting a protected path triggers approval.
		var paths []string
		for _, line := range strings.Split(strings.ReplaceAll(patch, "\r\n", "\n"), "\n") {
			for _, prefix := range []string{"*** Add File: ", "*** Update File: ", "*** Delete File: ", "*** Move to: "} {
				if strings.HasPrefix(line, prefix) {
					if p := strings.TrimSpace(strings.TrimPrefix(line, prefix)); p != "" {
						paths = append(paths, p)
					}
				}
			}
		}
		return paths
	}
	paths := make([]string, 0, len(ops))
	for _, op := range ops {
		paths = append(paths, op.path)
		if op.moveTo != "" {
			paths = append(paths, op.moveTo)
		}
	}
	return paths
}

func parseApplyPatch(raw string) ([]patchOp, error) {
	norm := strings.ReplaceAll(raw, "\r\n", "\n")
	lines := strings.Split(norm, "\n")

	// Trim leading/trailing blank lines around the patch envelope.
	start := 0
	for start < len(lines) && strings.TrimSpace(lines[start]) == "" {
		start++
	}
	end := len(lines)
	for end > start && strings.TrimSpace(lines[end-1]) == "" {
		end--
	}
	lines = lines[start:end]
	if len(lines) < 2 || strings.TrimSpace(lines[0]) != "*** Begin Patch" {
		return nil, &InputError{Err: errors.New("patch must start with '*** Begin Patch'")}
	}
	if strings.TrimSpace(lines[len(lines)-1]) != "*** End Patch" {
		return nil, &InputError{Err: errors.New("patch must end with '*** End Patch'")}
	}

	body := lines[1 : len(lines)-1]
	var ops []patchOp
	seen := make(map[string]bool)
	i := 0
	for i < len(body) {
		line := body[i]
		if strings.TrimSpace(line) == "" {
			i++
			continue
		}
		switch {
		case strings.HasPrefix(line, "*** Add File: "):
			path := strings.TrimSpace(strings.TrimPrefix(line, "*** Add File: "))
			if path == "" {
				return nil, &InputError{Err: errors.New("empty path in '*** Add File:'")}
			}
			if seen[path] {
				return nil, &InputError{Err: fmt.Errorf("duplicate patch operation for %q", path)}
			}
			seen[path] = true
			i++
			var content []string
			for i < len(body) && !isPatchHeader(body[i]) {
				if !strings.HasPrefix(body[i], "+") {
					return nil, &InputError{Err: fmt.Errorf("Add File %q: expected '+' line, got %q", path, body[i])}
				}
				content = append(content, body[i][1:])
				i++
			}
			ops = append(ops, patchOp{kind: patchOpAdd, path: path, add: content})

		case strings.HasPrefix(line, "*** Delete File: "):
			path := strings.TrimSpace(strings.TrimPrefix(line, "*** Delete File: "))
			if path == "" {
				return nil, &InputError{Err: errors.New("empty path in '*** Delete File:'")}
			}
			if seen[path] {
				return nil, &InputError{Err: fmt.Errorf("duplicate patch operation for %q", path)}
			}
			seen[path] = true
			i++
			ops = append(ops, patchOp{kind: patchOpDelete, path: path})

		case strings.HasPrefix(line, "*** Update File: "):
			path := strings.TrimSpace(strings.TrimPrefix(line, "*** Update File: "))
			if path == "" {
				return nil, &InputError{Err: errors.New("empty path in '*** Update File:'")}
			}
			if seen[path] {
				return nil, &InputError{Err: fmt.Errorf("duplicate patch operation for %q", path)}
			}
			seen[path] = true
			i++
			var moveTo string
			if i < len(body) && strings.HasPrefix(body[i], "*** Move to: ") {
				moveTo = strings.TrimSpace(strings.TrimPrefix(body[i], "*** Move to: "))
				if moveTo == "" {
					return nil, &InputError{Err: fmt.Errorf("Update File %q: empty '*** Move to:' path", path)}
				}
				if moveTo != path && seen[moveTo] {
					return nil, &InputError{Err: fmt.Errorf("duplicate patch target %q", moveTo)}
				}
				seen[moveTo] = true
				i++
			}
			var hunks []patchHunk
			for i < len(body) && !isPatchHeader(body[i]) {
				if !strings.HasPrefix(body[i], "@@") {
					return nil, &InputError{Err: fmt.Errorf("Update File %q: expected '@@' hunk header, got %q", path, body[i])}
				}
				hdr := strings.TrimSpace(strings.TrimPrefix(body[i], "@@"))
				i++
				h := patchHunk{header: hdr}
				for i < len(body) && !isPatchHeader(body[i]) && !strings.HasPrefix(body[i], "@@") {
					if body[i] == "*** End of File" {
						h.eof = true
						i++
						break
					}
					if len(body[i]) == 0 {
						// Treat a completely empty line inside a hunk as a blank context line.
						h.lines = append(h.lines, patchLine{op: ' ', text: ""})
						i++
						continue
					}
					op := body[i][0]
					if op != ' ' && op != '-' && op != '+' {
						return nil, &InputError{Err: fmt.Errorf("Update File %q: invalid hunk line prefix %q", path, body[i])}
					}
					h.lines = append(h.lines, patchLine{op: op, text: body[i][1:]})
					i++
				}
				if len(h.lines) == 0 {
					return nil, &InputError{Err: fmt.Errorf("Update File %q: empty hunk", path)}
				}
				hunks = append(hunks, h)
			}
			if len(hunks) == 0 && moveTo == "" {
				return nil, &InputError{Err: fmt.Errorf("Update File %q: no hunks or move specified", path)}
			}
			ops = append(ops, patchOp{kind: patchOpUpdate, path: path, moveTo: moveTo, hunks: hunks})

		default:
			return nil, &InputError{Err: fmt.Errorf("unexpected patch line: %q", line)}
		}
	}
	if len(ops) == 0 {
		return nil, &InputError{Err: errors.New("patch contains no file operations")}
	}
	return ops, nil
}

func isPatchHeader(line string) bool {
	return strings.HasPrefix(line, "*** Add File: ") ||
		strings.HasPrefix(line, "*** Update File: ") ||
		strings.HasPrefix(line, "*** Delete File: ")
}

func applyHunksToContent(path, raw string, hunks []patchHunk) ([]byte, error) {
	crlf := strings.Contains(raw, "\r\n")
	norm := strings.ReplaceAll(raw, "\r\n", "\n")
	trailingNL := strings.HasSuffix(norm, "\n")

	var lines []string
	if norm != "" {
		lines = strings.Split(norm, "\n")
		if trailingNL {
			lines = lines[:len(lines)-1]
		}
	}

	cursor := 0
	for hi, h := range hunks {
		var oldLines, newLines []string
		for _, pl := range h.lines {
			switch pl.op {
			case ' ':
				oldLines = append(oldLines, pl.text)
				newLines = append(newLines, pl.text)
			case '-':
				oldLines = append(oldLines, pl.text)
			case '+':
				newLines = append(newLines, pl.text)
			}
		}
		if len(oldLines) == 0 {
			// Pure insertion hunk: anchor after header if given, else at cursor/EOF.
			pos := len(lines)
			if h.header != "" {
				if idx := findHeaderLine(lines, cursor, h.header); idx >= 0 {
					pos = idx + 1
				}
			}
			updated := make([]string, 0, len(lines)+len(newLines))
			updated = append(updated, lines[:pos]...)
			updated = append(updated, newLines...)
			updated = append(updated, lines[pos:]...)
			lines = updated
			cursor = pos + len(newLines)
			continue
		}

		searchFrom := cursor
		if h.header != "" {
			if idx := findHeaderLine(lines, cursor, h.header); idx >= 0 {
				searchFrom = idx
			}
		}

		idx, err := findHunkMatch(path, hi+1, lines, oldLines, searchFrom, h.eof)
		if err != nil {
			return nil, err
		}
		updated := make([]string, 0, len(lines)-len(oldLines)+len(newLines))
		updated = append(updated, lines[:idx]...)
		updated = append(updated, newLines...)
		updated = append(updated, lines[idx+len(oldLines):]...)
		lines = updated
		cursor = idx + len(newLines)
	}

	out := strings.Join(lines, "\n")
	if len(lines) > 0 && (trailingNL || norm == "") {
		out += "\n"
	}
	if crlf {
		out = strings.ReplaceAll(out, "\n", "\r\n")
	}
	return []byte(out), nil
}

func findHeaderLine(lines []string, from int, header string) int {
	want := strings.TrimSpace(header)
	for i := from; i < len(lines); i++ {
		if strings.TrimSpace(lines[i]) == want || strings.Contains(lines[i], want) {
			return i
		}
	}
	return -1
}

func findHunkMatch(path string, hunkNum int, lines, needle []string, from int, eof bool) (int, error) {
	matches := matchPositions(lines, needle, from, false)
	if len(matches) == 0 && from > 0 {
		// Retry from start of file if header anchor overshot.
		matches = matchPositions(lines, needle, 0, false)
	}
	if len(matches) == 0 {
		// Fallback: trim trailing whitespace per line if uniquely matched.
		matches = matchPositions(lines, needle, from, true)
		if len(matches) == 0 && from > 0 {
			matches = matchPositions(lines, needle, 0, true)
		}
	}
	if len(matches) == 0 {
		return -1, fmt.Errorf("apply_patch %s hunk #%d: context not found", path, hunkNum)
	}
	if len(matches) == 1 {
		return matches[0], nil
	}
	if eof {
		last := matches[len(matches)-1]
		if last+len(needle) == len(lines) {
			return last, nil
		}
	}
	return -1, fmt.Errorf("apply_patch %s hunk #%d: matched %d locations; add more surrounding context", path, hunkNum, len(matches))
}

func matchPositions(lines, needle []string, from int, trimRight bool) []int {
	if len(needle) == 0 || len(needle) > len(lines) {
		return nil
	}
	var out []int
	limit := len(lines) - len(needle)
	for i := from; i <= limit; i++ {
		ok := true
		for j := range needle {
			a, b := lines[i+j], needle[j]
			if trimRight {
				a = strings.TrimRight(a, " \t")
				b = strings.TrimRight(b, " \t")
			}
			if a != b {
				ok = false
				break
			}
		}
		if ok {
			out = append(out, i)
		}
	}
	return out
}

type stagedPatchOp struct {
	op       patchOp
	src      *fileguard.Target
	dst      *fileguard.Target
	newBytes []byte
}

// ApplyPatch validates every file and hunk in patch before touching disk, then
// applies all changes cleanly. If any validation or hunk match fails, zero
// files are modified.
func (e *Executor) ApplyPatch(ctx context.Context, a ApplyPatchArgs) (ToolResult, error) {
	ops, err := parseApplyPatch(a.Patch)
	if err != nil {
		return ToolResult{}, err
	}

	e.editMu.Lock()
	defer e.editMu.Unlock()

	staged := make([]stagedPatchOp, 0, len(ops))
	defer func() {
		for _, s := range staged {
			if s.src != nil {
				_ = s.src.Close()
			}
			if s.dst != nil {
				_ = s.dst.Close()
			}
		}
	}()

	// Phase 1: prepare every target and compute every resulting file in memory.
	for _, op := range ops {
		src, err := fileguard.Prepare(e.Root, op.path)
		if err != nil {
			return ToolResult{}, fmt.Errorf("apply_patch %s: %w", op.path, err)
		}
		st := stagedPatchOp{op: op, src: src}
		staged = append(staged, st)
		cur := &staged[len(staged)-1]

		if err := src.Check(); err != nil {
			return ToolResult{}, fmt.Errorf("apply_patch %s: %w", op.path, err)
		}
		switch op.kind {
		case patchOpAdd:
			if src.Info != nil {
				return ToolResult{}, fmt.Errorf("apply_patch %s: file already exists", op.path)
			}
			content := strings.Join(op.add, "\n")
			if len(op.add) > 0 {
				content += "\n"
			}
			cur.newBytes = []byte(content)

		case patchOpDelete:
			if src.Info == nil {
				return ToolResult{}, fmt.Errorf("apply_patch %s: file does not exist", op.path)
			}
			if src.Info.IsDir() {
				return ToolResult{}, fmt.Errorf("apply_patch %s: cannot delete directory", op.path)
			}

		case patchOpUpdate:
			if src.Info == nil {
				return ToolResult{}, fmt.Errorf("apply_patch %s: file does not exist", op.path)
			}
			if src.Info.IsDir() {
				return ToolResult{}, fmt.Errorf("apply_patch %s: cannot update directory", op.path)
			}
			data, err := src.ReadFile()
			if err != nil {
				return ToolResult{}, fmt.Errorf("apply_patch %s: %w", op.path, err)
			}
			updated, err := applyHunksToContent(op.path, string(data), op.hunks)
			if err != nil {
				return ToolResult{}, err
			}
			cur.newBytes = updated
			if op.moveTo != "" && op.moveTo != op.path {
				dst, err := fileguard.Prepare(e.Root, op.moveTo)
				if err != nil {
					return ToolResult{}, fmt.Errorf("apply_patch move %s -> %s: %w", op.path, op.moveTo, err)
				}
				cur.dst = dst
				if err := dst.Check(); err != nil {
					return ToolResult{}, fmt.Errorf("apply_patch move %s -> %s: %w", op.path, op.moveTo, err)
				}
				if dst.Info != nil {
					return ToolResult{}, fmt.Errorf("apply_patch move %s -> %s: destination already exists", op.path, op.moveTo)
				}
			}
		}
	}

	// Phase 2: commit all validated operations to disk, staging undo per file so
	// failed mutations never poison the undo stack or re-resolve symlinks.
	var summary []string
	for _, st := range staged {
		switch st.op.kind {
		case patchOpAdd:
			var commitUndo func()
			if e.Undo != nil {
				commitUndo = e.Undo.stageBeforeModify(e.targetAbsPath(st.src))
			}
			if err := st.src.CreateParents(); err != nil {
				return ToolResult{}, fmt.Errorf("apply_patch add %s: %w", st.op.path, err)
			}
			f, err := st.src.Parent.OpenFile(st.src.Name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
			if err != nil {
				return ToolResult{}, fmt.Errorf("apply_patch add %s: %w", st.op.path, err)
			}
			_, werr := f.Write(st.newBytes)
			cerr := f.Close()
			if werr != nil {
				_ = st.src.Parent.Remove(st.src.Name)
				return ToolResult{}, fmt.Errorf("apply_patch add %s: %w", st.op.path, werr)
			}
			if cerr != nil {
				_ = st.src.Parent.Remove(st.src.Name)
				return ToolResult{}, fmt.Errorf("apply_patch add %s: %w", st.op.path, cerr)
			}
			if commitUndo != nil {
				commitUndo()
			}
			e.rememberSnapshotAuthored(st.op.path, sha256.Sum256(st.newBytes))
			summary = append(summary, "A "+st.op.path)

		case patchOpDelete:
			var commitUndo func()
			if e.Undo != nil {
				commitUndo = e.Undo.stageBeforeModify(e.targetAbsPath(st.src))
			}
			if err := st.src.Parent.Remove(st.src.Name); err != nil {
				return ToolResult{}, fmt.Errorf("apply_patch delete %s: %w", st.op.path, err)
			}
			if commitUndo != nil {
				commitUndo()
			}
			e.invalidateSnapshot(st.op.path)
			summary = append(summary, "D "+st.op.path)

		case patchOpUpdate:
			if st.dst != nil {
				var commitSrcUndo, commitDstUndo func()
				if e.Undo != nil {
					commitSrcUndo = e.Undo.stageBeforeModify(e.targetAbsPath(st.src))
					commitDstUndo = e.Undo.stageBeforeModify(e.targetAbsPath(st.dst))
				}
				if err := st.dst.CreateParents(); err != nil {
					return ToolResult{}, fmt.Errorf("apply_patch move %s -> %s: %w", st.op.path, st.op.moveTo, err)
				}
				f, err := st.dst.Parent.OpenFile(st.dst.Name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, st.src.Info.Mode().Perm())
				if err != nil {
					return ToolResult{}, fmt.Errorf("apply_patch move %s -> %s: %w", st.op.path, st.op.moveTo, err)
				}
				_, werr := f.Write(st.newBytes)
				cerr := f.Close()
				if werr != nil {
					_ = st.dst.Parent.Remove(st.dst.Name)
					return ToolResult{}, fmt.Errorf("apply_patch move %s -> %s: %w", st.op.path, st.op.moveTo, werr)
				}
				if cerr != nil {
					_ = st.dst.Parent.Remove(st.dst.Name)
					return ToolResult{}, fmt.Errorf("apply_patch move %s -> %s: %w", st.op.path, st.op.moveTo, cerr)
				}
				if commitDstUndo != nil {
					commitDstUndo()
				}
				if err := st.src.Parent.Remove(st.src.Name); err != nil {
					return ToolResult{}, fmt.Errorf("apply_patch remove old %s: %w", st.op.path, err)
				}
				if commitSrcUndo != nil {
					commitSrcUndo()
				}
				e.invalidateSnapshot(st.op.path)
				e.rememberSnapshotDigestOnly(st.op.moveTo, sha256.Sum256(st.newBytes))
				summary = append(summary, "R "+st.op.path+" -> "+st.op.moveTo)
			} else {
				digest := sha256.Sum256(st.newBytes)
				updateSnapshot := func() { e.rememberSnapshotDigestOnly(st.op.path, digest) }
				if err := e.writeExisting(st.src, st.op.path, st.newBytes, updateSnapshot); err != nil {
					return ToolResult{}, fmt.Errorf("apply_patch update %s: %w", st.op.path, err)
				}
				summary = append(summary, "M "+st.op.path)
			}
		}
	}

	text := fmt.Sprintf("Applied patch (%d files):\n%s", len(summary), strings.Join(summary, "\n"))
	return ToolResult{Text: text, Detail: capDetail(a.Patch), Count: len(summary)}, nil
}
