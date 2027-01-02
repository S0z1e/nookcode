package tools

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"fmt"
	"io"
	"nook/internal/fileguard"
	"nook/internal/textutil"
	"os"
	"strings"
	"unicode/utf8"
)

const maxReadSnapshotBytes = 8 << 20
const maxReadScanBytes = 32 << 20
const maxDirectoryEntries = 100000
const maxDirectoryOffset = 10000

type readContextReader struct {
	ctx    context.Context
	reader io.Reader
}

func (r readContextReader) Read(p []byte) (int, error) {
	if err := r.ctx.Err(); err != nil {
		return 0, err
	}
	return r.reader.Read(p)
}

func (e *Executor) Read(a ReadArgs) (string, error) { return e.ReadContext(context.Background(), a) }

// Reads have bounded scan and snapshot costs, independent of an enormous file
// or directory. Large-file reads never authorize an edit against an unseen hash.
func (e *Executor) ReadContext(ctx context.Context, a ReadArgs) (_ string, err error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if err := e.editMu.RLockContext(ctx); err != nil {
		return "", err
	}
	defer e.editMu.RUnlock()
	if err := ctx.Err(); err != nil {
		return "", err
	}
	base := e.Root
	if dir, ok := e.outputDirBase(a.Path); ok {
		base = dir
	}
	// A failed workspace-file read — binary content in the window,
	// an I/O error, or cancellation in the scan or the limit peek —
	// must not leave a version behind that authorises line edits.
	rootFile := false
	defer func() {
		if rootFile && err != nil {
			e.invalidateSnapshot(a.Path)
		}
	}()
	f, err := fileguard.Open(base, a.Path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return "", err
	}
	if info.IsDir() {
		return readDirectory(ctx, f, a)
	}
	rootFile = base == e.Root
	var readerSrc io.Reader = readContextReader{ctx, f}
	var scan readScan
	if rootFile {
		readerSrc, scan, err = scanReadSnapshot(ctx, f)
		if err != nil {
			return "", err
		}
	}
	start := max(a.Offset-1, 0)
	limit := a.Limit
	if limit <= 0 {
		limit = DefaultReadLines
	}
	// Reserve room for the continuation footer so the rendered
	// result, footer included, never exceeds MaxReadBytes.
	const footerReserve = 256
	budget := MaxReadBytes - footerReserve
	if scan.binary {
		// Reserve room for the binary warning finish appends, so
		// the total still fits the prompt cap.
		budget -= len(binaryOutsideWarning)
	}
	// finish records the shown window against the scanned digest
	// (or drops the version when the file is binary anywhere or too
	// large to snapshot) and appends the binary warning when binary
	// content sits outside the shown window. Binary inside the
	// window fails earlier via checkReadText, as before.
	finish := func(out string, shownCount int, full bool) string {
		if rootFile {
			switch {
			case scan.binary, !scan.hasDigest:
				e.invalidateSnapshot(a.Path)
			default:
				var shownRange *lineRange
				if shownCount > 0 {
					r := lineRange{start + 1, start + shownCount}
					shownRange = &r
				}
				e.recordReadSnapshot(a.Path, scan.digest, shownRange, full)
			}
		}
		if scan.binary {
			if out != "" && !strings.HasSuffix(out, "\n") {
				out += "\n"
			}
			out += binaryOutsideWarning
		}
		return out
	}
	remaining := e.readScanLimit
	if remaining <= 0 {
		remaining = maxReadScanBytes
	}
	lr := &io.LimitedReader{R: readerSrc, N: remaining + 1}
	reader := bufio.NewReader(lr)
	var out strings.Builder
	var data []byte
	shown := 0
	footer := func(next int) string {
		return fmt.Sprintf("[showing lines %d-%d; more lines follow, use offset=%d to continue]\n", start+1, start+shown, next)
	}
	for line := 0; ; line++ {
		data = data[:0]
		eof, clipped := false, false
		for {
			part, err := reader.ReadSlice('\n')
			remaining -= int64(len(part))
			if remaining < 0 {
				if shown > 0 {
					// The next line starts inside the scan
					// range, so paging to it works; it will
					// be clipped there if it is huge.
					out.WriteString(footer(start + shown + 1))
				} else {
					// Nothing shown: the requested offset
					// sits beyond the scan range, and every
					// read rescans from the file start, so
					// paging can never reach it.
					fmt.Fprintf(&out, "... [read scan limit reached before line %d; offset paging cannot reach it, use grep to search the file]\n", start+1)
				}
				return finish(out.String(), shown, false), nil
			}
			if line >= start {
				take := min(len(part), max(0, MaxReadBytes-len(data)))
				clipped = clipped || take < len(part)
				data = append(data, part[:take]...)
			}
			if clipped {
				break
			}
			if err == bufio.ErrBufferFull {
				continue
			}
			if err != nil && err != io.EOF {
				return "", err
			}
			eof = err == io.EOF
			break
		}
		if line < start {
			if eof {
				return finish(out.String(), 0, false), nil
			}
			continue
		}
		if eof && len(data) == 0 && shown == 0 && start > 0 {
			// The offset lands exactly on the trailing-newline
			// phantom line: no real line starts here, so this is
			// offset-beyond-EOF, not a one-line window. A window
			// that already showed real lines keeps the phantom
			// rendering a full read has always produced.
			return finish(out.String(), 0, false), nil
		}
		content := strings.TrimSuffix(string(data), "\n")
		rendered := fmt.Sprintf("%d\t%s\n", line+1, content)
		if shown > 0 && out.Len()+len(rendered) > budget {
			if eof && len(data) == 0 {
				// The trailing-newline phantom line carries no
				// content and no real lines follow it, so a
				// continuation footer would point at an offset
				// that returns empty. The window already holds
				// every real line; end without a footer.
				return finish(out.String(), shown, start == 0), nil
			}
			// This line starts the next window; it is not shown,
			// so it is not binary-checked here either. Paging to
			// it with the footer offset checks it then.
			out.WriteString(footer(line + 1))
			return finish(out.String(), shown, false), nil
		}
		if len(rendered) > budget {
			// A single line longer than the whole window: show a
			// clipped prefix. Paging by offset cannot reach the
			// rest of this line, so the footer says so instead of
			// pointing at the next line.
			keep := budget - len(fmt.Sprintf("%d\t\n", line+1))
			clippedContent := []byte(content)
			if len(clippedContent) > keep {
				clippedContent = clippedContent[:keep]
			}
			for i := 0; i < utf8.UTFMax-1 && !utf8.Valid(clippedContent) && len(clippedContent) > 0; i++ {
				clippedContent = clippedContent[:len(clippedContent)-1]
			}
			if err := checkReadText(clippedContent); err != nil {
				return "", err
			}
			fmt.Fprintf(&out, "%d\t%s\n", line+1, clippedContent)
			out.WriteString("... [line truncated at read byte limit]\n")
			fmt.Fprintf(&out, "[showing lines %d-%d; line %d is longer than the read window and was truncated; use grep or bash to inspect the rest of that line]\n", start+1, line+1, line+1)
			return finish(out.String(), shown, false), nil
		}
		if err := checkReadText(data); err != nil {
			return "", err
		}
		out.WriteString(rendered)
		shown++
		if eof {
			return finish(out.String(), shown, start == 0), nil
		}
		if shown >= limit {
			// Peek one slice to learn whether another line
			// follows, without scanning or counting the rest of
			// the file. An empty EOF is the trailing-newline
			// phantom line, which carries no content.
			part, err := reader.ReadSlice('\n')
			remaining -= int64(len(part))
			if remaining < 0 || len(part) > 0 {
				out.WriteString(footer(line + 2))
				return finish(out.String(), shown, false), nil
			}
			if err != nil && err != io.EOF && err != bufio.ErrBufferFull {
				return "", err
			}
			return finish(out.String(), shown, start == 0), nil
		}
	}
}

// binaryOutsideWarning is appended when the whole-file scan finds
// binary/non-UTF-8 content outside the shown window: the window
// itself is clean text, but no edit version is established.
const binaryOutsideWarning = "[harness: binary/non-UTF-8 content detected outside the shown window; no edit version established]\n"

// readScan is the result of scanning a workspace file before
// rendering a window: its snapshot digest (when it fits the
// snapshot cap) and whether binary/non-UTF-8 content exists
// anywhere in the scanned region.
type readScan struct {
	digest    [32]byte
	hasDigest bool
	binary    bool
}

// scanReadSnapshot reads the file once (up to
// maxReadSnapshotBytes+1) and serves digest, binary validation,
// and window rendering from that single buffer, so shown ranges
// can never bind to a digest of different content than the model
// saw (no scan/render TOCTOU). Files over the cap establish no
// digest; only the first maxReadSnapshotBytes are binary-scanned
// and a binary tail past the cap goes undetected, bounded by the
// same cost cap as the snapshot hash. Rendering past the buffer
// streams the remainder, but with no digest the shown-range gate
// authorises nothing from it.
func scanReadSnapshot(ctx context.Context, f *os.File) (io.Reader, readScan, error) {
	buf, err := io.ReadAll(io.LimitReader(readContextReader{ctx, f}, maxReadSnapshotBytes+1))
	if err != nil {
		return nil, readScan{}, err
	}
	if len(buf) <= maxReadSnapshotBytes {
		return bytes.NewReader(buf), readScan{
			digest:    sha256.Sum256(buf),
			hasDigest: true,
			binary:    checkReadText(buf) != nil,
		}, nil
	}
	bs := &binaryScanner{}
	_, _ = bs.Write(buf[:maxReadSnapshotBytes])
	scan := readScan{binary: bs.binary(false)}
	return io.MultiReader(bytes.NewReader(buf), readContextReader{ctx, f}), scan, nil
}

// binaryScanner is an io.Writer validating streamed content with
// the same criteria as checkReadText (NUL/control bytes, invalid
// UTF-8), carrying a trailing incomplete UTF-8 sequence across
// chunk boundaries.
type binaryScanner struct {
	carry []byte
	bad   bool
}

func (s *binaryScanner) Write(p []byte) (int, error) {
	if s.bad {
		return len(p), nil
	}
	data := append(s.carry, p...)
	s.carry = nil
	for _, b := range data {
		if b == 0 || (b < 0x20 && b != '\n' && b != '\r' && b != '\t') {
			s.bad = true
			return len(p), nil
		}
	}
	for len(data) > 0 {
		r, size := utf8.DecodeRune(data)
		// RuneError with size 3 is a literal U+FFFD, valid text
		// checkReadText accepts; only size 1 is an invalid byte.
		if r == utf8.RuneError && size == 1 {
			if size == 1 && !utf8.FullRune(data) {
				// Incomplete sequence at the chunk boundary;
				// validate it with the next chunk.
				s.carry = append([]byte(nil), data...)
				break
			}
			s.bad = true
			break
		}
		data = data[size:]
	}
	return len(p), nil
}

// binary reports whether scanned content was binary. eof says the
// scan reached the real end of file, making a carried incomplete
// UTF-8 sequence genuinely truncated; at the scan cap it may just
// be a rune straddling the boundary.
func (s *binaryScanner) binary(eof bool) bool {
	return s.bad || (eof && len(s.carry) > 0)
}

func checkReadText(data []byte) error {
	if bytes.IndexByte(data, 0) >= 0 || !utf8.Valid(data) {
		return fmt.Errorf("read: binary or non-UTF-8 file; use a binary inspection command instead")
	}
	for _, b := range data {
		if b < 0x20 && b != '\n' && b != '\r' && b != '\t' {
			return fmt.Errorf("read: binary control bytes in file; use a binary inspection command instead")
		}
	}
	return nil
}

func readDirectory(ctx context.Context, f *os.File, a ReadArgs) (string, error) {
	offset := max(a.Offset-1, 0)
	if offset > maxDirectoryOffset {
		return "", &InputError{Err: fmt.Errorf("directory offset exceeds %d; narrow the path", maxDirectoryOffset+1)}
	}
	limit := a.Limit
	if limit <= 0 {
		limit = DefaultGlobLimit
	}
	limit = min(limit, MaxGlobLimit)
	window := pathWindow{limit: offset + limit}
	incomplete := false
	for {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		entries, err := f.ReadDir(256)
		for _, entry := range entries {
			name := entry.Name()
			if entry.IsDir() {
				name += "/"
			}
			window.add(name)
		}
		if err != nil && err != io.EOF {
			return "", err
		}
		if err == io.EOF {
			break
		}
		if window.total >= maxDirectoryEntries {
			incomplete = true
			break
		}
	}
	paths := window.sorted()
	paths = paths[min(offset, len(paths)):]
	for i := range paths {
		paths[i] = displayPath(paths[i])
	}
	header := "directory " + displayPath(a.Path) + ":\n"
	// Directory listings get the same rendered byte budget as file
	// windows: without it, a page of long names exceeds the prompt
	// cap and the renderer silently drops the middle entries.
	const footerReserve = 256
	budget := MaxReadBytes - footerReserve
	// A pathological path can make the header alone fill the
	// budget, leaving no room for even one entry and producing an
	// inverted, self-looping footer range. Clip the header
	// (UTF-8-safe) so at least a clipped first entry always fits
	// and paging advances.
	const minEntryRoom = 128
	if len(header) > budget-minEntryRoom {
		header = textutil.Prefix(header, budget-minEntryRoom-4) + "...:\n"
	}
	var out strings.Builder
	out.WriteString(header)
	shown := 0
	for _, p := range paths {
		entry := p
		if shown > 0 {
			entry = "\n" + p
		}
		if out.Len()+len(entry) > budget {
			break
		}
		out.WriteString(entry)
		shown++
	}
	if shown == 0 && len(paths) > 0 {
		// A single entry longer than the remaining budget: show a
		// clipped form so paging still advances past it instead
		// of looping on this offset. The header clip above
		// guarantees room for it, so shown reaches 1 and the
		// footer range below is never inverted.
		entry := paths[0]
		if room := budget - out.Len(); len(entry) > room {
			entry = textutil.Prefix(entry, room-3) + "..."
		}
		out.WriteString(entry)
		shown = 1
	}
	if shown < len(paths) {
		// Byte budget cut the page: name the shown range and the
		// next offset, like the file window footer.
		footer := fmt.Sprintf("\n... [truncated: showing entries %d-%d; more entries follow, use offset=%d to continue", offset+1, offset+shown, offset+shown+1)
		if incomplete {
			footer += "; directory scan limit reached, narrow the path"
		}
		footer += "]"
		if out.Len()+len(footer) > MaxReadBytes {
			// Defensive only: the header clip and footer reserve
			// keep this unreachable. Clip UTF-8-safe, never the
			// footer.
			keep := max(0, MaxReadBytes-len(footer))
			return textutil.Prefix(out.String(), keep) + footer, nil
		}
		out.WriteString(footer)
		return out.String(), nil
	}
	if incomplete {
		out.WriteString("\n... [truncated: directory scan limit reached; narrow the path]")
	} else if window.total > offset+len(paths) {
		out.WriteString("\n... [truncated: use offset to continue]")
	}
	return out.String(), nil
}
