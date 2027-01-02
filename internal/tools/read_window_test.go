package tools

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"unicode/utf8"
)

func writeNumberedFile(t *testing.T, root, name string, lines int, markerLine int) {
	t.Helper()
	var b strings.Builder
	for i := 1; i <= lines; i++ {
		if i == markerLine {
			b.WriteString("const middleMarker = \"violet-7319-quasar\"\n")
		} else {
			fmt.Fprintf(&b, "// line %d padding padding padding\n", i)
		}
	}
	if err := os.WriteFile(filepath.Join(root, name), []byte(b.String()), 0600); err != nil {
		t.Fatal(err)
	}
}

// footerNextOffset extracts the offset=N hint from a read footer.
func footerNextOffset(t *testing.T, out string) int {
	t.Helper()
	i := strings.LastIndex(out, "use offset=")
	if i < 0 {
		t.Fatalf("no offset footer in output tail %q", out[max(0, len(out)-200):])
	}
	rest := out[i+len("use offset="):]
	end := strings.IndexAny(rest, " ]")
	n, err := strconv.Atoi(rest[:end])
	if err != nil {
		t.Fatalf("bad footer offset %q: %v", rest[:end], err)
	}
	return n
}

func TestReadDefaultWindowFitsPromptCapWithFooter(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	writeNumberedFile(t, e.Root, "big.go", 6000, 3000)
	out, err := e.Read(ReadArgs{Path: "big.go"})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) > MaxReadBytes {
		t.Fatalf("rendered %d bytes exceeds cap %d", len(out), MaxReadBytes)
	}
	if !strings.HasPrefix(out, "1\t// line 1 ") {
		t.Fatalf("window not contiguous from line 1: %q", out[:60])
	}
	if strings.Contains(out, "violet-7319-quasar") {
		t.Fatal("middle marker leaked into first window")
	}
	next := footerNextOffset(t, out)
	// The footer range must end exactly where the next window starts.
	wantRange := fmt.Sprintf("[showing lines 1-%d; more lines follow, use offset=%d to continue]", next-1, next)
	if !strings.Contains(out, wantRange) {
		t.Fatalf("footer range mismatch, want %q in tail %q", wantRange, out[len(out)-200:])
	}
	// Paging by the footer offset eventually reaches the marker,
	// and every page stays within the cap.
	for page := 0; page < 20; page++ {
		out, err = e.Read(ReadArgs{Path: "big.go", Offset: next})
		if err != nil {
			t.Fatal(err)
		}
		if len(out) > MaxReadBytes {
			t.Fatalf("page at offset %d rendered %d bytes", next, len(out))
		}
		if strings.Contains(out, "violet-7319-quasar") {
			return
		}
		next = footerNextOffset(t, out)
	}
	t.Fatal("paging by footer offset never reached the middle marker")
}

func TestReadExplicitHugeLimitStillByteCapped(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	writeNumberedFile(t, e.Root, "big.go", 6000, 3000)
	out, err := e.Read(ReadArgs{Path: "big.go", Limit: 1000000})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) > MaxReadBytes {
		t.Fatalf("explicit limit rendered %d bytes exceeds cap %d", len(out), MaxReadBytes)
	}
	footerNextOffset(t, out)
}

func TestReadDefaultLineWindow(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	var b strings.Builder
	for i := 1; i <= DefaultReadLines+500; i++ {
		fmt.Fprintf(&b, "x%d\n", i)
	}
	if err := os.WriteFile(filepath.Join(e.Root, "many.txt"), []byte(b.String()), 0600); err != nil {
		t.Fatal(err)
	}
	out, err := e.Read(ReadArgs{Path: "many.txt"})
	if err != nil {
		t.Fatal(err)
	}
	if next := footerNextOffset(t, out); next != DefaultReadLines+1 {
		t.Fatalf("next offset = %d, want %d", next, DefaultReadLines+1)
	}
	if !strings.Contains(out, fmt.Sprintf("%d\tx%d\n", DefaultReadLines, DefaultReadLines)) {
		t.Fatal("last window line missing")
	}
}

func TestReadSmallFileUnchangedNoFooter(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	if err := os.WriteFile(filepath.Join(e.Root, "small.txt"), []byte("hello\nworld\n"), 0600); err != nil {
		t.Fatal(err)
	}
	out, err := e.Read(ReadArgs{Path: "small.txt"})
	if err != nil {
		t.Fatal(err)
	}
	if out != "1\thello\n2\tworld\n3\t\n" {
		t.Fatalf("small file rendering changed: %q", out)
	}
	// A file with exactly the default line count, ending in a
	// newline, fits entirely: no footer.
	var b strings.Builder
	for i := 1; i <= DefaultReadLines; i++ {
		fmt.Fprintf(&b, "x%d\n", i)
	}
	if err := os.WriteFile(filepath.Join(e.Root, "exact.txt"), []byte(b.String()), 0600); err != nil {
		t.Fatal(err)
	}
	out, err = e.Read(ReadArgs{Path: "exact.txt"})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(out, "more lines follow") {
		t.Fatalf("exact-fit file got a footer: tail %q", out[len(out)-200:])
	}
}

func TestReadWindowedReadGatesLineEditToShownLines(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	writeNumberedFile(t, e.Root, "big.go", 6000, 3000)
	out, err := e.Read(ReadArgs{Path: "big.go"})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(out, "violet-7319-quasar") {
		t.Fatal("precondition: marker should be outside the first window")
	}
	// The full-file snapshot hash was recorded, but line 3000 was
	// never shown, so a line edit there is a blind edit and fails
	// without mutating the file.
	if _, err := e.Edit(EditArgs{Path: "big.go", StartLine: 3000, NewText: "const middleMarker = \"changed\""}); err == nil ||
		!strings.Contains(err.Error(), "were not shown by a read") ||
		!strings.Contains(err.Error(), "read offset=3000") {
		t.Fatalf("blind line edit = %v, want shown-range rejection with offset hint", err)
	}
	got, err := e.Read(ReadArgs{Path: "big.go", Offset: 3000, Limit: 1})
	if err != nil || !strings.Contains(got, "violet-7319-quasar") {
		t.Fatalf("rejected edit mutated the file or paging failed: %q, %v", got, err)
	}
	// Paging to the line shows it; the same edit now succeeds.
	if _, err := e.Edit(EditArgs{Path: "big.go", StartLine: 3000, NewText: "const middleMarker = \"changed\""}); err != nil {
		t.Fatalf("line edit after paging to the line rejected: %v", err)
	}
}

func TestReadSingleLongLineClippedWithHonestFooter(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	line := strings.Repeat("y", 100000) + "\nsecond\n"
	if err := os.WriteFile(filepath.Join(e.Root, "long.txt"), []byte(line), 0600); err != nil {
		t.Fatal(err)
	}
	out, err := e.Read(ReadArgs{Path: "long.txt"})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) > MaxReadBytes {
		t.Fatalf("rendered %d bytes exceeds cap %d", len(out), MaxReadBytes)
	}
	if !strings.Contains(out, "line truncated") || !strings.Contains(out, "longer than the read window") {
		t.Fatalf("long-line footer missing: tail %q", out[len(out)-300:])
	}
	if strings.Contains(out, "use offset=") {
		t.Fatal("long-line footer must not promise offset paging reaches the rest of the line")
	}
}

func TestReadLimitOneFooter(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	writeNumberedFile(t, e.Root, "big.go", 100, 50)
	out, err := e.Read(ReadArgs{Path: "big.go", Offset: 10, Limit: 1})
	if err != nil {
		t.Fatal(err)
	}
	want := "10\t// line 10 padding padding padding\n[showing lines 10-10; more lines follow, use offset=11 to continue]\n"
	if out != want {
		t.Fatalf("limit=1 rendering = %q, want %q", out, want)
	}
}

func TestReadOffsetBeyondEOFEmptyNoFooter(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	writeNumberedFile(t, e.Root, "big.go", 100, 50)
	out, err := e.Read(ReadArgs{Path: "big.go", Offset: 10000})
	if err != nil {
		t.Fatal(err)
	}
	if out != "" {
		t.Fatalf("offset beyond EOF = %q, want empty with no footer", out)
	}
}

func TestReadExactlyAtBudgetEOFNoFooter(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	// One line whose rendered form ("1\t" + content + "\n") is
	// exactly the window budget (MaxReadBytes minus the footer
	// reserve), ending at EOF: no footer, no clip.
	content := strings.Repeat("z", MaxReadBytes-256-3)
	if err := os.WriteFile(filepath.Join(e.Root, "exact.txt"), []byte(content), 0600); err != nil {
		t.Fatal(err)
	}
	out, err := e.Read(ReadArgs{Path: "exact.txt"})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != MaxReadBytes-256 {
		t.Fatalf("rendered %d bytes, want exactly %d", len(out), MaxReadBytes-256)
	}
	if strings.Contains(out, "more lines follow") || strings.Contains(out, "truncated") {
		t.Fatalf("exact-budget EOF read got a footer: tail %q", out[len(out)-200:])
	}
}

func TestReadScanLimitFooterAndUnreachableOffset(t *testing.T) {
	e := &Executor{Root: t.TempDir(), readScanLimit: 4096}
	writeNumberedFile(t, e.Root, "big.go", 6000, 3000)
	// Offset inside the scan range but with more file beyond it:
	// lines are shown, then the scan limit ends the window with a
	// continuation footer.
	out, err := e.Read(ReadArgs{Path: "big.go", Offset: 50, Limit: 100000})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(out, "50\t") {
		t.Fatalf("scan-limited read should start at line 50: %q", out[:60])
	}
	next := footerNextOffset(t, out)
	if next <= 50 {
		t.Fatalf("scan-limit footer next offset = %d, want > 50", next)
	}
	// Offset beyond the scan range: nothing can be shown and
	// paging can never reach it, so the marker says so and
	// suggests grep instead of an offset.
	out, err = e.Read(ReadArgs{Path: "big.go", Offset: 3000})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "read scan limit reached before line 3000") ||
		!strings.Contains(out, "offset paging cannot reach it") ||
		!strings.Contains(out, "grep") {
		t.Fatalf("unreachable-offset marker missing guidance: %q", out)
	}
	if strings.Contains(out, "use offset=") {
		t.Fatalf("unreachable-offset marker must not promise paging: %q", out)
	}
}

func TestReadHugeDirectoryFitsCapWithFooter(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	for i := 0; i < 500; i++ {
		name := fmt.Sprintf("%04d%s", i, strings.Repeat("a", 240))
		if err := os.WriteFile(filepath.Join(e.Root, name), nil, 0600); err != nil {
			t.Fatal(err)
		}
	}
	out, err := e.Read(ReadArgs{Path: ".", Limit: 500})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) > MaxReadBytes {
		t.Fatalf("directory page rendered %d bytes exceeds cap %d", len(out), MaxReadBytes)
	}
	next := footerNextOffset(t, out)
	if !strings.Contains(out, fmt.Sprintf("showing entries 1-%d;", next-1)) {
		t.Fatalf("directory footer range mismatch: tail %q", out[len(out)-200:])
	}
	// Paging by the footer offset reaches the last entry, every
	// page within the cap.
	for page := 0; page < 20; page++ {
		out, err = e.Read(ReadArgs{Path: ".", Offset: next, Limit: 500})
		if err != nil {
			t.Fatal(err)
		}
		if len(out) > MaxReadBytes {
			t.Fatalf("directory page at offset %d rendered %d bytes", next, len(out))
		}
		if strings.Contains(out, "0499") {
			return
		}
		next = footerNextOffset(t, out)
	}
	t.Fatal("paging by directory footer offset never reached the last entry")
}

func TestReadSmallDirectoryUnchanged(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	for _, name := range []string{"c", "a", "b"} {
		if err := os.WriteFile(filepath.Join(e.Root, name), nil, 0600); err != nil {
			t.Fatal(err)
		}
	}
	out, err := e.Read(ReadArgs{Path: "."})
	if err != nil {
		t.Fatal(err)
	}
	if out != "directory .:\na\nb\nc" {
		t.Fatalf("small directory rendering changed: %q", out)
	}
}

func TestReadDirectoryEscapesBidiAndZeroWidthNames(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	// Bidi override, zero-width space, BOM and an isolate: none
	// may pass through raw, where they could visually spoof the
	// entry name. Normal names render unchanged.
	crafted := "evil\u202egnp.txt"
	zeroWidth := "a\u200bb.txt"
	bom := "\ufefflead.txt"
	isolate := "x\u2066y\u2069.txt"
	for _, name := range []string{crafted, zeroWidth, bom, isolate, "plain.txt"} {
		if err := os.WriteFile(filepath.Join(e.Root, name), nil, 0600); err != nil {
			t.Fatal(err)
		}
	}
	out, err := e.Read(ReadArgs{Path: "."})
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range []rune{'\u202e', '\u200b', '\ufeff', '\u2066', '\u2069'} {
		if strings.ContainsRune(out, r) {
			t.Fatalf("directory listing contains raw invisible rune %U: %q", r, out)
		}
	}
	for _, want := range []string{`"evil\u202egnp.txt"`, `"a\u200bb.txt"`, `"\ufefflead.txt"`, `"x\u2066y\u2069.txt"`, "\nplain.txt"} {
		if !strings.Contains(out, want) {
			t.Fatalf("directory listing missing %q: %q", want, out)
		}
	}
	// Glob shares displayPath, so it gets the same escaping.
	gout, _, err := e.Glob(context.Background(), GlobArgs{Pattern: "*.txt"})
	if err != nil {
		t.Fatal(err)
	}
	if strings.ContainsRune(gout, '\u202e') || !strings.Contains(gout, `"evil\u202egnp.txt"`) {
		t.Fatalf("glob listing not escaped: %q", gout)
	}
}

func TestReadFailedBinaryReadEstablishesNoEditVersion(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	if err := os.WriteFile(filepath.Join(e.Root, "bin.dat"), []byte("line1\n\x00binary\nline3\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Read(ReadArgs{Path: "bin.dat"}); err == nil {
		t.Fatal("binary read should fail")
	}
	if _, err := e.Edit(EditArgs{Path: "bin.dat", StartLine: 1, NewText: "changed"}); err == nil ||
		!strings.Contains(err.Error(), "known version") {
		t.Fatalf("line edit after failed read = %v, want known-version rejection", err)
	}
}

func TestReadOffsetOnPhantomLineEmpty(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	writeNumberedFile(t, e.Root, "big.go", 100, 50)
	// Offset exactly one past the last real line lands on the
	// trailing-newline phantom: empty, like offset beyond EOF.
	out, err := e.Read(ReadArgs{Path: "big.go", Offset: 101})
	if err != nil {
		t.Fatal(err)
	}
	if out != "" {
		t.Fatalf("offset on phantom line = %q, want empty", out)
	}
	// A window showing real lines keeps the pinned phantom
	// rendering at EOF.
	out, err = e.Read(ReadArgs{Path: "big.go", Offset: 100})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(out, "100\t") || !strings.HasSuffix(out, "101\t\n") {
		t.Fatalf("last-line window rendering changed: %q", out)
	}
}

func TestReadPhantomLineAtBudgetBoundaryNoFooter(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	// One real line whose rendered form ends within the phantom
	// line's rendered width ("2\t\n", 3 bytes) of the window
	// budget, followed by the trailing newline. The phantom
	// carries no content and no real lines follow, so the read
	// must end without a continuation footer pointing at an
	// offset that returns empty.
	for shrink := 0; shrink <= 2; shrink++ {
		content := strings.Repeat("z", MaxReadBytes-256-3-shrink) + "\n"
		if err := os.WriteFile(filepath.Join(e.Root, "phantom.txt"), []byte(content), 0600); err != nil {
			t.Fatal(err)
		}
		out, err := e.Read(ReadArgs{Path: "phantom.txt"})
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(out, "more lines follow") || strings.Contains(out, "use offset=") {
			t.Fatalf("shrink %d: phantom boundary got a continuation footer: tail %q", shrink, out[len(out)-200:])
		}
		if len(out) != MaxReadBytes-256-shrink || !strings.HasSuffix(out, "z\n") {
			t.Fatalf("shrink %d: rendered %d bytes suffix %q, want %d ending in the real line",
				shrink, len(out), out[len(out)-10:], MaxReadBytes-256-shrink)
		}
	}
	// One byte shorter and the phantom rendering fits exactly:
	// the pinned full-read rendering is preserved.
	content := strings.Repeat("z", MaxReadBytes-256-6) + "\n"
	if err := os.WriteFile(filepath.Join(e.Root, "phantom.txt"), []byte(content), 0600); err != nil {
		t.Fatal(err)
	}
	out, err := e.Read(ReadArgs{Path: "phantom.txt"})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != MaxReadBytes-256 || !strings.HasSuffix(out, "2\t\n") {
		t.Fatalf("exact-fit phantom rendering changed: %d bytes, tail %q", len(out), out[len(out)-10:])
	}
}

func TestReadDirectoryHugeMultibyteHeaderClipsAndPages(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	names := []string{
		strings.Repeat("界", 40) + "a",
		strings.Repeat("界", 40) + "b",
		strings.Repeat("界", 40) + "c",
	}
	for _, name := range names {
		if err := os.WriteFile(filepath.Join(e.Root, name), nil, 0600); err != nil {
			t.Fatal(err)
		}
	}
	// A pathological multibyte path makes the header alone exceed
	// the budget many times over. The header must clip UTF-8-safe
	// so at least one entry fits, the footer range is never
	// inverted, and paging by the footer offset advances.
	hugePath := strings.Repeat("界", 20000)
	readPage := func(offset int) string {
		f, err := os.Open(e.Root)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		out, err := readDirectory(context.Background(), f, ReadArgs{Path: hugePath, Offset: offset, Limit: 500})
		if err != nil {
			t.Fatal(err)
		}
		if !utf8.ValidString(out) {
			t.Fatalf("offset %d: output is not valid UTF-8", offset)
		}
		if len(out) > MaxReadBytes {
			t.Fatalf("offset %d: rendered %d bytes exceeds cap %d", offset, len(out), MaxReadBytes)
		}
		if strings.Contains(out, "entries 1-0") || strings.Contains(out, "use offset=1 ") {
			t.Fatalf("offset %d: inverted/self-looping footer: tail %q", offset, out[len(out)-200:])
		}
		return out
	}
	out := readPage(1)
	if !strings.Contains(out, "showing entries 1-1;") || !strings.Contains(out, names[0]) {
		t.Fatalf("first page range/entry wrong: tail %q", out[len(out)-300:])
	}
	if next := footerNextOffset(t, out); next != 2 {
		t.Fatalf("first page next offset = %d, want 2", next)
	}
	out = readPage(2)
	if !strings.Contains(out, "showing entries 2-2;") || !strings.Contains(out, names[1]) {
		t.Fatalf("second page range/entry wrong: tail %q", out[len(out)-300:])
	}
	if next := footerNextOffset(t, out); next != 3 {
		t.Fatalf("second page next offset = %d, want 3", next)
	}
	out = readPage(3)
	if !strings.Contains(out, names[2]) || strings.Contains(out, "truncated") {
		t.Fatalf("last page should show the final entry with no footer: tail %q", out[len(out)-300:])
	}
}

// cancelAfterContext reports cancellation once Err has been called
// more than limit times, so a test can cancel at a deterministic
// point inside a read without wall-clock timing.
type cancelAfterContext struct {
	context.Context
	calls, limit int
}

func (c *cancelAfterContext) Err() error {
	c.calls++
	if c.calls > c.limit {
		return context.Canceled
	}
	return nil
}

func TestReadCanceledAfterSnapshotEstablishesNoEditVersion(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	// 300 KiB: past the 256 KiB fast path, so the snapshot hash is
	// recorded first and the line scan then re-reads through the
	// context reader. Err calls before the scan: 2 in ReadContext,
	// 2 in RLockContext, then 11 hash reads (10 data reads of
	// 32 KiB plus the EOF read). Cancelling on the next call lands
	// in the scan, after rememberSnapshot.
	line := strings.Repeat("x", 1023) + "\n"
	if err := os.WriteFile(filepath.Join(e.Root, "big.txt"), []byte(strings.Repeat(line, 300)), 0600); err != nil {
		t.Fatal(err)
	}
	ctx := &cancelAfterContext{Context: context.Background(), limit: 15}
	if _, err := e.ReadContext(ctx, ReadArgs{Path: "big.txt"}); !errors.Is(err, context.Canceled) {
		t.Fatalf("read error = %v, want context.Canceled (Err calls %d)", err, ctx.calls)
	}
	if _, known := e.snapshots[e.snapshotPath("big.txt")]; known {
		t.Fatal("canceled read left a snapshot authorising line edits")
	}
	if _, err := e.Edit(EditArgs{Path: "big.txt", StartLine: 1, NewText: "changed"}); err == nil ||
		!strings.Contains(err.Error(), "known version") {
		t.Fatalf("line edit after canceled read = %v, want known-version rejection", err)
	}
}
