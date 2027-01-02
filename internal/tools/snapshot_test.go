package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestShownRangePagingUnionAndGap(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	writeNumberedFile(t, e.Root, "f.txt", 100, 0)
	if _, err := e.Read(ReadArgs{Path: "f.txt", Offset: 1, Limit: 10}); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Read(ReadArgs{Path: "f.txt", Offset: 21, Limit: 10}); err != nil {
		t.Fatal(err)
	}
	// Gap line 15 was in neither window.
	if _, err := e.Edit(EditArgs{Path: "f.txt", StartLine: 15, NewText: "gap"}); err == nil ||
		!strings.Contains(err.Error(), "were not shown by a read") {
		t.Fatalf("gap line edit = %v, want shown-range rejection", err)
	}
	// Both windows' lines are editable.
	if _, err := e.Edit(EditArgs{Path: "f.txt", StartLine: 5, NewText: "five"}); err != nil {
		t.Fatalf("first-window line edit rejected: %v", err)
	}
	if _, err := e.Edit(EditArgs{Path: "f.txt", StartLine: 25, NewText: "twenty-five"}); err != nil {
		t.Fatalf("second-window line edit rejected: %v", err)
	}
	// A range spanning the gap is rejected even though both ends
	// were shown.
	if _, err := e.Edit(EditArgs{Path: "f.txt", StartLine: 10, EndLine: 21, NewText: "span"}); err == nil {
		t.Fatal("gap-spanning line edit accepted")
	}
}

func TestShownRangeOldTextEditExempt(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	writeNumberedFile(t, e.Root, "big.go", 6000, 3000)
	if _, err := e.Read(ReadArgs{Path: "big.go"}); err != nil {
		t.Fatal(err)
	}
	// Exact unique oldText verifies itself, even on an unseen line.
	if _, err := e.Edit(EditArgs{
		Path:    "big.go",
		OldText: `const middleMarker = "violet-7319-quasar"`,
		NewText: `const middleMarker = "changed"`,
	}); err != nil {
		t.Fatalf("oldText edit to unseen exact text rejected: %v", err)
	}
}

func TestShownRangeWriteOverwriteAndFullRead(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	writeNumberedFile(t, e.Root, "f.txt", 100, 0)
	var b strings.Builder
	for i := 1; i <= 100; i++ {
		fmt.Fprintf(&b, "authored %d\n", i)
	}
	if _, err := e.Write(WriteArgs{Path: "f.txt", Content: b.String(), Overwrite: true}); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Edit(EditArgs{Path: "f.txt", StartLine: 99, NewText: "edited"}); err != nil {
		t.Fatalf("line edit after write overwrite rejected: %v", err)
	}

	e2 := &Executor{Root: t.TempDir()}
	writeNumberedFile(t, e2.Root, "g.txt", 100, 0)
	if _, err := e2.Read(ReadArgs{Path: "g.txt"}); err != nil {
		t.Fatal(err)
	}
	if _, err := e2.Edit(EditArgs{Path: "g.txt", StartLine: 100, NewText: "edited"}); err != nil {
		t.Fatalf("line edit after full read rejected: %v", err)
	}
}

func TestShownRangeEditShiftsCoverage(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	writeNumberedFile(t, e.Root, "f.txt", 100, 0)
	if _, err := e.Read(ReadArgs{Path: "f.txt", Offset: 1, Limit: 10}); err != nil {
		t.Fatal(err)
	}
	// Replace shown line 2 with three lines: old line 10 moves to
	// 12 and stays shown; old line 11 (never shown) moves to 13.
	if _, err := e.Edit(EditArgs{Path: "f.txt", StartLine: 2, NewText: "x\ny\nz"}); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Edit(EditArgs{Path: "f.txt", StartLine: 13, NewText: "blind"}); err == nil {
		t.Fatal("shifted unseen line edit accepted")
	}
	if _, err := e.Edit(EditArgs{Path: "f.txt", StartLine: 12, NewText: "shifted shown"}); err != nil {
		t.Fatalf("shifted shown line edit rejected: %v", err)
	}
	// Authored lines 2-4 are shown too.
	if _, err := e.Edit(EditArgs{Path: "f.txt", StartLine: 3, NewText: "authored"}); err != nil {
		t.Fatalf("authored line edit rejected: %v", err)
	}
}

func TestShownRangeGrepDoesNotRegisterHitLines(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	writeNumberedFile(t, e.Root, "big.go", 6000, 3000)
	if _, err := e.Read(ReadArgs{Path: "big.go"}); err != nil {
		t.Fatal(err)
	}
	out, _, err := e.Grep(context.Background(), GrepArgs{Pattern: "violet-7319-quasar", Path: "big.go"})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "3000") {
		t.Fatalf("grep output missing marker line: %q", out)
	}
	// Grep hits are not digest-bound, so they never register as
	// shown: the hit line stays gated until a read window shows it.
	if _, err := e.Edit(EditArgs{Path: "big.go", StartLine: 3000, NewText: `const middleMarker = "changed"`}); err == nil ||
		!strings.Contains(err.Error(), "were not shown by a read") {
		t.Fatalf("line edit on grep-only line = %v, want shown-range rejection", err)
	}
	if _, err := e.Read(ReadArgs{Path: "big.go", Offset: 3000, Limit: 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Edit(EditArgs{Path: "big.go", StartLine: 3000, NewText: `const middleMarker = "changed"`}); err != nil {
		t.Fatalf("line edit after reading the line rejected: %v", err)
	}
}

func TestShownRangeClippedLineNotShown(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	content := strings.Repeat("y", 100000) + "\nsecond\n"
	if err := os.WriteFile(filepath.Join(e.Root, "long.txt"), []byte(content), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Read(ReadArgs{Path: "long.txt"}); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Edit(EditArgs{Path: "long.txt", StartLine: 1, NewText: "short"}); err == nil ||
		!strings.Contains(err.Error(), "were not shown by a read") {
		t.Fatalf("clipped line edit = %v, want shown-range rejection", err)
	}
}

func TestShownRangeApplyPatchSemantics(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	writeEditFile(t, e.Root, "a.txt", "one\ntwo\nthree\n")
	if _, err := e.Read(ReadArgs{Path: "a.txt"}); err != nil {
		t.Fatal(err)
	}
	patch := strings.Join([]string{
		"*** Begin Patch",
		"*** Add File: added.txt",
		"+hello",
		"+world",
		"*** Update File: a.txt",
		"@@",
		" one",
		"-two",
		"+TWO",
		" three",
		"*** End Patch",
	}, "\n")
	argsJSON, _ := json.Marshal(ApplyPatchArgs{Patch: patch})
	if _, err := e.Dispatch(context.Background(), ApplyPatchTool, string(argsJSON)); err != nil {
		t.Fatal(err)
	}
	// Added file is fully authored.
	if _, err := e.Edit(EditArgs{Path: "added.txt", StartLine: 2, NewText: "WORLD"}); err != nil {
		t.Fatalf("line edit on patch-added file rejected: %v", err)
	}
	// Updated file keeps a digest but no shown coverage.
	if _, err := e.Edit(EditArgs{Path: "a.txt", StartLine: 1, NewText: "ONE"}); err == nil ||
		!strings.Contains(err.Error(), "were not shown by a read") {
		t.Fatalf("line edit after apply_patch update = %v, want shown-range rejection", err)
	}
}

func TestReadBinaryBeyondWindowWarnsAndEstablishesNoVersion(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	var b strings.Builder
	for i := 1; i <= 2000; i++ {
		fmt.Fprintf(&b, "// line %d padding padding padding\n", i)
	}
	b.WriteString("tail\x00binary\n")
	if err := os.WriteFile(filepath.Join(e.Root, "mix.txt"), []byte(b.String()), 0600); err != nil {
		t.Fatal(err)
	}
	out, err := e.Read(ReadArgs{Path: "mix.txt"})
	if err != nil {
		t.Fatalf("windowed read over binary tail failed: %v", err)
	}
	if !strings.Contains(out, "binary/non-UTF-8 content detected outside the shown window") {
		t.Fatalf("read output missing binary warning: tail %q", out[len(out)-300:])
	}
	if len(out) > MaxReadBytes {
		t.Fatalf("read output %d bytes exceeds cap %d", len(out), MaxReadBytes)
	}
	if _, err := e.Edit(EditArgs{Path: "mix.txt", StartLine: 1, NewText: "changed"}); err == nil ||
		!strings.Contains(err.Error(), "known version") {
		t.Fatalf("line edit after binary-tail read = %v, want known-version rejection", err)
	}
}

func TestReadBinaryBeyondWindowInvalidatesPriorVersion(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	writeNumberedFile(t, e.Root, "mix.txt", 2000, 0)
	if _, err := e.Read(ReadArgs{Path: "mix.txt"}); err != nil {
		t.Fatal(err)
	}
	// Append a binary tail externally; the next read must warn and
	// drop the previously established version.
	f, err := os.OpenFile(filepath.Join(e.Root, "mix.txt"), os.O_APPEND|os.O_WRONLY, 0600)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.WriteString("tail\x00binary\n"); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	out, err := e.Read(ReadArgs{Path: "mix.txt"})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "binary/non-UTF-8") {
		t.Fatalf("read output missing binary warning: tail %q", out[len(out)-300:])
	}
	if _, err := e.Edit(EditArgs{Path: "mix.txt", StartLine: 1, NewText: "changed"}); err == nil {
		t.Fatal("line edit accepted after binary tail invalidated the version")
	}
}

func TestReadBinaryInWindowStillFails(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	if err := os.WriteFile(filepath.Join(e.Root, "bin.txt"), []byte("clean\nbad\x00line\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Read(ReadArgs{Path: "bin.txt"}); err == nil ||
		!strings.Contains(err.Error(), "binary") {
		t.Fatalf("read with binary in window = %v, want binary failure", err)
	}
}

func TestReadCleanLargeFileNoBinaryWarning(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	writeNumberedFile(t, e.Root, "big.go", 6000, 3000)
	out, err := e.Read(ReadArgs{Path: "big.go"})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(out, "binary/non-UTF-8") {
		t.Fatal("clean file got a binary warning")
	}
	if _, err := e.Edit(EditArgs{Path: "big.go", StartLine: 1, NewText: "// edited"}); err != nil {
		t.Fatalf("shown line edit on clean file rejected: %v", err)
	}
}

func TestReadBinaryScanCapForHugeFile(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	// ~9 MiB of text with a binary byte inside the first 8 MiB:
	// the capped scan still finds it and warns.
	line := strings.Repeat("x", 99) + "\n"
	var b strings.Builder
	for b.Len() < 9<<20 {
		b.WriteString(line)
	}
	data := []byte(b.String())
	data[1<<20] = 0
	if err := os.WriteFile(filepath.Join(e.Root, "huge.txt"), data, 0600); err != nil {
		t.Fatal(err)
	}
	out, err := e.Read(ReadArgs{Path: "huge.txt"})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "binary/non-UTF-8 content detected outside the shown window") {
		t.Fatalf("huge-file read missing binary warning: tail %q", out[len(out)-300:])
	}
	if len(out) > MaxReadBytes {
		t.Fatalf("read output %d bytes exceeds cap %d", len(out), MaxReadBytes)
	}
}

func TestShownRangeLargeFileWindowGate(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	// ~700 KiB: past the old 256 KiB fast path, under the 8 MiB
	// snapshot cap. Digest, binary scan, and rendering all serve
	// from the single buffered pass.
	writeNumberedFile(t, e.Root, "big.go", 20000, 0)
	if _, err := e.Read(ReadArgs{Path: "big.go", Offset: 10000, Limit: 10}); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Edit(EditArgs{Path: "big.go", StartLine: 10005, NewText: "// edited"}); err != nil {
		t.Fatalf("shown line edit on large file rejected: %v", err)
	}
	if _, err := e.Edit(EditArgs{Path: "big.go", StartLine: 15000, NewText: "// blind"}); err == nil ||
		!strings.Contains(err.Error(), "were not shown by a read") {
		t.Fatalf("unseen line edit on large file = %v, want shown-range rejection", err)
	}
}

func TestReadHugeFileDeepOffsetEstablishesNoVersion(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	line := strings.Repeat("x", 99) + "\n"
	var b strings.Builder
	for b.Len() < 9<<20 {
		b.WriteString(line)
	}
	if err := os.WriteFile(filepath.Join(e.Root, "huge.txt"), []byte(b.String()), 0600); err != nil {
		t.Fatal(err)
	}
	// Deep offset past the 8 MiB buffer still renders by streaming
	// the remainder, but establishes no edit version.
	out, err := e.Read(ReadArgs{Path: "huge.txt", Offset: 90000, Limit: 5})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "90000\t") {
		t.Fatalf("deep-offset read missing line 90000: head %q", out[:min(len(out), 200)])
	}
	if _, err := e.Edit(EditArgs{Path: "huge.txt", StartLine: 90000, NewText: "changed"}); err == nil ||
		!strings.Contains(err.Error(), "known version") {
		t.Fatalf("line edit after huge-file read = %v, want known-version rejection", err)
	}
}

func TestReadHugeFileLiteralReplacementCharNoBinaryWarning(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	// >8 MiB so the streaming binaryScanner validates the head; a
	// literal U+FFFD is valid UTF-8 text, not binary content.
	line := strings.Repeat("x", 99) + "\n"
	var b strings.Builder
	for b.Len() < 9<<20 {
		b.WriteString(line)
	}
	data := []byte(b.String())
	copy(data[1<<20:], []byte("\uFFFD"))
	if err := os.WriteFile(filepath.Join(e.Root, "huge.txt"), data, 0600); err != nil {
		t.Fatal(err)
	}
	out, err := e.Read(ReadArgs{Path: "huge.txt"})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(out, "binary/non-UTF-8") {
		t.Fatalf("literal U+FFFD in huge file got a binary warning: tail %q", out[len(out)-300:])
	}
}
