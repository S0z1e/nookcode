package tools

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"
)

// Short output is returned whole, with the header naming the file.
func TestFormatBashOutputShort(t *testing.T) {
	head := []string{"line 1", "line 2"}
	got := FormatBashOutput(2, 13, false, head, head, "/sessions/s1/bash-output/bash-1-1.log", "/work")
	if !strings.Contains(got, "line 1\nline 2") {
		t.Fatalf("short output not whole:\n%s", got)
	}
	if !strings.Contains(got, "[bash output: 2 lines, 13 bytes; full output in /sessions/s1/bash-output/bash-1-1.log; cwd: /work]") {
		t.Fatalf("header missing or wrong:\n%s", got)
	}
	if strings.Contains(got, "showing first") {
		t.Fatalf("short output should not be truncated:\n%s", got)
	}
}

// Long output shows only head + tail, with the totals and the path.
func TestFormatBashOutputLong(t *testing.T) {
	var head, tail []string
	for i := 1; i <= 30; i++ {
		head = append(head, fmt.Sprintf("head %d", i))
	}
	for i := 371; i <= 400; i++ {
		tail = append(tail, fmt.Sprintf("tail %d", i))
	}
	got := FormatBashOutput(400, 4000, false, head, tail, "/sessions/s1/bash-output/bash-1-2.log", "/work")
	if !strings.Contains(got, "head 1") || !strings.Contains(got, "head 30") {
		t.Fatalf("head missing:\n%s", got)
	}
	if !strings.Contains(got, "tail 371") || !strings.Contains(got, "tail 400") {
		t.Fatalf("tail missing:\n%s", got)
	}
	if strings.Contains(got, "head 31") || strings.Contains(got, "tail 370") {
		t.Fatalf("middle lines leaked into the inline result:\n%s", got)
	}
	if !strings.Contains(got, "showing first 30 and last 30 of 400 lines") {
		t.Fatalf("marker missing:\n%s", got)
	}
	if !strings.Contains(got, "400 lines, 4000 bytes; full output in /sessions/s1/bash-output/bash-1-2.log; cwd: /work") {
		t.Fatalf("header missing:\n%s", got)
	}
}

// Empty output is just the header.
func TestFormatBashOutputEmpty(t *testing.T) {
	got := FormatBashOutput(0, 0, false, nil, nil, "/sessions/s1/bash-output/bash-1-3.log", "/work")
	if !strings.Contains(got, "[bash output: 0 lines, 0 bytes; full output in /sessions/s1/bash-output/bash-1-3.log; cwd: /work]") {
		t.Fatalf("empty header wrong:\n%s", got)
	}
	if strings.Contains(got, "showing first") {
		t.Fatalf("empty output should not be truncated:\n%s", got)
	}
}

// One enormous line is capped inline (the file keeps it whole).
func TestFormatBashOutputHugeLine(t *testing.T) {
	huge := strings.Repeat("x", 100000)
	got := FormatBashOutput(1, 100000, false, []string{capLine(huge)}, []string{capLine(huge)}, "/p.log", "/work")
	if len(got) > bashOutputInlineMaxChars+1000 {
		t.Fatalf("inline result = %d chars, want it bounded near %d", len(got), bashOutputInlineMaxChars)
	}
	if !strings.Contains(got, "line truncated") {
		t.Fatalf("huge line should be marked truncated:\n%s", got[:500])
	}
}

// The sink splits lines correctly across Write boundaries and keeps
// head + tail while a stream is still open. It no longer writes a
// file itself; runBashCmd owns writing the captured bytes to disk.
func TestBashOutputSinkSplitWrites(t *testing.T) {
	sink := newBashOutputSink()
	// Deliberately split mid-line and mid-word.
	for _, chunk := range []string{"li", "ne 1\nline", " 2\nlin", "e 3\npartial"} {
		if _, err := sink.Write([]byte(chunk)); err != nil {
			t.Fatal(err)
		}
	}
	lines, _, _, head, tail := sink.snapshot()
	if lines != 3 {
		t.Fatalf("lines = %d, want 3 (partial line not counted until Close)", lines)
	}
	if len(head) != 3 || head[0] != "line 1" || head[2] != "line 3" {
		t.Fatalf("head = %v", head)
	}
	if len(tail) != 3 || tail[2] != "line 3" {
		t.Fatalf("tail = %v", tail)
	}
	if err := sink.Close(); err != nil {
		t.Fatal(err)
	}
	lines, _, _, _, _ = sink.snapshot()
	if lines != 4 {
		t.Fatalf("lines after Close = %d, want 4 (trailing partial line)", lines)
	}
}

// Streaming accounting retains line totals, head and tail, including a final
// partial line, without scanning the output file again.
func TestBashOutputSinkLineAccounting(t *testing.T) {
	var want strings.Builder
	for i := 1; i <= 100; i++ {
		fmt.Fprintf(&want, "line %d\n", i)
	}
	want.WriteString("partial")
	sink := newBashOutputSink()
	_, _ = sink.Write([]byte(want.String()))
	_ = sink.Close()
	lines, bytes, capped, head, tail := sink.snapshot()
	if lines != 101 {
		t.Fatalf("lines = %d, want 101", lines)
	}
	if bytes != int64(len(want.String())) {
		t.Fatalf("bytes = %d, want %d", bytes, len(want.String()))
	}
	if capped {
		t.Fatal("capped should be false for a small file")
	}
	if len(head) != BashOutputHeadLines || head[0] != "line 1" || head[BashOutputHeadLines-1] != fmt.Sprintf("line %d", BashOutputHeadLines) {
		t.Fatalf("head = %v", head)
	}
	if len(tail) != BashOutputTailLines || tail[0] != fmt.Sprintf("line %d", 101-BashOutputTailLines+1) || tail[BashOutputTailLines-1] != "partial" {
		t.Fatalf("tail = %v", tail)
	}
}

// Concurrent stdout/stderr writers must not corrupt the line
// accounting.
func TestBashOutputSinkConcurrent(t *testing.T) {
	sink := newBashOutputSink()
	var wg sync.WaitGroup
	for w := 0; w < 4; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := 0; i < 25; i++ {
				fmt.Fprintf(sink, "writer %d line %d\n", w, i)
			}
		}(w)
	}
	wg.Wait()
	if err := sink.Close(); err != nil {
		t.Fatal(err)
	}
	lines, _, _, _, _ := sink.snapshot()
	if lines != 100 {
		t.Fatalf("lines = %d, want 100", lines)
	}
}

// A background job's partial output is readable from its file —
// both directly and through the read tool — while the job is still
// running. The finished result is head+tail with the path, and the
// file holds the whole output.
func TestBashBackgroundPartialOutputReadable(t *testing.T) {
	root := t.TempDir()
	outDir := t.TempDir()
	e := &Executor{Root: root, OutputDir: outDir}
	job, err := e.BashBackground(context.Background(), BashArgs{
		Command: `for i in 1 2 3 4 5 6; do echo "line $i"; sleep 0.2; done`,
	})
	if err != nil {
		t.Fatal(err)
	}
	if job.OutputFile == "" {
		t.Fatal("job has no output file")
	}
	if !strings.HasPrefix(job.OutputFile, outDir) {
		t.Fatalf("output file = %q, want it under %q", job.OutputFile, outDir)
	}
	// Poll until at least 2 lines are visible in the file while the
	// job is still running.
	deadline := time.Now().Add(5 * time.Second)
	seen := 0
	for time.Now().Before(deadline) {
		if job.Status() == JobDone {
			break
		}
		data, err := os.ReadFile(job.OutputFile)
		if err != nil {
			if os.IsNotExist(err) {
				time.Sleep(50 * time.Millisecond)
				continue
			}
			t.Fatal(err)
		}
		seen = len(strings.Split(strings.TrimRight(string(data), "\n"), "\n"))
		if seen >= 2 {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if seen < 2 {
		t.Fatalf("only %d lines visible mid-run, want >= 2", seen)
	}
	if job.Status() != JobRunning {
		t.Fatalf("job already done after %d lines; the run must still be in progress", seen)
	}
	// The same partial output is reachable through the read tool,
	// whose jail would otherwise refuse a path outside the root.
	text, err := e.Read(ReadArgs{Path: job.OutputFile})
	if err != nil {
		t.Fatalf("read of output file failed: %v", err)
	}
	if !strings.Contains(text, "line 1") || !strings.Contains(text, "line 2") {
		t.Fatalf("read returned %q, want the partial lines", text)
	}
	select {
	case <-job.Done():
	case <-time.After(5 * time.Second):
		t.Fatal("job did not finish")
	}
	res, _ := job.Result()
	if res.Err != nil {
		t.Fatal(res.Err)
	}
	if !strings.Contains(res.Output, "[bash output: 6 lines") {
		t.Fatalf("result header missing:\n%s", res.Output)
	}
	if !strings.Contains(res.Output, job.OutputFile) {
		t.Fatalf("result has no output path:\n%s", res.Output)
	}
	data, err := os.ReadFile(job.OutputFile)
	if err != nil {
		t.Fatal(err)
	}
	for i := 1; i <= 6; i++ {
		if !strings.Contains(string(data), fmt.Sprintf("line %d", i)) {
			t.Fatalf("file missing line %d:\n%s", i, string(data))
		}
	}
}

// The read exception is narrow: a file under OutputDir reads fine,
// a file outside both the root and OutputDir still fails, and
// Write into the session directory stays refused.
func TestReadOutputDirExceptionIsNarrow(t *testing.T) {
	root := t.TempDir()
	outDir := t.TempDir()
	e := &Executor{Root: root, OutputDir: outDir}
	if err := os.WriteFile(filepath.Join(outDir, "x.log"), []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got, err := e.Read(ReadArgs{Path: filepath.Join(outDir, "x.log")}); err != nil || !strings.Contains(got, "hello") {
		t.Fatalf("read under OutputDir = %q, err = %v", got, err)
	}
	outside := filepath.Join(t.TempDir(), "secret.txt")
	if err := os.WriteFile(outside, []byte("secret"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Read(ReadArgs{Path: outside}); err == nil {
		t.Fatal("read outside root and OutputDir should fail")
	}
	if _, err := e.Write(WriteArgs{Path: filepath.Join(outDir, "evil.txt"), Content: "x"}); err == nil {
		t.Fatal("write into OutputDir should stay refused by the jail")
	}
	if _, err := e.Read(ReadArgs{Path: "x.log"}); err == nil {
		t.Fatal("relative path must not resolve into OutputDir")
	}
}

// Foreground bash with OutputDir writes the file and returns
// head+tail with the path; without OutputDir the old behaviour
// (whole output, no path) is unchanged.
func TestBashForegroundOutputFile(t *testing.T) {
	root := t.TempDir()
	outDir := t.TempDir()
	e := &Executor{Root: root, OutputDir: outDir}
	out, err := e.Bash(context.Background(), BashArgs{Command: "seq 1 200"})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "[bash output: 200 lines") || !strings.Contains(out, "full output in") {
		t.Fatalf("foreground result missing header:\n%s", out[:500])
	}
	if !strings.Contains(out, "200") || strings.Contains(out, "\n100\n") {
		t.Fatalf("foreground result should be head+tail, not the middle:\n%s", out)
	}
	files, err := os.ReadDir(outDir)
	if err != nil || len(files) != 1 {
		t.Fatalf("output files = %v, err = %v", files, err)
	}
	data, err := os.ReadFile(filepath.Join(outDir, files[0].Name()))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), "200\n") || !strings.Contains(string(data), "1\n") {
		t.Fatalf("file missing full output:\n%s", string(data)[:200])
	}
}

// Without OutputDir, bash behaves exactly as before.
func TestBashNoOutputDirLegacy(t *testing.T) {
	e := &Executor{Root: t.TempDir()}
	out, err := e.Bash(context.Background(), BashArgs{Command: "echo hi"})
	if err != nil {
		t.Fatal(err)
	}
	if out != "hi\n" {
		t.Fatalf("legacy output = %q, want \"hi\\n\"", out)
	}
	if strings.Contains(out, "full output in") {
		t.Fatalf("legacy output should carry no path:\n%s", out)
	}
}

func TestBashOutputSinkBoundsUnterminatedLine(t *testing.T) {
	sink := newBashOutputSink()
	chunk := []byte(strings.Repeat("x", 32*1024))
	for range 64 {
		if _, err := sink.Write(chunk); err != nil {
			t.Fatal(err)
		}
		if len(sink.pending) > bashOutputPendingMaxBytes {
			t.Fatalf("pending line retained %d bytes (limit %d)", len(sink.pending), bashOutputPendingMaxBytes)
		}
	}
	_, _ = sink.Write([]byte("\nlast\n"))
	_ = sink.Close()
	lines, bytes, _, head, tail := sink.snapshot()
	if lines != 2 || bytes != 64*int64(len(chunk))+6 || len(head) != 2 || len(tail) != 2 {
		t.Fatalf("lines=%d bytes=%d head=%d tail=%d", lines, bytes, len(head), len(tail))
	}
	if !strings.HasSuffix(head[0], "… [line truncated]") || tail[1] != "last" {
		t.Fatalf("head prefix=%q tail=%q", head[0][:20], tail[1])
	}
}

func TestBashOutputSinkCapsLineAcrossUTF8Chunks(t *testing.T) {
	sink := newBashOutputSink()
	line := strings.Repeat("界", 2000)
	for i := 0; i < len(line); i += 19 {
		end := min(i+19, len(line))
		_, _ = sink.Write([]byte(line[i:end]))
	}
	_, _ = sink.Write([]byte("\r\nnext\r\n"))
	_ = sink.Close()
	lines, bytes, _, head, _ := sink.snapshot()
	if lines != 2 || bytes != int64(len(line)+8) {
		t.Fatalf("lines=%d bytes=%d", lines, bytes)
	}
	if !utf8.ValidString(head[0]) || !strings.HasSuffix(head[0], "… [line truncated]") || head[1] != "next" {
		t.Fatalf("invalid or misplaced line cap: head lengths %d/%d", len(head[0]), len(head[1]))
	}
}

func TestBashOutputSinkScrubsANSIAndCarriageReturns(t *testing.T) {
	sink := newBashOutputSink()
	// Split ANSI CSI and OSC sequences across chunk boundaries.
	chunks := []string{
		"\x1b", "[31mERR", "\x1b[0m plain\n",
		"\x1b]8;;https://example.com\x07link\x1b]8;;\x07\n",
		"dl 10%\rdl 50%\rdl 100%\r\n",
		"trailing\r\n",
		"\r\r\n",
	}
	for _, c := range chunks {
		if _, err := sink.Write([]byte(c)); err != nil {
			t.Fatal(err)
		}
	}
	_ = sink.Close()
	lines, _, _, head, _ := sink.snapshot()
	if lines != 5 {
		t.Fatalf("lines = %d, want 5", lines)
	}
	want := []string{"ERR plain", "link", "dl 100%", "trailing", ""}
	for i := range want {
		if head[i] != want[i] {
			t.Fatalf("head[%d] = %q, want %q", i, head[i], want[i])
		}
	}

	// Huge progress-bar line with embedded \r retains the final frame.
	barSink := newBashOutputSink()
	for i := range 2000 {
		fmt.Fprintf(barSink, "progress %04d/2000 [====]\r", i+1)
	}
	_, _ = barSink.Write([]byte("progress 2000/2000 [DONE]\n"))
	_ = barSink.Close()
	_, _, _, barHead, _ := barSink.snapshot()
	if len(barHead) != 1 || barHead[0] != "progress 2000/2000 [DONE]" {
		t.Fatalf("barHead = %v, want final progress frame", barHead)
	}
}

func TestFormatBashOutputCollapsesRepeatedLines(t *testing.T) {
	head := []string{"start", "dup", "dup", "keep", "wait", "wait", "wait", "wait", "end"}
	got := FormatBashOutput(len(head), 64, false, head, head, "/p.log", "/work")
	if strings.Count(got, "dup\n") != 2 {
		t.Fatalf("run of 2 should stay intact:\n%s", got)
	}
	if !strings.Contains(got, "wait\n... [previous line repeated 3 times] ...\nend") {
		t.Fatalf("run of 4 should collapse:\n%s", got)
	}
}

func TestFormatBashOutputTailPriorityAndAccurateMarker(t *testing.T) {
	head := make([]string, 10)
	for i := range head {
		head[i] = fmt.Sprintf("H%d:%s", i+1, strings.Repeat("h", 400))
	}
	tail := make([]string, 20)
	for i := range tail {
		tail[i] = fmt.Sprintf("T%d:tail-line", i+1)
	}
	opts := BashOutputOptions{MaxChars: 2048, HeadLines: 10, TailLines: 20}
	got := FormatBashOutputWithOptions(500, 50000, false, head, tail, nil, false, opts, "/p.log", "/work")
	if len(got) > opts.MaxChars+64 {
		t.Fatalf("inline output = %d bytes, want <= %d", len(got), opts.MaxChars)
	}
	if !strings.Contains(got, "T20:tail-line") || !strings.Contains(got, "T10:tail-line") {
		t.Fatalf("tail lines should be prioritized over wide head:\n%s", got)
	}
	if strings.Contains(got, "showing first 10 and last 20") {
		t.Fatalf("marker should report actual shown line counts:\n%s", got)
	}
	if !strings.Contains(got, "showing first 1 and last 20 of 500 lines") &&
		!strings.Contains(got, "showing first 0 and last 20 of 500 lines") &&
		!strings.Contains(got, "of 500 lines] ...") {
		t.Fatalf("marker missing accurate format:\n%s", got)
	}
}

func TestFormatBashOutputErrorExcerpts(t *testing.T) {
	sink := newBashOutputSink()
	var buf strings.Builder
	for i := 1; i <= 100; i++ {
		switch i {
		case 42:
			buf.WriteString("FAIL TestMiddleBoom (0.01s)\n")
		case 55:
			buf.WriteString("Error: connection refused at db.go:12\n")
		default:
			fmt.Fprintf(&buf, "info log line %d payload ok\n", i)
		}
	}
	// Feed in chunks that split across the 1024-byte fast-path threshold.
	raw := buf.String()
	for i := 0; i < len(raw); i += 1500 {
		end := min(i+1500, len(raw))
		_, _ = sink.Write([]byte(raw[i:end]))
	}
	_ = sink.Close()
	lines, bytesCount, capped, head, tail, anchors := sink.snapshotWithAnchors()
	opts := defaultBashOutputOptions()

	okOut := FormatBashOutputWithOptions(lines, bytesCount, capped, head, tail, anchors, false, opts, "/p.log", "/work")
	if strings.Contains(okOut, "error excerpts") {
		t.Fatalf("successful output must not include error excerpts:\n%s", okOut)
	}
	failOut := FormatBashOutputWithOptions(lines, bytesCount, capped, head, tail, anchors, true, opts, "/p.log", "/work")
	if !strings.Contains(failOut, "error excerpts") ||
		!strings.Contains(failOut, "L42: FAIL TestMiddleBoom") ||
		!strings.Contains(failOut, "L55: Error: connection refused") {
		t.Fatalf("failed truncated output missing middle error excerpts:\n%s", failOut)
	}
}

func TestBashOutputCustomOptions(t *testing.T) {
	root := t.TempDir()
	outDir := t.TempDir()
	e := &Executor{
		Root:                     root,
		OutputDir:                outDir,
		BashOutputInlineMaxBytes: 1024,
		BashOutputHeadLines:      3,
		BashOutputTailLines:      5,
	}
	out, err := e.Bash(context.Background(), BashArgs{Command: "seq 1 50"})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "showing first 3 and last 5 of 50 lines") {
		t.Fatalf("custom head/tail not applied:\n%s", out)
	}
	if len(out) > 1024 {
		t.Fatalf("custom max bytes not applied: len=%d", len(out))
	}
}
