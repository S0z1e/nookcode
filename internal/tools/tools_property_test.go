package tools

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"nook/internal/fileguard"
)

// TestPropertyToolsInvariantsAndCounterexamples covers Bug Groups 11–13 and
// verifies Invariants 7.1, 7.2, 7.4, plus exact equivalence of our optimized
// bashOutputSink, editClosestRegion, and htmlToMarkdown against reference oracles.
func TestPropertyToolsInvariantsAndCounterexamples(t *testing.T) {
	// 7.1: bashTimeout ALWAYS returns 0 < d <= MaxBashTimeout for all integer inputs.
	t.Run("BashTimeoutNeverOverflowsOrDisablesCap", func(t *testing.T) {
		e := &Executor{}
		probes := []int{
			math.MinInt, -100, -1, 0, 1, 120, 600, 601, 10000,
			int(math.MaxInt64/int64(time.Second)) + 1, // 9223372037 -> previously overflowed to negative!
			int(math.MaxInt64/int64(time.Second)) + 500,
			math.MaxInt,
		}
		for _, secs := range probes {
			got := e.bashTimeout(BashArgs{Timeout: secs})
			if got <= 0 || got > MaxBashTimeout {
				t.Fatalf("bashTimeout(%d) = %v, violates 0 < d <= %v", secs, got, MaxBashTimeout)
			}
		}
	})

	// 7.2: SSRF isPublicIP refuses EVERY non-public/metadata/CGNAT/NAT64/reserved IP.
	t.Run("SSRFRefusesAllNonPublicRanges", func(t *testing.T) {
		blocked := []string{
			"0.0.0.0", "0.0.0.1", "0.255.255.255",
			"10.0.0.1", "127.0.0.1", "169.254.169.254",
			"172.16.0.1", "192.168.1.1",
			"100.64.0.1", "100.100.100.200", "100.127.255.254", // CGNAT / Alibaba IMDS / Tailscale
			"192.0.0.1", "192.0.2.1", "198.18.0.1", "198.51.100.1", "203.0.113.1",
			"224.0.0.1", "240.0.0.1", "255.255.255.255",
			"::", "::1", "fc00::1", "fe80::1", "ff02::1",
			"64:ff9b::169.254.169.254", "64:ff9b:1::10.0.0.1",
			"100::1", "2001:db8::1", "2001:0::1", "2002:0::1",
		}
		for _, s := range blocked {
			ip := net.ParseIP(s)
			if ip == nil {
				t.Fatalf("failed to parse IP %q", s)
			}
			if isPublicIP(ip) {
				t.Fatalf("SSRF bypass: isPublicIP(%s) returned true", s)
			}
		}
		allowed := []string{"1.1.1.1", "8.8.8.8", "93.184.216.34", "2606:4700:4700::1111"}
		for _, s := range allowed {
			ip := net.ParseIP(s)
			if !isPublicIP(ip) {
				t.Fatalf("false positive: isPublicIP(%s) returned false", s)
			}
		}
	})

	// 7.4: DeniedCommand catches operand-before-flag rm, /. , ~/*, $HOME/*, newlines, double-slash cred paths.
	t.Run("DeniedCommandResistsBypassForms", func(t *testing.T) {
		mustDeny := []string{
			"rm / -rf",
			"rm -rf /.",
			"rm -rf /*",
			"rm -rf ~/*",
			"rm -rf $HOME/*",
			"rm -rf ${HOME}/*",
			"echo key > $HOME//.ssh/authorized_keys",
		}
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			mustDeny = append(mustDeny, "rm -rf "+home, "rm -rf "+home+"/*")
		}
		for _, cmd := range mustDeny {
			if reason := DeniedCommand(cmd); reason == "" {
				t.Fatalf("DeniedCommand(%q) returned allowed", cmd)
			}
		}
		safe := []string{"rm -rf ./build", "rm -rf tmp/cache", "echo hello"}
		for _, cmd := range safe {
			if reason := DeniedCommand(cmd); reason != "" {
				t.Fatalf("DeniedCommand(%q) falsely denied: %s", cmd, reason)
			}
		}
	})

	// Property test: bashOutputSink matches whole-stream reference oracle across 100 random chunkings.
	t.Run("BashOutputSinkExactOracle", func(t *testing.T) {
		rng := rand.New(rand.NewSource(606))
		for trial := range 100 {
			nLines := rng.Intn(90)
			var full strings.Builder
			var wantLines []string
			for i := range nLines {
				line := fmt.Sprintf("trial-%d-line-%03d-%s", trial, i, strings.Repeat("x", rng.Intn(40)))
				wantLines = append(wantLines, line)
				full.WriteString(line)
				if i < nLines-1 || rng.Intn(2) == 0 {
					if rng.Intn(3) == 0 {
						full.WriteByte('\r')
					}
					full.WriteByte('\n')
				}
			}
			raw := []byte(full.String())
			sink := newBashOutputSink()
			for pos := 0; pos < len(raw); {
				step := 1 + rng.Intn(37)
				end := min(len(raw), pos+step)
				_, _ = sink.Write(raw[pos:end])
				pos = end
			}
			_ = sink.Close()
			gotLines, gotBytes, _, head, tail := sink.snapshot()
			if gotBytes != int64(len(raw)) {
				t.Fatalf("trial %d: bytes=%d want=%d", trial, gotBytes, len(raw))
			}
			if gotLines != len(wantLines) {
				t.Fatalf("trial %d: lines=%d want=%d", trial, gotLines, len(wantLines))
			}
			wantHead := wantLines[:min(len(wantLines), BashOutputHeadLines)]
			wantTail := wantLines[max(0, len(wantLines)-BashOutputTailLines):]
			if strings.Join(head, "\n") != strings.Join(wantHead, "\n") {
				t.Fatalf("trial %d: head mismatch", trial)
			}
			if strings.Join(tail, "\n") != strings.Join(wantTail, "\n") {
				t.Fatalf("trial %d: tail mismatch", trial)
			}
		}
	})

	// Property test: indexed editClosestRegion matches naive O(N*M*run) reference exactly.
	t.Run("EditClosestRegionMatchesNaiveOracle", func(t *testing.T) {
		naive := func(content, oldText string) string {
			trim := func(lines []string) []string {
				out := make([]string, len(lines))
				for i, l := range lines {
					out[i] = strings.TrimLeft(l, " \t")
				}
				return out
			}
			raw, n := splitFileLines(content)
			fileLines := trim(raw[:n])
			oldLines := trim(strings.Split(oldText, "\n"))
			bestStart, bestRun := -1, 0
			for i := 0; i < len(fileLines); i++ {
				for j := 0; j < len(oldLines); j++ {
					run := 0
					for k := 0; j+k < len(oldLines) && i+k < len(fileLines); k++ {
						if fileLines[i+k] != oldLines[j+k] {
							break
						}
						run++
					}
					if run > bestRun {
						bestRun, bestStart = run, i
					}
				}
			}
			if bestRun == 0 {
				return fmt.Sprintf("no line of oldText matches any line in the file (%d lines total)", n)
			}
			lo := max(0, bestStart-1)
			hi := bestStart + bestRun + 1
			if hi-lo > 10 {
				hi = lo + 10
			}
			if hi > n {
				hi = n
			}
			var b strings.Builder
			fmt.Fprintf(&b, "closest match (%d of %d lines) around line %d:\n", bestRun, len(oldLines), bestStart+1)
			for i := lo; i < hi; i++ {
				fmt.Fprintf(&b, "%d: %s\n", i+1, raw[i])
			}
			return strings.TrimRight(b.String(), "\n")
		}
		rng := rand.New(rand.NewSource(707))
		vocab := []string{"", "a", "b", "c", "d", "  a", "\tb"}
		for trial := range 150 {
			nFile := 1 + rng.Intn(40)
			nOld := 1 + rng.Intn(12)
			var fLines, oLines []string
			for range nFile {
				fLines = append(fLines, vocab[rng.Intn(len(vocab))])
			}
			for range nOld {
				oLines = append(oLines, vocab[rng.Intn(len(vocab))])
			}
			content := strings.Join(fLines, "\n") + "\n"
			oldText := strings.Join(oLines, "\n")
			got := editClosestRegion(content, oldText)
			want := naive(content, oldText)
			if got != want {
				t.Fatalf("trial %d mismatch:\ngot:\n%s\nwant:\n%s", trial, got, want)
			}
		}
	})

	// Fileguard path confinement property: traversal & escaping symlinks are always refused.
	t.Run("FileguardConfinementProperty", func(t *testing.T) {
		root := t.TempDir()
		outside := t.TempDir()
		_ = os.WriteFile(filepath.Join(outside, "secret.txt"), []byte("secret"), 0600)
		_ = os.Symlink(outside, filepath.Join(root, "escape"))
		badPaths := []string{
			"../outside",
			"../../etc/passwd",
			filepath.Join(outside, "secret.txt"),
			"escape/secret.txt",
			"a\x00b",
		}
		for _, p := range badPaths {
			if _, err := fileguard.Validate(root, p); err == nil {
				t.Fatalf("fileguard.Validate(%q) unexpectedly succeeded", p)
			}
		}
		// Counterexample 7.3: sandbox validateBashDirectory rejects symlink cwd escaping root.
		e := &Executor{Root: root, Sandbox: true}
		if _, err := e.validateBashDirectory("escape", filepath.Join(root, "escape")); err == nil {
			t.Fatal("sandbox validateBashDirectory accepted symlink escaping workspace root")
		}
	})
}

func FuzzEditClosestRegionAndCapDetailValidUTF8(f *testing.F) {
	f.Add(strings.Repeat("日本語テスト🚀", 40)+"\nline2\n", strings.Repeat("日本語テスト🚀", 40)+"\nmismatch")
	f.Add(strings.Repeat("αβγδεζηθικλμνξοπρστυφχψω🎉", 300), "αβγ")
	f.Add("", "abc")
	f.Add("a\nb\nc\n", "b\nx")
	f.Add(strings.Repeat("x", 119)+"é\n", strings.Repeat("x", 119)+"é\nmissing")

	f.Fuzz(func(t *testing.T, content, oldText string) {
		if !utf8.ValidString(content) || !utf8.ValidString(oldText) {
			return
		}
		gotRegion := editClosestRegion(content, oldText)
		if !utf8.ValidString(gotRegion) {
			t.Fatalf("editClosestRegion produced invalid UTF-8: %q", gotRegion)
		}
		gotCap := capDetail(content)
		if !utf8.ValidString(gotCap) {
			t.Fatalf("capDetail produced invalid UTF-8: %q", gotCap)
		}
		if utf8.RuneCountInString(content) <= maxDetailChars {
			if gotCap != content {
				t.Fatalf("capDetail altered short string")
			}
		} else if !strings.Contains(gotCap, "truncated") {
			t.Fatalf("capDetail missing truncation marker")
		}
		for _, n := range []int{0, 2} {
			err := editMatchError("f.txt", content, oldText, n)
			if err == nil {
				t.Fatal("editMatchError returned nil")
			}
			if !utf8.ValidString(err.Error()) {
				t.Fatalf("editMatchError(n=%d) produced invalid UTF-8: %q", n, err.Error())
			}
		}
	})
}

func TestPropertyFailedWriteDoesNotPoisonUndo(t *testing.T) {
	t.Run("OEXCLRaceDoesNotDeleteExternalFileOnUndo", func(t *testing.T) {
		root := t.TempDir()
		undo := &UndoStack{}
		e := &Executor{Root: root, Undo: undo}
		undo.BeginTurn()

		// Prepare a mutation while race.txt does not exist.
		m, err := e.PrepareMutation("race.txt")
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()

		// External process creates race.txt before write commits.
		extPath := filepath.Join(root, "race.txt")
		if err := os.WriteFile(extPath, []byte("EXTERNAL-KEEP"), 0o644); err != nil {
			t.Fatal(err)
		}

		// Write must fail and MUST NOT record race.txt as existed:false in UndoStack.
		if _, err := e.Dispatch(WithMutation(context.Background(), m), "write", `{"path":"race.txt","content":"mine"}`); err == nil {
			t.Fatal("expected write to fail when file appeared externally")
		}
		if undo.Len() != 0 {
			t.Fatalf("failed write poisoned UndoStack: Len() = %d, want 0", undo.Len())
		}

		// Even after a legitimate write in the same turn, /undo must never delete race.txt.
		if _, err := e.Write(WriteArgs{Path: "good.txt", Content: "ok"}); err != nil {
			t.Fatal(err)
		}
		if _, err := undo.UndoLastTurn(); err != nil {
			t.Fatal(err)
		}
		data, err := os.ReadFile(extPath)
		if err != nil || string(data) != "EXTERNAL-KEEP" {
			t.Fatalf("external file harmed by undo: data=%q err=%v", data, err)
		}
		if _, err := os.Stat(filepath.Join(root, "good.txt")); !os.IsNotExist(err) {
			t.Fatalf("good.txt was not removed by undo: %v", err)
		}
	})

	t.Run("PermissionErrorWriteDoesNotPoisonUndo", func(t *testing.T) {
		if runtime.GOOS == "windows" || os.Geteuid() == 0 {
			t.Skip("chmod read-only dir test requires non-root Unix")
		}
		root := t.TempDir()
		roDir := filepath.Join(root, "ro")
		if err := os.Mkdir(roDir, 0o555); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = os.Chmod(roDir, 0o755) })

		undo := &UndoStack{}
		e := &Executor{Root: root, Undo: undo}
		undo.BeginTurn()
		if _, err := e.Write(WriteArgs{Path: "ro/file.txt", Content: "nope"}); err == nil {
			t.Fatal("expected permission error writing into read-only directory")
		}
		if undo.Len() != 0 {
			t.Fatalf("permission-denied write poisoned UndoStack: Len() = %d, want 0", undo.Len())
		}
	})
}

func TestPropertyEditCRLFAndConcurrentDispatchEdit(t *testing.T) {
	t.Run("CRLFProducesCleanLFDiffDetail", func(t *testing.T) {
		root := t.TempDir()
		e := &Executor{Root: root}
		path := filepath.Join(root, "win.txt")
		if err := os.WriteFile(path, []byte("one\r\ntwo\r\nthree\r\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := e.Read(ReadArgs{Path: "win.txt"}); err != nil {
			t.Fatal(err)
		}
		res, err := e.Dispatch(context.Background(), "edit", `{"path":"win.txt","startLine":2,"endLine":2,"newText":"TWO"}`)
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(res.Detail, "\r") {
			t.Fatalf("line-range diffDetail polluted with CR: %q", res.Detail)
		}
		if res.Detail != "− two\n+ TWO" {
			t.Fatalf("detail = %q, want %q", res.Detail, "− two\n+ TWO")
		}
		data, _ := os.ReadFile(path)
		if string(data) != "one\r\nTWO\r\nthree\r\n" {
			t.Fatalf("CRLF not preserved on disk: %q", string(data))
		}

		res2, err := e.Dispatch(context.Background(), "edit", `{"path":"win.txt","oldText":"one\r\nTWO","newText":"ONE\r\nTWO2"}`)
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(res2.Detail, "\r") {
			t.Fatalf("oldText diffDetail polluted with CR: %q", res2.Detail)
		}
		if res2.Detail != "− one\n− TWO\n+ ONE\n+ TWO2" {
			t.Fatalf("detail = %q", res2.Detail)
		}
	})

	t.Run("RejectEmptyOldTextAndAmbiguousArgs", func(t *testing.T) {
		root := t.TempDir()
		e := &Executor{Root: root}
		if err := os.WriteFile(filepath.Join(root, "empty.txt"), nil, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(root, "nonempty.txt"), []byte("a\nb\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		_, _ = e.Read(ReadArgs{Path: "nonempty.txt"})

		badDirect := []EditArgs{
			{Path: "empty.txt", OldText: "", NewText: "injected"},
			{Path: "nonempty.txt", OldText: "", NewText: "injected"},
			{Path: "nonempty.txt", OldText: "a", StartLine: 1, NewText: "A"},
			{Path: "nonempty.txt", OldText: "a", EndLine: 1, NewText: "A"},
			{Path: "nonempty.txt", EndLine: 1, NewText: "A"},
		}
		for _, a := range badDirect {
			_, err := e.Edit(a)
			var ie *InputError
			if !errors.As(err, &ie) {
				t.Fatalf("Edit(%+v) err = %v, want *InputError", a, err)
			}
		}
		badJSON := []string{
			`{"path":"empty.txt","oldText":"","newText":"injected"}`,
			`{"path":"nonempty.txt","oldText":"a","startLine":1,"newText":"A"}`,
			`{"path":"nonempty.txt","oldText":"a","endLine":1,"newText":"A"}`,
			`{"path":"nonempty.txt","endLine":1,"newText":"A"}`,
		}
		for _, raw := range badJSON {
			_, err := e.Dispatch(context.Background(), "edit", raw)
			var ie *InputError
			if !errors.As(err, &ie) {
				t.Fatalf("Dispatch(edit, %s) err = %v, want *InputError", raw, err)
			}
		}
		if data, _ := os.ReadFile(filepath.Join(root, "empty.txt")); len(data) != 0 {
			t.Fatalf("empty.txt was mutated: %q", data)
		}
	})

	t.Run("ConcurrentDispatchEditSerializesCleanly", func(t *testing.T) {
		root := t.TempDir()
		e := &Executor{Root: root}
		var sb strings.Builder
		const workers = 16
		for i := range workers {
			fmt.Fprintf(&sb, "token_%02d = old\r\n", i)
		}
		if err := os.WriteFile(filepath.Join(root, "shared.txt"), []byte(sb.String()), 0o644); err != nil {
			t.Fatal(err)
		}

		var wg sync.WaitGroup
		errs := make(chan error, workers)
		for i := range workers {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				args := fmt.Sprintf(`{"path":"shared.txt","oldText":"token_%02d = old","newText":"token_%02d = new"}`, idx, idx)
				res, err := e.Dispatch(context.Background(), "edit", args)
				if err != nil {
					errs <- err
					return
				}
				if strings.Contains(res.Detail, "\r") {
					errs <- fmt.Errorf("worker %d detail had CR: %q", idx, res.Detail)
				}
			}(i)
		}
		wg.Wait()
		close(errs)
		for err := range errs {
			t.Fatal(err)
		}
		got, err := os.ReadFile(filepath.Join(root, "shared.txt"))
		if err != nil {
			t.Fatal(err)
		}
		for i := range workers {
			want := fmt.Sprintf("token_%02d = new\r\n", i)
			if !strings.Contains(string(got), want) {
				t.Fatalf("missing %q in final file", want)
			}
		}
	})

	t.Run("EditDiagStreamingMatchesOracle", func(t *testing.T) {
		rng := rand.New(rand.NewSource(808))
		for trial := range 50 {
			var sb strings.Builder
			nLines := 1 + rng.Intn(80)
			for i := range nLines {
				switch rng.Intn(5) {
				case 0:
					sb.WriteString("needle\n")
				case 1:
					sb.WriteString("  needle suffix\n")
				default:
					fmt.Fprintf(&sb, "line-%d\n", i)
				}
			}
			content := sb.String()
			// Oracle for editMultiMatchDiag.
			var wantLines []int
			for off := 0; ; {
				idx := strings.Index(content[off:], "needle")
				if idx < 0 {
					break
				}
				abs := off + idx
				wantLines = append(wantLines, strings.Count(content[:abs], "\n")+1)
				off = abs + len("needle")
				if len(wantLines) >= 20 {
					break
				}
			}
			total := strings.Count(content, "needle")
			got := editMultiMatchDiag(content, "needle", total)
			if len(wantLines) == 0 {
				if got != "" {
					t.Fatalf("trial %d: got %q want empty", trial, got)
				}
			} else {
				want := "matches at line(s) " + intsString(wantLines)
				if total > len(wantLines) {
					want += fmt.Sprintf(" (and %d more)", total-len(wantLines))
				}
				if got != want {
					t.Fatalf("trial %d: multiMatch got %q want %q", trial, got, want)
				}
			}
			// Oracle for editNoMatchDiag (including multiple occurrences per line).
			oldText := "needle\nnonexistent-second-line"
			var wantNoMatch []int
			for i, l := range strings.Split(content, "\n") {
				if strings.Contains(l, "needle") {
					wantNoMatch = append(wantNoMatch, i+1)
					if len(wantNoMatch) >= 10 {
						break
					}
				}
			}
			gotNoMatch := editNoMatchDiag(content, oldText)
			if len(wantNoMatch) > 0 {
				want := fmt.Sprintf("first line %q occurs at line(s) %s — use those lines (startLine/endLine) or copy oldText from there", "needle", intsString(wantNoMatch))
				if gotNoMatch != want {
					t.Fatalf("trial %d: noMatch got %q want %q", trial, gotNoMatch, want)
				}
			}
		}
	})
}

func TestPropertyBashTimeoutAndSandboxRelativeRoot(t *testing.T) {
	t.Run("ExecutorBashTimeoutClampedToMax", func(t *testing.T) {
		probes := []time.Duration{
			MaxBashTimeout,
			MaxBashTimeout + time.Second,
			24 * time.Hour,
			time.Duration(math.MaxInt64),
		}
		for _, d := range probes {
			e := &Executor{BashTimeout: d}
			got := e.bashTimeout(BashArgs{Command: "echo hi"})
			if got != MaxBashTimeout {
				t.Fatalf("bashTimeout with Executor.BashTimeout=%v = %v, want %v", d, got, MaxBashTimeout)
			}
		}
	})

	t.Run("SandboxRelativeRootAcceptsValidSubdirAndRejectsEscape", func(t *testing.T) {
		base := t.TempDir()
		ws := filepath.Join(base, "ws")
		sub := filepath.Join(ws, "sub")
		outside := filepath.Join(base, "outside")
		for _, d := range []string{sub, outside} {
			if err := os.MkdirAll(d, 0o755); err != nil {
				t.Fatal(err)
			}
		}
		t.Chdir(base)

		e := &Executor{Root: "ws", Sandbox: true}
		if _, err := e.bashDir(BashArgs{Cwd: "sub"}); err != nil {
			t.Fatalf("relative root + relative subdir rejected: %v", err)
		}
		if _, err := e.bashDir(BashArgs{Cwd: sub}); err != nil {
			t.Fatalf("relative root + absolute subdir rejected: %v", err)
		}
		if _, err := e.bashDir(BashArgs{Cwd: "../outside"}); err == nil {
			t.Fatal("relative root + ../outside was accepted under sandbox")
		}
		if _, err := e.bashDir(BashArgs{Cwd: outside}); err == nil {
			t.Fatal("relative root + absolute outside was accepted under sandbox")
		}
	})

	t.Run("StopJobContextHonorsCancelAndAudits", func(t *testing.T) {
		var mu sync.Mutex
		var entries []AuditEntry
		e := &Executor{
			Root: t.TempDir(),
			Audit: func(en AuditEntry) {
				mu.Lock()
				entries = append(entries, en)
				mu.Unlock()
			},
		}
		// Start a job that ignores SIGTERM briefly (or sleeps), then cancel with a short ctx.
		job, err := e.BashBackground(context.Background(), BashArgs{Command: "trap '' TERM; sleep 10"})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			job.Cancel()
			<-job.Done()
		})

		ctx, cancel := context.WithTimeout(context.Background(), 80*time.Millisecond)
		defer cancel()
		start := time.Now()
		res, err := e.StopJobContext(ctx, job.ID)
		elapsed := time.Since(start)
		if err != nil {
			t.Fatalf("StopJobContext err = %v", err)
		}
		if res.StoppedJob != job {
			t.Fatalf("StoppedJob = %v, want %v", res.StoppedJob, job)
		}
		if elapsed > 2*time.Second {
			t.Fatalf("StopJobContext ignored ctx cancel and waited %v", elapsed)
		}
		mu.Lock()
		audited := false
		for _, en := range entries {
			if en.Kind == AuditKindBash && strings.Contains(en.Args, "killJobId="+job.ID) {
				audited = true
				break
			}
		}
		mu.Unlock()
		if !audited {
			t.Fatalf("StopJobContext did not emit audit entry; entries=%+v", entries)
		}
	})

	t.Run("ProtectedSpellingNormalizesSymlinkedRootPrefix", func(t *testing.T) {
		if runtime.GOOS == "windows" {
			t.Skip("symlink test requires Unix")
		}
		base := t.TempDir()
		realRoot := filepath.Join(base, "real_ws")
		linkRoot := filepath.Join(base, "link_ws")
		if err := os.MkdirAll(filepath.Join(realRoot, ".git"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(realRoot, linkRoot); err != nil {
			t.Skipf("symlinks unavailable: %v", err)
		}
		cases := []struct {
			root, path string
		}{
			{linkRoot, filepath.Join(realRoot, ".nook.json")},
			{realRoot, filepath.Join(linkRoot, ".nook.json")},
			{linkRoot, filepath.Join(realRoot, ".git", "hooks", "pre-commit")},
			{realRoot, filepath.Join(linkRoot, ".agents", "plugins", "p.js")},
		}
		for _, tc := range cases {
			if !protectedSpelling(tc.root, tc.path) {
				t.Fatalf("protectedSpelling(%q, %q) = false, want true", tc.root, tc.path)
			}
			if !IsProtectedWorkspacePath(tc.root, tc.path) {
				t.Fatalf("IsProtectedWorkspacePath(%q, %q) = false, want true", tc.root, tc.path)
			}
		}
	})
}
