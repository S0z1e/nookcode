// Bash output files (output-to-file batch). Every bash execution
// writes its FULL stdout+stderr to a per-call file under the
// executor's OutputDir (session-scoped, set by app.Setup), and the
// observation returned to the model carries only head + tail plus
// the file's path. Per-file and session quotas stop excessive capture. The
// file grows while a background job runs, so
// the model can read partial output mid-run with the read tool —
// the pull affordance every surveyed production agent has (Claude
// reads an output file, OpenCode a synthetic task message, Codex
// wait_agent). Without OutputDir a temporary capture file backs a bounded
// inline result.
package tools

import (
	"bytes"
	"context"
	"crypto/rand"
	"fmt"
	"nook/internal/textutil"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"unicode/utf8"
)

const (
	// BashOutputHeadLines / BashOutputTailLines are the default lines
	// of a long bash output the model sees inline.
	BashOutputHeadLines = 10
	BashOutputTailLines = 30
	// bashOutputInlineMaxChars bounds the default inline result (head+tail
	// and optional error excerpts) so verbose output stays compact in context;
	// the full output is always in the file.
	bashOutputInlineMaxChars = 8 * 1024
	// bashOutputMaxLineChars caps one stored head/tail/excerpt line in the
	// inline result; the file keeps the line whole.
	bashOutputMaxLineChars = 1536
	// bashOutputPendingMaxBytes bounds the raw in-flight line buffer before
	// ANSI stripping and carriage-return collapsing run.
	bashOutputPendingMaxBytes = bashOutputMaxLineChars * 4
	// bashOutputMaxAnchors caps how many middle error-anchor lines are kept
	// for failed, truncated bash outputs.
	bashOutputMaxAnchors = 20
	// bashPreviewMaxChars preserves the 32 KiB stopped-job reconciliation
	// preview budget (aligned with agent.toolResultMaxChars / job_delivery.go),
	// independent of the smaller 8 KiB inline bash result cap.
	bashPreviewMaxChars = 32 * 1024
	// OutputFileMaxBytes caps one output file on disk: a command
	// spewing output for the whole 600s timeout must not fill the
	// disk. Past the cap the file stops growing and the inline
	// result says so; the file still holds the first 64 MiB.
	OutputFileMaxBytes = 64 << 20
)

// BashOutputOptions controls how bash output is captured and formatted inline.
// Zero fields fall back to package defaults.
type BashOutputOptions struct {
	MaxChars  int
	HeadLines int
	TailLines int
}

func defaultBashOutputOptions() BashOutputOptions {
	return BashOutputOptions{
		MaxChars:  bashOutputInlineMaxChars,
		HeadLines: BashOutputHeadLines,
		TailLines: BashOutputTailLines,
	}
}

func normalizeBashOutputOptions(opts BashOutputOptions) BashOutputOptions {
	if opts.MaxChars <= 0 {
		opts.MaxChars = bashOutputInlineMaxChars
	}
	if opts.HeadLines <= 0 {
		opts.HeadLines = BashOutputHeadLines
	}
	if opts.TailLines <= 0 {
		opts.TailLines = BashOutputTailLines
	}
	return opts
}

func (e *Executor) bashOutputConfig() BashOutputOptions {
	opts := defaultBashOutputOptions()
	if e == nil {
		return opts
	}
	if e.BashOutputInlineMaxBytes > 0 {
		opts.MaxChars = e.BashOutputInlineMaxBytes
	}
	if e.BashOutputHeadLines > 0 {
		opts.HeadLines = e.BashOutputHeadLines
	}
	if e.BashOutputTailLines > 0 {
		opts.TailLines = e.BashOutputTailLines
	}
	return opts
}

// bashAnchor records a high-signal failure line seen after head lines.
type bashAnchor struct {
	lineNo int
	text   string
}

// BashOutputPreview keeps captured output and its capture notice separate from paths.
// A missing tail means Head contains the whole (short) output.
type BashOutputPreview struct {
	Head, Tail string
	Notice     string
}

func bashPreview(head, tail []string, whole bool) BashOutputPreview {
	return bashPreviewWithLimit(head, tail, whole, bashPreviewMaxChars)
}

func bashPreviewWithLimit(head, tail []string, whole bool, maxChars int) BashOutputPreview {
	if maxChars <= 0 {
		maxChars = bashOutputInlineMaxChars
	}
	// Cuts must see valid UTF-8: a raw continuation byte at the cut can
	// otherwise move it past valid output at the beginning of the buffer.
	first := strings.ToValidUTF8(strings.Join(collapseRepeatedLines(head), "\n"), "\uFFFD")
	last := strings.ToValidUTF8(strings.Join(collapseRepeatedLines(tail), "\n"), "\uFFFD")
	if whole && len(first) <= maxChars {
		return BashOutputPreview{Head: first}
	}
	// Favor the tail (where build/test failures usually live), sharing slack.
	headLimit := min(len(first), maxChars*30/100)
	tailLimit := min(len(last), maxChars-headLimit)
	remaining := maxChars - headLimit - tailLimit
	extraTail := min(remaining, len(last)-tailLimit)
	tailLimit += extraTail
	headLimit += min(remaining-extraTail, len(first)-headLimit)
	return BashOutputPreview{Head: textutil.Prefix(first, headLimit), Tail: textutil.Suffix(last, tailLimit)}
}

// bashOutputSink retains bounded prefixes of the first and last lines plus
// middle error anchors while counting all raw captured bytes and lines.
// runBashCmd feeds it as output is written, so a giant unterminated line
// never requires re-reading or buffering the whole file. Safe for concurrent use.
type bashOutputSink struct {
	mu         sync.Mutex
	headCap    int
	tailCap    int
	pending    []byte // raw bytes of the current, unterminated line
	lines      int
	bytes      int64
	head       []string
	tailRing   [][]byte
	tailPos    int
	tailCount  int
	anchors    []bashAnchor
	anchorSeen map[string]struct{}
	capped     bool // fed more than OutputFileMaxBytes
	closed     bool
}

func newBashOutputSink() *bashOutputSink {
	return newBashOutputSinkWithOptions(defaultBashOutputOptions())
}

func newBashOutputSinkWithOptions(opts BashOutputOptions) *bashOutputSink {
	opts = normalizeBashOutputOptions(opts)
	return &bashOutputSink{
		headCap:  opts.HeadLines,
		tailCap:  opts.TailLines,
		tailRing: make([][]byte, opts.TailLines),
	}
}

// Write feeds p through the line splitter. A line is text
// terminated by '\n'; a trailing partial line is counted when
// Close flushes it.
func (s *bashOutputSink) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return len(p), nil
	}
	if !s.capped && s.bytes+int64(len(p)) > OutputFileMaxBytes {
		s.capped = true
	}
	s.bytes += int64(len(p))
	written := len(p)
	// Fast path: once head is full and no partial line is pending, if p has
	// more than tailCap newlines and either we already collected max anchors or
	// p has no error-anchor keyword, count skipped newlines in bulk with SIMD
	// bytes.Count and only parse the final tailCap lines.
	if len(s.pending) == 0 && len(s.head) == s.headCap && len(p) > 1024 &&
		(len(s.anchors) >= bashOutputMaxAnchors || !mayContainErrorAnchor(p)) {
		if cut := findTailWindowStart(p, s.tailCap); cut >= 0 {
			s.lines += bytes.Count(p[:cut], newlineByte)
			p = p[cut:]
		}
	}
	for len(p) > 0 {
		i := bytes.IndexByte(p, '\n')
		part := p
		if i >= 0 {
			part = p[:i]
		}
		if len(s.pending) == 0 && i >= 0 {
			// Fast path: full line lies inside p with no pending bytes.
			s.addLineBytes(part)
			p = p[i+1:]
			continue
		}
		s.appendPending(part)
		if i < 0 {
			break
		}
		s.addLineBytes(s.pending)
		s.pending = s.pending[:0]
		p = p[i+1:]
	}
	return written, nil
}

// appendPending appends part to s.pending while keeping memory bounded and
// preserving the latest carriage-return progress frame when a huge line uses
// embedded '\r' updates. Callers hold s.mu.
func (s *bashOutputSink) appendPending(part []byte) {
	if len(s.pending)+len(part) > bashOutputPendingMaxBytes {
		if collapsed := collapseCarriageReturns(s.pending); len(collapsed) < len(s.pending) {
			s.pending = append(s.pending[:0], collapsed...)
		}
		if bytes.IndexByte(part, '\r') >= 0 {
			if last := lastNonEmptyCRSegment(part); len(last) > 0 && len(last) < len(part) {
				s.pending = append(s.pending[:0], last...)
				if len(s.pending) > bashOutputPendingMaxBytes {
					s.pending = s.pending[:bashOutputPendingMaxBytes]
				}
				return
			}
		}
	}
	if len(s.pending) >= bashOutputPendingMaxBytes {
		return
	}
	keep := min(len(part), bashOutputPendingMaxBytes-len(s.pending))
	s.pending = append(s.pending, part[:keep]...)
}

var newlineByte = []byte{'\n'}

// findTailWindowStart returns the byte offset just after the (tailLines+1)-th
// newline from the end of p, or -1 if p contains <= tailLines newlines.
// All lines ending before the returned offset are guaranteed to be evicted
// from tailRing by the tailLines complete lines that follow.
func findTailWindowStart(p []byte, tailLines int) int {
	end := len(p)
	for n := 0; n <= tailLines; n++ {
		i := bytes.LastIndexByte(p[:end], '\n')
		if i < 0 {
			return -1
		}
		end = i
	}
	return end + 1
}

// addLineBytes records one complete line. Callers hold s.mu.
func (s *bashOutputSink) addLineBytes(line []byte) {
	if len(line) > 0 && line[len(line)-1] == '\r' {
		line = line[:len(line)-1]
	}
	s.lines++
	rawClean := sanitizeBashLineBytes(line)
	if !utf8.ValidString(rawClean) {
		rawClean = strings.ToValidUTF8(rawClean, "\uFFFD")
	}
	clean := capLine(rawClean)
	if len(s.head) < s.headCap {
		s.head = append(s.head, clean)
	} else if len(s.anchors) < bashOutputMaxAnchors && isErrorAnchorLine(clean) {
		if s.anchorSeen == nil {
			s.anchorSeen = make(map[string]struct{}, bashOutputMaxAnchors)
		}
		if _, dup := s.anchorSeen[clean]; !dup {
			s.anchorSeen[clean] = struct{}{}
			s.anchors = append(s.anchors, bashAnchor{lineNo: s.lines, text: clean})
		}
	}
	tailClean := capTailLine(rawClean)
	slot := s.tailRing[s.tailPos]
	s.tailRing[s.tailPos] = append(slot[:0], tailClean...)
	s.tailPos = (s.tailPos + 1) % s.tailCap
	if s.tailCount < s.tailCap {
		s.tailCount++
	}
}

// collapseCarriageReturns resolves progress-bar overwrites on a single line,
// retaining the final non-empty segment separated by '\r'.
func collapseCarriageReturns(line []byte) []byte {
	if bytes.IndexByte(line, '\r') < 0 {
		return line
	}
	return lastNonEmptyCRSegment(line)
}

func lastNonEmptyCRSegment(line []byte) []byte {
	end := len(line)
	for end > 0 {
		i := bytes.LastIndexByte(line[:end], '\r')
		if i < 0 {
			if end > 0 {
				return line[:end]
			}
			break
		}
		if i+1 < end {
			return line[i+1 : end]
		}
		end = i
	}
	return nil
}

// stripANSI removes ANSI/VT escape sequences (CSI, OSC, charset designations,
// and common two-byte ESC sequences) without regex overhead.
func stripANSI(s string) string {
	if strings.IndexByte(s, '\x1b') < 0 {
		return s
	}
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); {
		if s[i] != '\x1b' {
			b.WriteByte(s[i])
			i++
			continue
		}
		if i+1 >= len(s) {
			break
		}
		switch s[i+1] {
		case '[': // CSI sequence: ESC [ [0x20-0x3F]* [0x40-0x7E]
			i += 2
			for i < len(s) && s[i] >= 0x20 && s[i] <= 0x3f {
				i++
			}
			if i < len(s) && s[i] >= 0x40 && s[i] <= 0x7e {
				i++
			}
		case ']': // OSC sequence: ESC ] ... (BEL | ESC \)
			i += 2
			for i < len(s) {
				if s[i] == 0x07 {
					i++
					break
				}
				if s[i] == '\x1b' && i+1 < len(s) && s[i+1] == '\\' {
					i += 2
					break
				}
				i++
			}
		case '(', ')', '*', '+', '#', '%': // Charset / DEC line attributes
			i += 3
		default:
			if s[i+1] >= 0x40 && s[i+1] <= 0x5f {
				i += 2
			} else {
				i++
			}
		}
	}
	return b.String()
}

func sanitizeBashLineBytes(line []byte) string {
	line = collapseCarriageReturns(line)
	if len(line) == 0 {
		return ""
	}
	return stripANSI(string(line))
}

var errorAnchorPrefilters = [][]byte{
	[]byte("FAIL"),
	[]byte("ERROR"),
	[]byte("Error:"),
	[]byte("error:"),
	[]byte("error TS"),
	[]byte("panic:"),
	[]byte("Traceback"),
	[]byte("fatal:"),
	[]byte("FATAL"),
	[]byte("AssertionError"),
	[]byte("SyntaxError"),
	[]byte("TypeError"),
	[]byte("ReferenceError"),
	[]byte("undefined:"),
	[]byte("cannot find"),
	[]byte("compilation failed"),
	[]byte("build failed"),
}

func mayContainErrorAnchor(p []byte) bool {
	for _, kw := range errorAnchorPrefilters {
		if bytes.Contains(p, kw) {
			return true
		}
	}
	return false
}

func isErrorAnchorLine(s string) bool {
	if len(s) == 0 {
		return false
	}
	for _, kw := range errorAnchorPrefilters {
		if strings.Contains(s, string(kw)) {
			return true
		}
	}
	return false
}

// collapseRepeatedLines folds consecutive identical runs of length >= 3 into
// one copy plus a count notice. Short duplicates (1 or 2 lines) stay intact.
func collapseRepeatedLines(lines []string) []string {
	if len(lines) < 3 {
		return lines
	}
	out := make([]string, 0, len(lines))
	for i := 0; i < len(lines); {
		j := i + 1
		for j < len(lines) && lines[j] == lines[i] {
			j++
		}
		run := j - i
		if run >= 3 {
			out = append(out, lines[i], fmt.Sprintf("... [previous line repeated %d times] ...", run-1))
		} else {
			out = append(out, lines[i:j]...)
		}
		i = j
	}
	return out
}

// capLine bounds one inline line; the file keeps it whole.
func capLine(line string) string {
	if len(line) <= bashOutputMaxLineChars {
		return line
	}
	return textutil.Prefix(line, bashOutputMaxLineChars) + "… [line truncated]"
}

// capTailLine bounds a stored tail line while keeping both ends so a trailing
// diagnostic on a long binary or minified line survives into the preview.
func capTailLine(line string) string {
	if len(line) <= bashOutputMaxLineChars {
		return line
	}
	head := bashOutputMaxLineChars / 2
	tail := bashOutputMaxLineChars - head
	return textutil.Prefix(line, head) + "… [line truncated] …" + textutil.Suffix(line, tail)
}

// Close flushes a trailing partial line as a line (when non-empty).
// It is safe to call twice.
func (s *bashOutputSink) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true
	if len(s.pending) > 0 {
		s.addLineBytes(s.pending)
		s.pending = nil
	}
	return nil
}

// snapshot returns the totals and the head/tail lines for formatting.
func (s *bashOutputSink) snapshot() (lines int, bytes int64, capped bool, head, tail []string) {
	lines, bytes, capped, head, tail, _ = s.snapshotWithAnchors()
	return
}

// snapshotWithAnchors returns totals, head/tail lines, and any middle error anchors.
func (s *bashOutputSink) snapshotWithAnchors() (lines int, bytes int64, capped bool, head, tail []string, anchors []bashAnchor) {
	s.mu.Lock()
	defer s.mu.Unlock()
	head = append([]string(nil), s.head...)
	if s.tailCount > 0 {
		tail = make([]string, s.tailCount)
		start := 0
		if s.tailCount == s.tailCap {
			start = s.tailPos
		}
		for i := range s.tailCount {
			raw := s.tailRing[(start+i)%s.tailCap]
			tail[i] = string(raw)
		}
	}
	if len(s.anchors) > 0 {
		anchors = append([]bashAnchor(nil), s.anchors...)
	}
	return s.lines, s.bytes, s.capped, head, tail, anchors
}

// FormatBashOutput renders the inline result using default options without error excerpts.
func FormatBashOutput(lines int, bytes int64, fileCapped bool, head, tail []string, path, cwd string) string {
	return FormatBashOutputWithOptions(lines, bytes, fileCapped, head, tail, nil, false, defaultBashOutputOptions(), path, cwd)
}

// FormatBashOutputWithOptions renders the inline result for a finished (or
// timed-out) bash call: a header line with the totals, the output file's path
// and the directory the call ran in, then the whole output when short, else
// head + optional middle error excerpts (when failed) + tail with accurate
// line counts and tail-priority budget allocation. The header comes first so
// it survives every downstream cap.
func FormatBashOutputWithOptions(lines int, bytes int64, fileCapped bool, head, tail []string, anchors []bashAnchor, failed bool, opts BashOutputOptions, path, cwd string) string {
	opts = normalizeBashOutputOptions(opts)
	var b strings.Builder
	fmt.Fprintf(&b, "[bash output: %d lines, %d bytes; full output in %s; cwd: %s]", lines, bytes, path, cwd)
	if fileCapped {
		fmt.Fprintf(&b, " [output file capped at %d bytes]", OutputFileMaxBytes)
	}
	if lines == 0 {
		return b.String()
	}
	b.WriteString("\n")
	// Short output with no gap between head and tail: show whole when it fits.
	if lines <= len(head) || lines <= len(head)+len(tail) {
		var combined []string
		if lines <= len(head) {
			combined = head
		} else {
			overlap := len(head) + len(tail) - lines
			combined = make([]string, 0, lines)
			combined = append(combined, head...)
			if overlap < len(tail) {
				combined = append(combined, tail[overlap:]...)
			}
		}
		whole := strings.Join(collapseRepeatedLines(combined), "\n")
		if len(b.String())+len(whole) <= opts.MaxChars {
			b.WriteString(whole)
			return b.String()
		}
	}

	headClean := collapseRepeatedLines(head)
	tailClean := collapseRepeatedLines(tail)

	var midAnchors []bashAnchor
	if failed && len(anchors) > 0 {
		tailStart := lines - len(tail)
		for _, a := range anchors {
			if a.lineNo > len(head) && a.lineNo <= tailStart {
				midAnchors = append(midAnchors, a)
			}
		}
	}

	const markerReserve = 180
	avail := opts.MaxChars - len(b.String()) - markerReserve
	if avail < 64 {
		avail = 64
	}

	var headSel, tailSel []string
	var headShown, tailShown int
	var anchorSel []string
	if len(midAnchors) > 0 {
		anchorLines := make([]string, len(midAnchors))
		for i, a := range midAnchors {
			anchorLines[i] = fmt.Sprintf("L%d: %s", a.lineNo, a.text)
		}
		headNeed := joinedLen(headClean)
		anchorNeed := joinedLen(anchorLines)
		tailNeed := joinedLen(tailClean)

		headBudget := min(headNeed, avail*15/100)
		anchorBudget := min(anchorNeed, avail*40/100)
		tailBudget := min(tailNeed, avail-headBudget-anchorBudget)
		// Share slack: tail first, then error excerpts, then head.
		slack := avail - headBudget - anchorBudget - tailBudget
		if add := min(slack, tailNeed-tailBudget); add > 0 {
			tailBudget += add
			slack -= add
		}
		if add := min(slack, anchorNeed-anchorBudget); add > 0 {
			anchorBudget += add
			slack -= add
		}
		if add := min(slack, headNeed-headBudget); add > 0 {
			headBudget += add
		}

		headSel, headShown = selectHeadLines(headClean, headBudget)
		anchorSel = selectPrefixLines(anchorLines, anchorBudget)
		tailSel, tailShown = selectTailLines(tailClean, tailBudget)

		b.WriteString(strings.Join(headSel, "\n"))
		fmt.Fprintf(&b, "\n... [showing first %d, %d error excerpts (of %d matched), and last %d of %d lines] ...\n",
			headShown, len(anchorSel), len(midAnchors), tailShown, lines)
		if len(anchorSel) > 0 {
			b.WriteString(strings.Join(anchorSel, "\n"))
			b.WriteString("\n... [tail] ...\n")
		}
		b.WriteString(strings.Join(tailSel, "\n"))
		return b.String()
	}

	headNeed := joinedLen(headClean)
	tailNeed := joinedLen(tailClean)
	headBudget := min(headNeed, avail*30/100)
	tailBudget := min(tailNeed, avail-headBudget)
	slack := avail - headBudget - tailBudget
	if add := min(slack, tailNeed-tailBudget); add > 0 {
		tailBudget += add
		slack -= add
	}
	if add := min(slack, headNeed-headBudget); add > 0 {
		headBudget += add
	}

	headSel, headShown = selectHeadLines(headClean, headBudget)
	tailSel, tailShown = selectTailLines(tailClean, tailBudget)
	// When no middle gap exists at all (only line length forced truncation),
	// keep original slice counts meaningful.
	if lines <= len(head) && len(headSel) == 0 && len(tailSel) > 0 {
		b.WriteString(strings.Join(tailSel, "\n"))
		return b.String()
	}
	marker := fmt.Sprintf("\n... [showing first %d and last %d of %d lines] ...\n", headShown, tailShown, lines)
	b.WriteString(strings.Join(headSel, "\n"))
	b.WriteString(marker)
	b.WriteString(strings.Join(tailSel, "\n"))
	return b.String()
}

func joinedLen(lines []string) int {
	if len(lines) == 0 {
		return 0
	}
	total := len(lines) - 1
	for _, l := range lines {
		total += len(l)
	}
	return total
}

func isRepeatNotice(line string) bool {
	return strings.HasPrefix(line, "... [previous line repeated ") && strings.HasSuffix(line, " times] ...")
}

func selectHeadLines(lines []string, budget int) ([]string, int) {
	if len(lines) == 0 || budget <= 0 {
		return nil, 0
	}
	var out []string
	used, realCount := 0, 0
	for _, l := range lines {
		cost := len(l)
		if len(out) > 0 {
			cost++
		}
		if used+cost > budget {
			break
		}
		out = append(out, l)
		used += cost
		if !isRepeatNotice(l) {
			realCount++
		}
	}
	if len(out) == 0 && budget >= 16 {
		const ellipsis = "… [truncated]"
		if budget > len(ellipsis) {
			return []string{textutil.Prefix(lines[0], budget-len(ellipsis)) + ellipsis}, 1
		}
		return []string{textutil.Prefix(lines[0], budget)}, 1
	}
	return out, realCount
}

func selectTailLines(lines []string, budget int) ([]string, int) {
	if len(lines) == 0 {
		return nil, 0
	}
	if budget <= 0 {
		return []string{textutil.Prefix(lines[len(lines)-1], 128)}, 1
	}
	var rev []string
	used, realCount := 0, 0
	for i := len(lines) - 1; i >= 0; i-- {
		l := lines[i]
		cost := len(l)
		if len(rev) > 0 {
			cost++
		}
		if used+cost > budget {
			break
		}
		rev = append(rev, l)
		used += cost
		if !isRepeatNotice(l) {
			realCount++
		}
	}
	if len(rev) == 0 {
		const ellipsis = "… [truncated]"
		last := lines[len(lines)-1]
		if budget > len(ellipsis) {
			return []string{textutil.Prefix(last, budget-len(ellipsis)) + ellipsis}, 1
		}
		return []string{textutil.Prefix(last, budget)}, 1
	}
	out := make([]string, len(rev))
	for i := range rev {
		out[i] = rev[len(rev)-1-i]
	}
	return out, realCount
}

func selectPrefixLines(lines []string, budget int) []string {
	if len(lines) == 0 || budget <= 0 {
		return nil
	}
	var out []string
	used := 0
	for _, l := range lines {
		cost := len(l)
		if len(out) > 0 {
			cost++
		}
		if used+cost > budget {
			break
		}
		out = append(out, l)
		used += cost
	}
	return out
}

// outputDirBase resolves p for the read tool's narrow exception:
// an absolute path inside OutputDir is readable even though it
// sits outside the workspace root. It returns ("", false) when
// OutputDir is unset or p is not under it. Only Read uses this;
// Write, Edit, Glob and Grep keep the workspace jail, so the model
// can never write into the session directory.
func (e *Executor) outputDirBase(p string) (string, bool) {
	clean := filepath.Clean(p)
	if !filepath.IsAbs(clean) {
		return "", false
	}
	// Retained jobs grant access to their own file, not the old directory:
	// another session can reuse that directory after a rename.
	for _, job := range e.Jobs() {
		if job.OutputFile != "" && filepath.Clean(job.OutputFile) == clean {
			return filepath.Dir(job.OutputFile), true
		}
	}
	if e.OutputDir != "" {
		rel, err := filepath.Rel(e.OutputDir, clean)
		if err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return e.OutputDir, true
		}
	}
	return "", false
}

type bashOutputFile struct {
	path      string
	file      *os.File
	legacy    bool
	closeOnce sync.Once
}

func (f *bashOutputFile) publicPath() string {
	if f.legacy {
		return ""
	}
	return f.path
}

func (f *bashOutputFile) Close() {
	f.closeOnce.Do(func() {
		if f.file != nil {
			_ = f.file.Close()
		}
		if f.legacy && f.path != "" {
			_ = os.Remove(f.path)
		}
	})
}

func (e *Executor) newBashOutput(_ context.Context) (*bashOutputFile, error) {
	if e.OutputDir == "" {
		f, err := os.CreateTemp("", "gmh-bash-out-*")
		if err != nil {
			return nil, fmt.Errorf("create temp bash output file: %w", err)
		}
		return &bashOutputFile{path: f.Name(), file: f, legacy: true}, nil
	}
	dir, err := filepath.Abs(e.OutputDir)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, fmt.Errorf("create bash output directory: %w", err)
	}
	name := fmt.Sprintf("bash-%s.log", rand.Text())
	path := filepath.Join(dir, name)
	f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return nil, fmt.Errorf("create bash output file: %w", err)
	}
	return &bashOutputFile{path: path, file: f}, nil
}

const mcpOutputInlineMaxBytes = 8 * 1024

// spillToolOutput writes oversized tool outputs to e.OutputDir and returns a
// bounded UTF-8-safe head+tail preview referencing the saved file so large MCP
// responses do not bloat context or session transcripts.
func (e *Executor) spillToolOutput(prefix, out string) ToolResult {
	limit := mcpOutputInlineMaxBytes
	if len(out) <= limit || e == nil || e.OutputDir == "" {
		return ToolResult{Text: out}
	}
	dir, err := filepath.Abs(e.OutputDir)
	if err != nil {
		return ToolResult{Text: out}
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return ToolResult{Text: out}
	}
	name := fmt.Sprintf("%s-%s.log", prefix, rand.Text())
	path := filepath.Join(dir, name)
	f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return ToolResult{Text: out}
	}
	data := out
	capped := false
	if len(data) > OutputFileMaxBytes {
		data = textutil.Prefix(data, OutputFileMaxBytes)
		capped = true
	}
	_, werr := f.WriteString(data)
	cerr := f.Close()
	if werr != nil || cerr != nil {
		_ = os.Remove(path)
		return ToolResult{Text: out}
	}
	headBudget := limit * 3 / 4
	tailBudget := limit - headBudget
	head := textutil.Prefix(out, headBudget)
	tail := textutil.Suffix(out, tailBudget)
	note := fmt.Sprintf("\n... [truncated: %d bytes total; full output saved to %s — use read or grep on that path] ...\n", len(out), path)
	if capped {
		note = fmt.Sprintf("\n... [truncated: %d bytes total; first %d bytes saved to %s — use read or grep on that path] ...\n", len(out), len(data), path)
	}
	return ToolResult{
		Text:       head + note + tail,
		OutputFile: path,
		Truncated:  true,
	}
}
