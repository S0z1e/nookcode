package agent

import (
	"fmt"
	"path/filepath"
	"strings"

	"nook/internal/tools"
)

// Read-result helpers for checkpoint pruning: path normalisation for
// superseded-read detection, partial-read detection, and the
// placeholder a superseded read leaves behind. Split out of
// compact.go to keep that file under the line limit when combined
// with the argument-pruning changes.

func normalizeCompactPath(exec *tools.Executor, p string) string {
	clean := filepath.Clean(p)
	if exec != nil && exec.Root != "" && filepath.IsAbs(clean) {
		if rel, err := filepath.Rel(exec.Root, clean); err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return filepath.ToSlash(rel)
		}
	}
	return filepath.ToSlash(clean)
}

// readResultIsPartial reports whether a stored read result carries a
// partial-read footer or marker (continuation footer, long-line footer,
// scan-limit marker, a truncated directory listing, or the legacy
// single-line truncation marker pre-window sessions emitted), meaning the read
// did not reach EOF and must not supersede earlier reads of the file.
func readResultIsPartial(content string) bool {
	// Scan the whole stored result, not just the tail: a result
	// hook may append any number of decoration lines after the
	// footer, and a partial read mistaken for a full one would
	// supersede (and prune) earlier reads it never covered.
	// False-partial is the safe direction. The scan stays cheap
	// because stored results are already capped (~32KiB), and
	// exact line-prefix matching does not false-trigger on file
	// content: content lines carry an "N\t" prefix, so a footer
	// quoted inside the file never starts a stored line.
	for _, raw := range strings.Split(content, "\n") {
		line := strings.TrimSpace(raw)
		if strings.HasPrefix(line, "[showing lines ") ||
			strings.HasPrefix(line, "... [read scan limit reached") ||
			strings.HasPrefix(line, "... [truncated:") ||
			strings.HasPrefix(line, "... [line truncated at read byte limit]") {
			return true
		}
	}
	return false
}

func supersededReadPlaceholder(path, reason string) string {
	s := fmt.Sprintf("[earlier read of %s superseded by later %s]", path, reason)
	s = strings.NewReplacer("\n", " ", "\r", " ").Replace(s)
	if len(s) > prunedPlaceholderMaxBytes {
		return "[earlier read output superseded by later " + reason + "]"
	}
	return s
}
