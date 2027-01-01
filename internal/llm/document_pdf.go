package llm

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"time"
	"unicode/utf8"
)

type cappedDocumentWriter struct {
	buf       bytes.Buffer
	truncated bool
}

func (w *cappedDocumentWriter) Write(p []byte) (int, error) {
	remaining := MaxDocumentTextBytes - w.buf.Len()
	if len(p) > remaining {
		w.truncated = true
	}
	if remaining > 0 {
		if len(p) > remaining {
			w.buf.Write(p[:remaining])
		} else {
			w.buf.Write(p)
		}
	}
	return len(p), nil
}

// pdfExtractTimeout bounds external pdftotext execution; overridable in tests.
var pdfExtractTimeout = 30 * time.Second

// maxPDFExtractPages bounds how many pages pdftotext converts. Extracted text
// is capped at MaxDocumentTextBytes anyway, so later pages cannot contribute;
// the page cap stops a hostile PDF from making poppler chew through an
// unbounded page tree before the timeout fires.
const maxPDFExtractPages = 200

func extractPDFText(data []byte) (string, bool, error) {
	ctx, cancel := context.WithTimeout(context.Background(), pdfExtractTimeout)
	defer cancel()
	cmd := pdfTextCommand(ctx)
	preparePDFCommandCancellation(cmd)
	// Bound post-kill pipe drain so orphaned pipe holders cannot stall Wait.
	cmd.WaitDelay = 2 * time.Second
	cmd.Stdin = bytes.NewReader(data)
	stdout := &cappedDocumentWriter{}
	cmd.Stdout = stdout
	// Discard stderr: it is unused on the error path, and a hostile PDF
	// could otherwise make poppler emit unbounded warnings into memory.
	cmd.Stderr = io.Discard
	if err := runPDFCommand(cmd); err != nil {
		if ctx.Err() == context.DeadlineExceeded {
			return "", false, fmt.Errorf("pdftotext timed out after %s: %w", pdfExtractTimeout, err)
		}
		return "", false, err
	}
	text, err := validateExtractedPDFText(stdout.buf.String(), stdout.truncated)
	if err != nil {
		return "", false, err
	}
	return text, stdout.truncated, nil
}

// validateExtractedPDFText applies the plain-text UTF-8/NUL rule to pdftotext
// output so invalid bytes never reach the prompt or persisted session JSON.
// A truncated stream may end mid-rune; only that incomplete final rune (at
// most utf8.UTFMax-1 bytes forming a valid UTF-8 prefix) is dropped. Arbitrary
// trailing invalid bytes are not stripped: they mean the extracted text is
// not clean UTF-8 and the document degrades to binary like plain text does.
func validateExtractedPDFText(text string, truncated bool) (string, error) {
	if truncated {
		text = trimIncompleteUTF8Tail(text)
	}
	if !isPlainUTF8Text([]byte(text)) {
		return "", fmt.Errorf("document text contains invalid UTF-8 or NUL bytes")
	}
	return text, nil
}

// trimIncompleteUTF8Tail drops a trailing partial rune left by byte-capping a
// UTF-8 stream. Anything else — a complete final rune (including a genuine
// U+FFFD) or bytes that cannot be the prefix of a valid rune — is returned
// unchanged for the caller to validate.
func trimIncompleteUTF8Tail(text string) string {
	// The final rune starts within the last utf8.UTFMax bytes.
	for start := len(text) - 1; start >= 0 && len(text)-start <= utf8.UTFMax; start-- {
		if !utf8.RuneStart(text[start]) {
			continue
		}
		if tail := text[start:]; !utf8.FullRuneInString(tail) {
			return text[:start]
		}
		return text
	}
	return text
}
