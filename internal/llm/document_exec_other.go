//go:build !unix

package llm

import (
	"context"
	"os/exec"
	"strconv"
)

// pdfTextCommand builds the pdftotext invocation. Non-Unix platforms have no
// ulimit equivalent reachable from the stdlib without job-object plumbing
// that os/exec cannot attach before the child starts running, so the bounds
// here are the page cap, the wall timeout, and the output caps. Residual
// risk: a crafted PDF can still make poppler allocate heavily on Windows
// until the timeout fires.
func pdfTextCommand(ctx context.Context) *exec.Cmd {
	return exec.CommandContext(ctx, "pdftotext",
		"-f", "1", "-l", strconv.Itoa(maxPDFExtractPages), "-", "-")
}

// preparePDFCommandCancellation keeps exec.CommandContext's Process.Kill default
// on non-Unix platforms (POSIX process groups are unavailable on Windows).
func preparePDFCommandCancellation(cmd *exec.Cmd) {}
