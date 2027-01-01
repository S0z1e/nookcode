//go:build !unix && !windows

package llm

import (
	"context"
	"os/exec"
	"strconv"
)

// pdfTextCommand builds the pdftotext invocation. Platforms without Unix
// rlimits or Windows job objects bound the child with the page cap, the wall
// timeout, and the output caps only. Residual risk: a crafted PDF can still
// make poppler allocate heavily until the timeout fires.
func pdfTextCommand(ctx context.Context) *exec.Cmd {
	return exec.CommandContext(ctx, "pdftotext",
		"-f", "1", "-l", strconv.Itoa(maxPDFExtractPages), "-", "-")
}

// preparePDFCommandCancellation keeps exec.CommandContext's Process.Kill default
// on platforms without POSIX process groups or job objects.
func preparePDFCommandCancellation(cmd *exec.Cmd) {}

// runPDFCommand runs pdftotext to completion under the page cap and timeout.
func runPDFCommand(cmd *exec.Cmd) error { return cmd.Run() }
