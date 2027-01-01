//go:build !unix

package llm

import "os/exec"

// preparePDFCommandCancellation keeps exec.CommandContext's Process.Kill default
// on non-Unix platforms (POSIX process groups are unavailable on Windows).
func preparePDFCommandCancellation(cmd *exec.Cmd) {}
