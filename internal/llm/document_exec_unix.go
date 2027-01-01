//go:build unix

package llm

import (
	"context"
	"os"
	"os/exec"
	"strconv"
	"syscall"
)

// Resource ceilings for the pdftotext child. Output caps do not bound
// poppler's own memory: a small crafted PDF can expand into hundreds of MiB
// of content-stream operations and get the whole agent OOM-killed. The
// address-space cap makes poppler fail (degrading the document to binary)
// instead of taking the parent with it; the CPU cap complements the wall
// timeout. 1 GiB of address space is far above what converting the first
// maxPDFExtractPages pages of a legitimate document needs.
const (
	pdfExtractAddressSpaceKiB = 1 << 20 // 1 GiB, ulimit -v units are KiB
	pdfExtractCPUSeconds      = 20
)

// pdfTextCommand builds the pdftotext invocation under rlimits. Go's stdlib
// cannot set child rlimits directly (SysprocAttr has no rlimit field), so a
// fixed /bin/sh wrapper applies ulimit and then execs pdftotext, replacing
// itself so process-group cancellation still targets the real converter.
// Every argument is a compile-time constant or the resolved pdftotext path
// passed positionally, never interpolated into the script. ulimit failures
// (e.g. -v unsupported on macOS) are tolerated: the page cap and timeout
// still apply, and extraction must not break on platforms without the knob.
func pdfTextCommand(ctx context.Context) *exec.Cmd {
	args := []string{"-f", "1", "-l", strconv.Itoa(maxPDFExtractPages), "-", "-"}
	path, err := exec.LookPath("pdftotext")
	if err != nil {
		// Preserve the previous behaviour: CommandContext surfaces the
		// lookup error from Run, degrading the document to binary.
		return exec.CommandContext(ctx, "pdftotext", args...)
	}
	if _, err := exec.LookPath("sh"); err != nil {
		return exec.CommandContext(ctx, path, args...)
	}
	script := "ulimit -v " + strconv.Itoa(pdfExtractAddressSpaceKiB) + " 2>/dev/null; " +
		"ulimit -t " + strconv.Itoa(pdfExtractCPUSeconds) + " 2>/dev/null; " +
		"exec \"$@\""
	return exec.CommandContext(ctx, "sh", append([]string{"-c", script, "sh", path}, args...)...)
}

// preparePDFCommandCancellation kills the pdftotext process group on timeout so
// child processes spawned by wrappers do not survive or hold stdout pipes open.
func preparePDFCommandCancellation(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error {
		if cmd.Process == nil {
			return os.ErrProcessDone
		}
		if err := syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL); err != nil && err != syscall.ESRCH {
			return err
		}
		return nil
	}
}

// runPDFCommand runs pdftotext to completion; resource limits are applied by
// the ulimit wrapper in pdfTextCommand.
func runPDFCommand(cmd *exec.Cmd) error { return cmd.Run() }
