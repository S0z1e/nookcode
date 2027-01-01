//go:build unix

package llm

import (
	"os"
	"os/exec"
	"syscall"
)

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
