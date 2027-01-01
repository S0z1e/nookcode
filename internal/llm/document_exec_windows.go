//go:build windows

package llm

import (
	"context"
	"os/exec"
	"strconv"
	"unsafe"

	"golang.org/x/sys/windows"
)

// pdfExtractMemoryLimitBytes caps the pdftotext child's committed memory via
// a job object, mirroring the Unix 1 GiB address-space rlimit: a crafted PDF
// makes poppler fail (degrading the document to binary) instead of exhausting
// host memory and taking the parent with it.
const pdfExtractMemoryLimitBytes = 1 << 30

// pdfTextCommand builds the pdftotext invocation. The bounds are the page
// cap, the wall timeout, the output caps, and the job-object memory limit
// applied in runPDFCommand.
func pdfTextCommand(ctx context.Context) *exec.Cmd {
	return exec.CommandContext(ctx, "pdftotext",
		"-f", "1", "-l", strconv.Itoa(maxPDFExtractPages), "-", "-")
}

// preparePDFCommandCancellation keeps exec.CommandContext's Process.Kill
// default; the job object's kill-on-close additionally takes down any
// children poppler spawned when the job handle closes after Wait.
func preparePDFCommandCancellation(cmd *exec.Cmd) {}

// pdfJobLimitInformation builds the extended limit information for the
// pdftotext job: per-process committed-memory cap plus kill-on-job-close.
func pdfJobLimitInformation() windows.JOBOBJECT_EXTENDED_LIMIT_INFORMATION {
	var info windows.JOBOBJECT_EXTENDED_LIMIT_INFORMATION
	info.BasicLimitInformation.LimitFlags = windows.JOB_OBJECT_LIMIT_PROCESS_MEMORY |
		windows.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
	info.ProcessMemoryLimit = pdfExtractMemoryLimitBytes
	return info
}

// runPDFCommand starts pdftotext and assigns it to a memory-capped job
// object. Assignment is best-effort: os/exec cannot create the child
// suspended and resume it after assignment (no thread handle is exposed), so
// the child runs briefly before the limit lands, and any job-API failure
// falls back to the page cap, timeout, and output caps rather than breaking
// extraction. The job handle is held until Wait returns; closing it then
// kills any surviving children.
func runPDFCommand(cmd *exec.Cmd) error {
	job, jobErr := windows.CreateJobObject(nil, nil)
	if jobErr == nil {
		info := pdfJobLimitInformation()
		_, jobErr = windows.SetInformationJobObject(job,
			windows.JobObjectExtendedLimitInformation,
			uintptr(unsafe.Pointer(&info)), uint32(unsafe.Sizeof(info)))
		if jobErr != nil {
			windows.CloseHandle(job)
			job = 0
		}
	}
	if err := cmd.Start(); err != nil {
		if job != 0 {
			windows.CloseHandle(job)
		}
		return err
	}
	if job != 0 {
		if process, err := windows.OpenProcess(
			windows.PROCESS_SET_QUOTA|windows.PROCESS_TERMINATE,
			false, uint32(cmd.Process.Pid)); err == nil {
			// Best-effort: a failed assignment leaves the other bounds in
			// force; extraction must not fail because the cap could not be
			// applied.
			_ = windows.AssignProcessToJobObject(job, process)
			windows.CloseHandle(process)
		}
		defer windows.CloseHandle(job)
	}
	return cmd.Wait()
}
