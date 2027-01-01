//go:build windows

package llm

import (
	"testing"
	"unsafe"

	"golang.org/x/sys/windows"
)

func TestPDFJobLimitInformation(t *testing.T) {
	info := pdfJobLimitInformation()
	wantFlags := uint32(windows.JOB_OBJECT_LIMIT_PROCESS_MEMORY |
		windows.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)
	if info.BasicLimitInformation.LimitFlags != wantFlags {
		t.Errorf("LimitFlags = %#x, want %#x", info.BasicLimitInformation.LimitFlags, wantFlags)
	}
	if info.ProcessMemoryLimit != pdfExtractMemoryLimitBytes {
		t.Errorf("ProcessMemoryLimit = %d, want %d", info.ProcessMemoryLimit, pdfExtractMemoryLimitBytes)
	}
	// SetInformationJobObject requires the exact struct size; guard against
	// layout drift in the x/sys definition silently truncating the limit.
	if unsafe.Sizeof(info) != unsafe.Sizeof(windows.JOBOBJECT_EXTENDED_LIMIT_INFORMATION{}) {
		t.Errorf("limit information size = %d", unsafe.Sizeof(info))
	}
}
