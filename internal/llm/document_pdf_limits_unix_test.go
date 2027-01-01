//go:build unix

package llm

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// The pdftotext child runs under address-space and CPU rlimits so a crafted
// PDF cannot OOM the parent. A fake converter reports its own limits.
func TestExtractPDFTextAppliesResourceLimits(t *testing.T) {
	binDir := t.TempDir()
	script := "#!/bin/sh\n" +
		"echo \"as=$(ulimit -v) cpu=$(ulimit -t) args=$*\"\n"
	if err := os.WriteFile(filepath.Join(binDir, "pdftotext"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", binDir+string(os.PathListSeparator)+os.Getenv("PATH"))
	text, _, err := extractPDFText([]byte("%PDF-1.4\n"))
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"as=" + strconv.Itoa(pdfExtractAddressSpaceKiB),
		"cpu=" + strconv.Itoa(pdfExtractCPUSeconds),
		"args=-f 1 -l " + strconv.Itoa(maxPDFExtractPages) + " - -",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("pdftotext limits = %q, want substring %q", text, want)
		}
	}
}
