//go:build unix

package llm

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestLoadDocumentPDFTimeoutDegradesToBinary(t *testing.T) {
	// Not parallel: overrides package-level pdfExtractTimeout.
	oldTimeout := pdfExtractTimeout
	pdfExtractTimeout = 200 * time.Millisecond
	defer func() { pdfExtractTimeout = oldTimeout }()

	binDir := t.TempDir()
	pidFile := filepath.Join(binDir, "pdftotext.pid")
	script := fmt.Sprintf("#!/bin/sh\necho $$ > '%s'\nexec sleep 30\n", pidFile)
	pdftotextPath := filepath.Join(binDir, "pdftotext")
	if err := os.WriteFile(pdftotextPath, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", binDir+string(os.PathListSeparator)+os.Getenv("PATH"))

	pdfPath := filepath.Join(t.TempDir(), "slow.pdf")
	if err := os.WriteFile(pdfPath, []byte("%PDF-1.4\n1 0 obj<</Type/Catalog>>endobj\ntrailer<</Root 1 0 R>>\n%%EOF\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	type pdfLoadResult struct {
		doc DocumentAttachment
		err error
	}
	resCh := make(chan pdfLoadResult, 1)
	go func() {
		doc, err := LoadDocument(pdfPath)
		resCh <- pdfLoadResult{doc: doc, err: err}
	}()
	var res pdfLoadResult
	var completed bool
	select {
	case res = <-resCh:
		completed = true
	case <-time.After(3 * time.Second):
		completed = false
	}
	if !completed {
		t.Fatalf("LoadDocument did not return within 3s when pdftotext hangs")
	}
	if res.err != nil {
		t.Fatalf("LoadDocument error on hanging pdftotext = %v, want binary degradation", res.err)
	}
	if res.doc.Kind != "binary" || res.doc.Text != "" || res.doc.Truncated {
		t.Fatalf("hanging pdftotext doc = kind %q text %q truncated %v, want binary", res.doc.Kind, res.doc.Text, res.doc.Truncated)
	}

	// Direct extractPDFText must surface a non-nil timeout error as well.
	start := time.Now()
	_, _, extractErr := extractPDFText([]byte("%PDF-1.4\n"))
	if extractErr == nil {
		t.Errorf("extractPDFText with hanging pdftotext returned nil error")
	}
	if time.Since(start) > 3*time.Second {
		t.Errorf("extractPDFText timeout took %s, want <3s", time.Since(start))
	}

	pidBytes, err := os.ReadFile(pidFile)
	if err != nil {
		t.Fatalf("read fake pdftotext pid file: %v", err)
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(pidBytes)))
	if err != nil {
		t.Fatalf("parse pid %q: %v", pidBytes, err)
	}
	if err := syscall.Kill(pid, 0); err != syscall.ESRCH {
		t.Errorf("pdftotext process %d still exists after timeout (kill(pid,0) err = %v), want ESRCH (killed and reaped)", pid, err)
	}
}

func TestExtractPDFTextTimeoutKillsProcessGroupChildren(t *testing.T) {
	oldTimeout := pdfExtractTimeout
	pdfExtractTimeout = 200 * time.Millisecond
	defer func() { pdfExtractTimeout = oldTimeout }()

	binDir := t.TempDir()
	// Wrapper script without exec spawns a background-style child sleeping in the
	// same process group; group kill must prevent it from holding stdout open.
	script := "#!/bin/sh\nsleep 30 &\nwait\n"
	if err := os.WriteFile(filepath.Join(binDir, "pdftotext"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", binDir+string(os.PathListSeparator)+os.Getenv("PATH"))

	done := make(chan error, 1)
	go func() {
		_, _, err := extractPDFText([]byte("%PDF-1.4\n"))
		done <- err
	}()
	select {
	case err := <-done:
		if err == nil || !strings.Contains(err.Error(), "timed out") {
			t.Fatalf("extractPDFText error = %v, want timeout error", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatalf("extractPDFText blocked on wrapper grandchildren past 3s")
	}
}
