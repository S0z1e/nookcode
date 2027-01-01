//go:build unix

package llm

import (
	"os"
	"path/filepath"
	"testing"
)

// A pdftotext that floods stderr must not grow memory or block extraction:
// stderr is discarded, stdout still yields the text.
func TestExtractPDFTextDiscardsStderr(t *testing.T) {
	binDir := t.TempDir()
	script := "#!/bin/sh\n" +
		"i=0; while [ $i -lt 20000 ]; do echo 'warning: flood flood flood flood' >&2; i=$((i+1)); done\n" +
		"echo 'hello pdf'\n"
	if err := os.WriteFile(filepath.Join(binDir, "pdftotext"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", binDir+string(os.PathListSeparator)+os.Getenv("PATH"))
	text, truncated, err := extractPDFText([]byte("%PDF-1.4\n"))
	if err != nil || truncated || text != "hello pdf\n" {
		t.Fatalf("extractPDFText = %q truncated=%v err=%v", text, truncated, err)
	}
}
