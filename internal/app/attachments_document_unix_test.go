//go:build unix

package app

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestPendingDocumentsInfoDuringSlowPDFExtraction(t *testing.T) {
	dir := t.TempDir()
	binDir := filepath.Join(dir, "bin")
	if err := os.Mkdir(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	started := filepath.Join(dir, "started")
	release := filepath.Join(dir, "release")
	script := "#!/bin/sh\n" +
		"/bin/cat >/dev/null &\n" +
		": > " + started + "\n" +
		"while [ ! -f " + release + " ]; do /bin/sleep 0.01; done\n" +
		"printf 'slow pdf text\\n'\n"
	if err := os.WriteFile(filepath.Join(binDir, "pdftotext"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", binDir)
	pdfPath := filepath.Join(dir, "slow.pdf")
	if err := os.WriteFile(pdfPath, []byte("%PDF-1.4\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	a := &App{}
	type result struct {
		kind string
		text string
		err  error
	}
	done := make(chan result, 1)
	go func() {
		doc, err := a.AttachDocument(pdfPath)
		done <- result{kind: doc.Kind, text: doc.Text, err: err}
	}()
	deadline := time.Now().Add(10 * time.Second)
	for {
		if _, err := os.Stat(started); err == nil {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("fake pdftotext did not start")
		}
		time.Sleep(time.Millisecond)
	}

	infoDone := make(chan []PendingDocumentInfo, 1)
	go func() { infoDone <- a.PendingDocumentsInfo() }()
	select {
	case infos := <-infoDone:
		if len(infos) != 0 {
			t.Fatalf("pending info during extraction = %v, want empty", infos)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("PendingDocumentsInfo blocked during PDF extraction")
	}
	if err := os.WriteFile(release, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	select {
	case res := <-done:
		if res.err != nil || res.kind != "text" || res.text != "slow pdf text\n" {
			t.Fatalf("slow attach result = %+v", res)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("slow PDF attach did not finish after release")
	}
	if infos := a.PendingDocumentsInfo(); len(infos) != 1 {
		t.Fatalf("pending info after extraction = %v, want one document", infos)
	}
}
