//go:build !windows

package llm

import (
	"os"
	"path/filepath"
	"syscall"
	"testing"
	"time"
)

type loadDocResult struct {
	doc DocumentAttachment
	err error
}

func loadDocumentWithOpenWatchdog(path string, timeout time.Duration) (loadDocResult, bool) {
	ch := make(chan loadDocResult, 1)
	go func() {
		doc, err := LoadDocument(path)
		ch <- loadDocResult{doc: doc, err: err}
	}()
	select {
	case res := <-ch:
		return res, true
	case <-time.After(timeout):
		return loadDocResult{}, false
	}
}

func TestLoadDocumentSpecialFilesRejectedWithoutBlocking(t *testing.T) {
	dir := t.TempDir()
	fifoPath := filepath.Join(dir, "pipe.txt")
	if err := syscall.Mkfifo(fifoPath, 0o600); err != nil {
		t.Fatalf("mkfifo: %v", err)
	}

	for _, tc := range []struct {
		name string
		path string
	}{
		{"fifo", fifoPath},
		{"symlink-to-fifo", filepath.Join(dir, "linkfifo.txt")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := tc.path
			if tc.name == "symlink-to-fifo" {
				if err := os.Symlink(fifoPath, p); err != nil {
					t.Fatal(err)
				}
			}
			res, completed := loadDocumentWithOpenWatchdog(p, 2*time.Second)
			if !completed {
				t.Errorf("LoadDocument(%s) blocked instead of rejecting non-regular file", tc.name)
				return
			}
			if res.err == nil {
				t.Errorf("LoadDocument(%s) succeeded (kind %q), want non-regular file error", tc.name, res.doc.Kind)
			}
		})
	}

	t.Run("directory-and-dangling-symlink", func(t *testing.T) {
		subdir := filepath.Join(dir, "dir.txt")
		if err := os.Mkdir(subdir, 0o700); err != nil {
			t.Fatal(err)
		}
		dangling := filepath.Join(dir, "dangling.txt")
		if err := os.Symlink(filepath.Join(dir, "missing-target.txt"), dangling); err != nil {
			t.Fatal(err)
		}
		for _, p := range []string{subdir, dangling} {
			res, completed := loadDocumentWithOpenWatchdog(p, 2*time.Second)
			if !completed || res.err == nil {
				t.Errorf("LoadDocument(%s): completed=%v err=%v, want prompt error", p, completed, res.err)
			}
		}
	})

	t.Run("symlink-to-regular-file-follows-fileguard-contract", func(t *testing.T) {
		// fileguard.OpenRegular explicitly follows symlinks whose target is a regular file.
		target := filepath.Join(dir, "target.txt")
		if err := os.WriteFile(target, []byte("regular target body"), 0o600); err != nil {
			t.Fatal(err)
		}
		link := filepath.Join(dir, "link.txt")
		if err := os.Symlink(target, link); err != nil {
			t.Fatal(err)
		}
		doc, err := LoadDocument(link)
		if err != nil || doc.Kind != "text" || doc.Text != "regular target body" {
			t.Fatalf("symlink to regular file = doc %+v err %v", doc, err)
		}
	})
}
