package llm

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadDocumentMaxDocumentBytesBoundary(t *testing.T) {
	t.Run("exact-limit-readable", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "exact.txt")
		f, err := os.Create(path)
		if err != nil {
			t.Fatal(err)
		}
		chunk := bytes.Repeat([]byte{'x'}, 1<<20)
		for written := int64(0); written < MaxDocumentBytes; written += int64(len(chunk)) {
			if _, err := f.Write(chunk); err != nil {
				t.Fatal(err)
			}
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
		doc, err := LoadDocument(path)
		if err != nil {
			t.Fatalf("exact MaxDocumentBytes file failed to load: %v", err)
		}
		if doc.Size != MaxDocumentBytes || doc.Kind != "text" || !doc.Truncated || len(doc.PromptText()) > MaxDocumentTextBytes || len(doc.Text) < MaxDocumentTextBytes-1024 {
			t.Fatalf("exact-limit doc = size %d kind %q truncated %v textLen %d", doc.Size, doc.Kind, doc.Truncated, len(doc.Text))
		}
	})
	t.Run("limit-plus-one-sparse-rejected", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "huge.txt")
		f, err := os.Create(path)
		if err != nil {
			t.Fatal(err)
		}
		if err := f.Truncate(MaxDocumentBytes + 1); err != nil {
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
		_, err = LoadDocument(path)
		if err == nil || !strings.Contains(err.Error(), "document huge.txt exceeds 24MiB") {
			t.Fatalf("MaxDocumentBytes+1 error = %v, want exceeds 24MiB", err)
		}
	})
}
