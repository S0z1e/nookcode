package llm

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLoadDocumentSpecErrorMessages(t *testing.T) {
	if MaxDocumentsPerMessage != 8 {
		t.Fatalf("MaxDocumentsPerMessage = %d, want 8", MaxDocumentsPerMessage)
	}
	dir := t.TempDir()
	for _, tc := range []struct {
		name string
		want string
	}{
		{"program.exe", "attach_document does not support .exe"},
		{"archive.zip", "attach_document does not support .zip"},
		{"photo.png", "attach_document does not support .png"},
	} {
		path := filepath.Join(dir, tc.name)
		if err := os.WriteFile(path, []byte("payload"), 0o644); err != nil {
			t.Fatal(err)
		}
		_, err := LoadDocument(path)
		if err == nil || err.Error() != tc.want {
			t.Errorf("LoadDocument(%s) error = %v, want %q", tc.name, err, tc.want)
		}
	}

	big := filepath.Join(dir, "big.txt")
	if err := os.WriteFile(big, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(big, MaxDocumentBytes+1); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadDocument(big); err == nil || err.Error() != "document big.txt exceeds 24MiB" {
		t.Fatalf("oversize error = %v, want %q", err, "document big.txt exceeds 24MiB")
	}
}
