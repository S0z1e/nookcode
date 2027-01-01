package app

import (
	"archive/zip"
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"nook/internal/agent"
	"nook/internal/llm"
	"nook/internal/tools"
)

type documentZipEntry struct {
	name string
	data string
}

func writeDocumentZip(t *testing.T, path string, entries []documentZipEntry) {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for _, entry := range entries {
		w, err := zw.Create(entry.name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(entry.data)); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestAttachDocumentTextFormats(t *testing.T) {
	for _, test := range []struct {
		name      string
		mediaType string
	}{
		{name: "notes.txt", mediaType: "text/plain"},
		{name: "notes.md", mediaType: "text/markdown"},
		{name: "notes.csv", mediaType: "text/csv"},
	} {
		t.Run(test.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), test.name)
			if err := os.WriteFile(path, []byte("document body"), 0o644); err != nil {
				t.Fatal(err)
			}
			a := &App{}
			doc, err := a.AttachDocument(path)
			if err != nil {
				t.Fatal(err)
			}
			if doc.Kind != "text" || doc.Text != "document body" || doc.MediaType != test.mediaType || doc.Size != int64(len("document body")) {
				t.Fatalf("document = %+v", doc)
			}
			if len(a.PendingDocuments) != 1 {
				t.Fatalf("pending documents = %d, want 1", len(a.PendingDocuments))
			}
		})
	}
}

func TestAttachDocumentRelativeRoot(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "note.md"), []byte("relative"), 0o644); err != nil {
		t.Fatal(err)
	}
	a := &App{Root: root}
	doc, err := a.AttachDocument("note.md")
	if err != nil {
		t.Fatal(err)
	}
	if doc.Path != filepath.Join(root, "note.md") || doc.Text != "relative" {
		t.Fatalf("relative-root document = %+v", doc)
	}
}

func TestAttachDocumentOfficeTextExtraction(t *testing.T) {
	dir := t.TempDir()
	docx := filepath.Join(dir, "sample.docx")
	writeDocumentZip(t, docx, []documentZipEntry{{
		name: "word/document.xml",
		data: `<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello DOCX</w:t></w:r></w:p></w:body></w:document>`,
	}})
	xlsx := filepath.Join(dir, "sample.xlsx")
	writeDocumentZip(t, xlsx, []documentZipEntry{
		{name: "xl/sharedStrings.xml", data: `<sst><si><t>Shared XLSX</t></si><si><t>Second</t></si></sst>`},
		{name: "xl/worksheets/sheet1.xml", data: `<worksheet><sheetData><row><c r="A1" t="s"><v>0</v></c><c r="B1"><v>42</v></c></row></sheetData></worksheet>`},
	})
	pptx := filepath.Join(dir, "sample.pptx")
	writeDocumentZip(t, pptx, []documentZipEntry{{
		name: "ppt/slides/slide1.xml",
		data: `<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Hello PPTX</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>`,
	}})
	for _, test := range []struct {
		path string
		want string
	}{
		{path: docx, want: "Hello DOCX"},
		{path: xlsx, want: "Shared XLSX"},
		{path: pptx, want: "Hello PPTX"},
	} {
		t.Run(filepath.Base(test.path), func(t *testing.T) {
			a := &App{}
			doc, err := a.AttachDocument(test.path)
			if err != nil {
				t.Fatal(err)
			}
			if doc.Kind != "text" || !strings.Contains(doc.Text, test.want) {
				t.Fatalf("document kind/text = %q, %q; want text containing %q", doc.Kind, doc.Text, test.want)
			}
		})
	}
}

func TestAttachDocumentRejectsInvalidInputs(t *testing.T) {
	dir := t.TempDir()
	unsupported := filepath.Join(dir, "program.exe")
	if err := os.WriteFile(unsupported, []byte("binary"), 0o644); err != nil {
		t.Fatal(err)
	}
	a := &App{}
	if _, err := a.AttachDocument(unsupported); err == nil || err.Error() != "attach_document does not support .exe" {
		t.Fatalf("unsupported extension error = %v, want %q", err, "attach_document does not support .exe")
	}
	oversize := filepath.Join(dir, "large.txt")
	if err := os.WriteFile(oversize, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(oversize, 24*1024*1024+1); err != nil {
		t.Fatal(err)
	}
	if _, err := a.AttachDocument(oversize); err == nil || err.Error() != "document large.txt exceeds 24MiB" {
		t.Fatalf("oversize error = %v, want %q", err, "document large.txt exceeds 24MiB")
	}
	small := filepath.Join(dir, "small.txt")
	if err := os.WriteFile(small, []byte("ok"), 0o644); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 8; i++ {
		if _, err := a.AttachDocument(small); err != nil {
			t.Fatalf("attachment %d: %v", i+1, err)
		}
	}
	if _, err := a.AttachDocument(small); err == nil || err.Error() != "at most 8 documents per message" {
		t.Fatalf("ninth document error = %v, want %q", err, "at most 8 documents per message")
	}
	if len(a.PendingDocuments) != 8 {
		t.Fatalf("pending documents after rejected ninth = %d, want 8", len(a.PendingDocuments))
	}
}

func TestAttachDocumentSpecErrorsAndMaxConstant(t *testing.T) {
	if llm.MaxDocumentsPerMessage != 8 {
		t.Fatalf("llm.MaxDocumentsPerMessage = %d, want 8", llm.MaxDocumentsPerMessage)
	}
	dir := t.TempDir()
	for _, ext := range []string{".zip", ".png"} {
		path := filepath.Join(dir, "sample"+ext)
		if err := os.WriteFile(path, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
		a := &App{}
		if _, err := a.AttachDocument(path); err == nil || err.Error() != "attach_document does not support "+ext {
			t.Errorf("AttachDocument(%s) error = %v, want %q", ext, err, "attach_document does not support "+ext)
		}
	}

	small := filepath.Join(dir, "doc.txt")
	if err := os.WriteFile(small, []byte("content"), 0o644); err != nil {
		t.Fatal(err)
	}
	a := &App{}
	for i := 0; i < llm.MaxDocumentsPerMessage; i++ {
		if _, err := a.AttachDocument(small); err != nil {
			t.Fatalf("document %d should attach: %v", i+1, err)
		}
	}
	wantLimitMsg := fmt.Sprintf("at most %d documents per message", llm.MaxDocumentsPerMessage)
	if _, err := a.AttachDocument(small); err == nil || err.Error() != wantLimitMsg {
		t.Fatalf("over-limit error = %v, want %q", err, wantLimitMsg)
	}
	if len(a.PendingDocuments) != llm.MaxDocumentsPerMessage || len(a.PendingDocumentsInfo()) != llm.MaxDocumentsPerMessage {
		t.Fatalf("failed over-limit attach mutated queue: len=%d", len(a.PendingDocuments))
	}
}

func TestAttachDocumentContextBudgetPrecheck(t *testing.T) {
	dir := t.TempDir()
	paths := make([]string, 3)
	for i := range paths {
		paths[i] = filepath.Join(dir, fmt.Sprintf("part-%d.txt", i+1))
		if err := os.WriteFile(paths[i], []byte(strings.Repeat("a", 160*1024)), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// 3 x 160 KiB = 480 KiB < 512 KiB per-message text cap, so FitDocumentText
	// keeps every document as full text and only the model window can reject #3.
	a := &App{Cfg: &agent.Config{ContextLimit: 190000, Client: &llm.Client{API: "chat", Model: "m"}}}
	for i := 0; i < 2; i++ {
		doc, err := a.AttachDocument(paths[i])
		if err != nil {
			t.Fatalf("document %d should fit context budget: %v", i+1, err)
		}
		if doc.Kind != "text" || len(doc.Text) != 160*1024 {
			t.Fatalf("document %d unexpectedly truncated: kind=%s len=%d", i+1, doc.Kind, len(doc.Text))
		}
	}
	beforeTexts := [2]string{a.PendingDocuments[0].Text, a.PendingDocuments[1].Text}
	beforePaths := [2]string{a.PendingDocuments[0].Path, a.PendingDocuments[1].Path}
	if _, err := a.AttachDocument(paths[2]); err == nil || !strings.Contains(err.Error(), "input budget") {
		t.Fatalf("over-budget third document error = %v, want input budget error", err)
	}
	if len(a.PendingDocuments) != 2 || len(a.PendingDocumentsInfo()) != 2 {
		t.Fatalf("rejected document was enqueued: len=%d", len(a.PendingDocuments))
	}
	for i := 0; i < 2; i++ {
		if a.PendingDocuments[i].Path != beforePaths[i] || a.PendingDocuments[i].Text != beforeTexts[i] {
			t.Fatalf("rejected document mutated pending[%d]", i)
		}
	}

	// Once the model window is large enough, the same document attaches cleanly.
	a.Cfg.ContextLimit = 600000
	if _, err := a.AttachDocument(paths[2]); err != nil {
		t.Fatalf("third document should fit after widening context window: %v", err)
	}
	if len(a.PendingDocuments) != 3 {
		t.Fatalf("pending documents after widening = %d, want 3", len(a.PendingDocuments))
	}

	// Documents already fitted by FitDocumentText near the 512 KiB message budget
	// still fit a large model window.
	large := &App{Cfg: &agent.Config{ContextLimit: 2_000_000, Client: &llm.Client{API: "chat", Model: "m"}}}
	bigPath := filepath.Join(dir, "cap.txt")
	if err := os.WriteFile(bigPath, []byte(strings.Repeat("b", llm.MaxDocumentTextBytes+4096)), 0o644); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		doc, err := large.AttachDocument(bigPath)
		if err != nil {
			t.Fatalf("cap document %d on large window: %v", i+1, err)
		}
		if doc.Kind != "text" {
			t.Fatalf("cap document %d kind = %q, want text", i+1, doc.Kind)
		}
	}

	// Plain non-attachment prechecks (no files, no documents) never run the budget estimate.
	tiny := &App{Cfg: &agent.Config{ContextLimit: 200, Client: &llm.Client{API: "chat"}}}
	if err := tiny.checkAttachmentContext(llm.Message{Role: "user", Kind: "task", Content: "hello"}); err != nil {
		t.Fatalf("plain prompt without attachments should not fail attachment precheck: %v", err)
	}
	if err := (&App{}).checkAttachmentContext(llm.Message{}); err != nil {
		t.Fatalf("nil config checkAttachmentContext error = %v", err)
	}
}

func TestAttachDocumentPDFWithoutPdftotext(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	path := filepath.Join(t.TempDir(), "scan.pdf")
	if err := os.WriteFile(path, []byte("%PDF-1.4\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	a := &App{}
	doc, err := a.AttachDocument(path)
	if err != nil {
		t.Fatalf("PDF extraction failure must degrade instead of failing: %v", err)
	}
	if doc.Kind != "binary" || doc.Text != "" || doc.MediaType != "application/pdf" {
		t.Fatalf("PDF fallback = %+v, want binary application/pdf", doc)
	}
}

func TestAttachDocumentTruncationLimits(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "long.txt")
	if err := os.WriteFile(path, []byte(strings.Repeat("a", llm.MaxDocumentTextBytes+100)), 0o644); err != nil {
		t.Fatal(err)
	}
	a := &App{}
	doc, err := a.AttachDocument(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(doc.PromptText()) > llm.MaxDocumentTextBytes || len(doc.Text) < llm.MaxDocumentTextBytes-1024 {
		t.Fatalf("single document prompt = %d text = %d bytes, want prompt <= %d",
			len(doc.PromptText()), len(doc.Text), llm.MaxDocumentTextBytes)
	}
	if !strings.Contains(doc.Text, "truncated") {
		t.Fatal("truncated document should say that its text was truncated")
	}

	a = &App{}
	first, _ := a.AttachDocument(path)
	second, _ := a.AttachDocument(path)
	third, err := a.AttachDocument(path)
	if err != nil {
		t.Fatal(err)
	}
	total := len(first.Text) + len(second.Text) + len(third.Text)
	if total > llm.MaxMessageDocumentTextBytes {
		t.Fatalf("message document text = %d bytes, cap %d", total, llm.MaxMessageDocumentTextBytes)
	}
	if third.Kind != "binary" || third.Text != "" {
		t.Fatalf("document beyond message text budget = %+v, want binary fallback", third)
	}
}

func TestAttachDocumentEmptyPath(t *testing.T) {
	a := &App{Root: t.TempDir()}
	if _, err := a.AttachDocument(""); err == nil || err.Error() != "attach_document path is required" {
		t.Fatalf("empty path error = %v", err)
	}
}

func TestAttachFileBudgetIncludesPendingDocuments(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "note.log")
	if err := os.WriteFile(path, []byte(strings.Repeat("x", tools.MaxTextAttachmentBytes)), 0o600); err != nil {
		t.Fatal(err)
	}
	a := &App{
		Root: root,
		Cfg: &agent.Config{
			ContextLimit: 100000,
			Client:       &llm.Client{API: "chat", Model: "m"},
			Exec:         &tools.Executor{Root: root},
		},
		PendingDocuments: []llm.DocumentAttachment{{
			Path: filepath.Join(root, "large.txt"), MediaType: "text/plain",
			Kind: "text", Text: strings.Repeat("d", 160*1024),
		}},
	}
	if _, err := a.AttachFile(path); err == nil || !strings.Contains(err.Error(), "input budget") {
		t.Fatalf("AttachFile with pending document error = %v, want input budget", err)
	}
	if len(a.PendingFilesSnapshot()) != 0 {
		t.Fatal("over-budget file was queued")
	}
}
