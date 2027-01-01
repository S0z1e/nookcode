package llm

import (
	"archive/zip"
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"
)

func writeOOXMLTestArchive(t *testing.T, ext, archiveName string, entries map[string]string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), archiveName+ext)
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	zw := zip.NewWriter(f)
	for name, content := range entries {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(content)); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestLoadDocumentPlainTextEncodingValidation(t *testing.T) {
	cases := []struct {
		name    string
		ext     string
		data    []byte
		wantTxt bool
	}{
		{name: "invalid-utf8-txt", ext: ".txt", data: []byte{0xff, 0xfe, 'a'}},
		{name: "nul-byte-txt", ext: ".txt", data: []byte("hello\x00world")},
		{name: "invalid-utf8-md", ext: ".md", data: []byte("# title\n\xc0\xaf")},
		{name: "nul-byte-csv", ext: ".csv", data: append([]byte("a,b\n1,"), 0)},
		{name: "many-nul-bytes", ext: ".txt", data: bytes.Repeat([]byte{0x00}, 4096)},
		{name: "valid-utf8-multibyte-and-whitespace", ext: ".txt", data: []byte("你好，世界 🌍\r\n\tcol1,col2\n"), wantTxt: true},
		{name: "valid-csv", ext: ".csv", data: []byte("a,b\n1,2\n"), wantTxt: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "sample"+tc.ext)
			if err := os.WriteFile(path, tc.data, 0o600); err != nil {
				t.Fatal(err)
			}
			doc, err := LoadDocument(path)
			if err != nil {
				t.Fatalf("LoadDocument returned unexpected error: %v", err)
			}
			if tc.wantTxt {
				if doc.Kind != "text" || doc.Text != string(tc.data) || doc.Truncated {
					t.Fatalf("valid text doc = kind %q text %q truncated %v, want full text", doc.Kind, doc.Text, doc.Truncated)
				}
				return
			}
			if doc.Kind != "binary" {
				t.Errorf("non-UTF8/NUL %s kind = %q, want binary fallback", tc.ext, doc.Kind)
			}
			if doc.Text != "" {
				t.Errorf("binary fallback returned non-empty text (len=%d, first byte %d), want empty", len(doc.Text), doc.Text[0])
			}
			if doc.Truncated {
				t.Errorf("binary fallback must not report Truncated")
			}
		})
	}
}

func TestLoadDocumentDOCXStopsAtTextBudget(t *testing.T) {
	prefix := strings.Repeat("ab cd ", 2*1024*1024) // ~10 MiB, far above 256 KiB budget
	xml := `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>` +
		`<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t xml:space="preserve">` +
		prefix + `</w:t></w:r></w:p>` +
		// Malformed tail AFTER the text budget: full-document parsing must never reach it.
		`<broken-tail-element`
	path := writeOOXMLTestArchive(t, ".docx", "huge", map[string]string{"word/document.xml": xml})

	doc, err := LoadDocument(path)
	if err != nil {
		t.Fatalf("LoadDocument error = %v", err)
	}
	if doc.Kind != "text" || !doc.Truncated {
		t.Fatalf("huge docx = kind %q truncated %v, want text + truncated", doc.Kind, doc.Truncated)
	}
	// The cap covers rendered prompt text (header/fence/marker), so the
	// extracted text lands slightly under MaxDocumentTextBytes.
	if len(doc.PromptText()) > MaxDocumentTextBytes || len(doc.Text) < MaxDocumentTextBytes-1024 {
		t.Fatalf("truncated docx prompt len = %d text len = %d, want prompt <= %d",
			len(doc.PromptText()), len(doc.Text), MaxDocumentTextBytes)
	}
	if !strings.HasSuffix(doc.Text, documentTruncationMarker) {
		t.Errorf("truncated docx text must end with truncation marker")
	}
	extractedPrefix := strings.TrimSuffix(doc.Text, documentTruncationMarker)
	if !strings.HasPrefix(prefix, extractedPrefix) {
		t.Errorf("extracted text prefix does not match source prefix (len %d)", len(extractedPrefix))
	}
	if !utf8.ValidString(doc.Text) {
		t.Errorf("truncated text is not valid UTF-8")
	}
}

func TestLoadDocumentDOCXMultibyteTruncationStaysUTF8(t *testing.T) {
	xml := `<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>` +
		strings.Repeat("你好世界", 200*1024) + `</w:t></w:r></w:p></w:body></w:document>`
	path := writeOOXMLTestArchive(t, ".docx", "cjk", map[string]string{"word/document.xml": xml})
	doc, err := LoadDocument(path)
	if err != nil {
		t.Fatal(err)
	}
	if doc.Kind != "text" || !doc.Truncated || !utf8.ValidString(doc.Text) || len(doc.Text) > MaxDocumentTextBytes {
		t.Fatalf("CJK docx kind=%q truncated=%v valid=%v len=%d", doc.Kind, doc.Truncated, utf8.ValidString(doc.Text), len(doc.Text))
	}
}

func TestLoadDocumentPPTXStopsAtBudgetAcrossSlides(t *testing.T) {
	slide1 := `<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><a:p><a:r><a:t>` +
		strings.Repeat("slide-one-body ", 80*1024) + `</a:t></a:r></a:p></p:cSld></p:sld>`
	// Slides 2 and 3 must never be parsed once slide 1 fills the text budget.
	slide2 := `<p:sld><unclosed-slide-2`
	slide3 := `<p:sld><a:t>SHOULD_NOT_BE_PARSED</a:t>`
	path := writeOOXMLTestArchive(t, ".pptx", "deck", map[string]string{
		"ppt/slides/slide1.xml": slide1,
		"ppt/slides/slide2.xml": slide2,
		"ppt/slides/slide3.xml": slide3,
	})
	doc, err := LoadDocument(path)
	if err != nil {
		t.Fatal(err)
	}
	if doc.Kind != "text" || !doc.Truncated || len(doc.Text) > MaxDocumentTextBytes {
		t.Fatalf("pptx budget stop: kind=%q truncated=%v len=%d", doc.Kind, doc.Truncated, len(doc.Text))
	}
	if strings.Contains(doc.Text, "SHOULD_NOT_BE_PARSED") {
		t.Errorf("pptx output includes slides beyond the text budget")
	}
}

func TestLoadDocumentOOXMLNormalSizeComplete(t *testing.T) {
	t.Run("docx-formatting", func(t *testing.T) {
		var body strings.Builder
		expected := strings.Builder{}
		for i := 0; i < 2000; i++ {
			fmt.Fprintf(&body, `<w:p><w:r><w:t>paragraph %d alpha</w:t></w:r><w:r><w:tab/><w:t>beta</w:t></w:r></w:p>`, i)
			fmt.Fprintf(&expected, "paragraph %d alpha\tbeta\n", i)
		}
		body.WriteString(`<w:p><w:r><w:t>TAIL_MARKER</w:t></w:r></w:p>`)
		expected.WriteString("TAIL_MARKER\n")
		xml := `<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>` + body.String() + `</w:body></w:document>`
		path := writeOOXMLTestArchive(t, ".docx", "normal", map[string]string{"word/document.xml": xml})
		doc, err := LoadDocument(path)
		if err != nil {
			t.Fatal(err)
		}
		if doc.Kind != "text" || doc.Truncated || doc.Text != expected.String() {
			t.Fatalf("normal 100KB+ docx mismatch: kind=%q truncated=%v len=%d wantLen=%d tailOK=%v",
				doc.Kind, doc.Truncated, len(doc.Text), expected.Len(), strings.Contains(doc.Text, "TAIL_MARKER"))
		}
	})
	t.Run("xlsx-cells-and-shared-strings", func(t *testing.T) {
		sheet := `<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row>` +
			`<c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c>` +
			`<c r="C1" t="inlineStr"><is><t>inline-cell</t></is></c><c r="D1"><v>7</v></c>` +
			`</row></sheetData></worksheet>`
		shared := `<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">` +
			`<si><t>Shared0</t></si><si><r><t>Shared</t></r><r><t>1</t></r></si></sst>`
		path := writeOOXMLTestArchive(t, ".xlsx", "book", map[string]string{
			"xl/sharedStrings.xml":     shared,
			"xl/worksheets/sheet1.xml": sheet,
		})
		doc, err := LoadDocument(path)
		if err != nil {
			t.Fatal(err)
		}
		want := "Shared0\nShared1\ninline-cell\n7\n"
		if doc.Kind != "text" || doc.Truncated || doc.Text != want {
			t.Fatalf("xlsx text = %q (kind %q truncated %v), want %q", doc.Text, doc.Kind, doc.Truncated, want)
		}
	})
	t.Run("pptx-slides-in-order", func(t *testing.T) {
		s1 := `<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><a:p><a:r><a:t>first slide</a:t></a:r></a:p></p:cSld></p:sld>`
		s2 := `<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><a:p><a:r><a:t>second slide</a:t></a:r></a:p></p:cSld></p:sld>`
		path := writeOOXMLTestArchive(t, ".pptx", "slides", map[string]string{
			"ppt/slides/slide1.xml": s1,
			"ppt/slides/slide2.xml": s2,
		})
		doc, err := LoadDocument(path)
		if err != nil {
			t.Fatal(err)
		}
		if doc.Kind != "text" || doc.Truncated || doc.Text != "first slide\nsecond slide\n" {
			t.Fatalf("pptx slides text = %q (kind %q truncated %v)", doc.Text, doc.Kind, doc.Truncated)
		}
	})
}
