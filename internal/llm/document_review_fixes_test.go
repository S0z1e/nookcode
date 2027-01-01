package llm

import (
	"archive/zip"
	"bytes"
	"fmt"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestDocumentPromptTextBinaryFullPath(t *testing.T) {
	doc := DocumentAttachment{Path: "/tmp/sub/report.pdf", MediaType: "application/pdf", Size: 42, Kind: "binary"}
	got := doc.PromptText()
	for _, want := range []string{`"/tmp/sub/report.pdf"`, "reference data", "could not be extracted", "not included"} {
		if !strings.Contains(got, want) {
			t.Errorf("PromptText = %q, want substring %q", got, want)
		}
	}
	text := DocumentAttachment{Path: "/tmp/sub/note.txt", MediaType: "text/plain", Size: 5, Kind: "text", Text: "hello"}
	if got := text.PromptText(); !strings.Contains(got, `"/tmp/sub/note.txt"`) || !strings.Contains(got, "\nhello\n<<<end-document-content:") {
		t.Errorf("text PromptText = %q", got)
	}
}

func TestDocumentPromptTextTruncatedMarker(t *testing.T) {
	// PDF path: Truncated set, marker not embedded in Text.
	pdf := DocumentAttachment{Path: "/tmp/big.pdf", MediaType: "application/pdf", Size: 1 << 20, Kind: "text", Text: "page one", Truncated: true}
	if got := pdf.PromptText(); !strings.Contains(got, "page one"+documentTruncationMarker+"\n<<<end-document-content:") {
		t.Errorf("truncated PDF PromptText = %q, want marker inside fence", got)
	}
	// Other formats embed the marker via truncateDocumentText; no doubling.
	embedded := DocumentAttachment{Path: "/tmp/big.txt", MediaType: "text/plain", Size: 1 << 20, Kind: "text", Text: "page one" + documentTruncationMarker, Truncated: true}
	if got := embedded.PromptText(); strings.Count(got, documentTruncationMarker) != 1 {
		t.Errorf("embedded-marker PromptText = %q, want exactly one marker", got)
	}
	// Untruncated text gets no marker.
	whole := DocumentAttachment{Path: "/tmp/small.txt", MediaType: "text/plain", Size: 8, Kind: "text", Text: "page one"}
	if got := whole.PromptText(); strings.Contains(got, documentTruncationMarker) {
		t.Errorf("untruncated PromptText = %q, want no marker", got)
	}
}

func TestValidateExtractedPDFText(t *testing.T) {
	if _, err := validateExtractedPDFText("bad \xff text", false); err == nil {
		t.Error("invalid UTF-8 accepted")
	}
	if _, err := validateExtractedPDFText("nul\x00byte", false); err == nil {
		t.Error("NUL accepted")
	}
	// Truncated mid-rune: partial final rune dropped, rest kept.
	got, err := validateExtractedPDFText("caf\xc3", true)
	if err != nil || got != "caf" {
		t.Errorf("truncated = %q, %v; want caf", got, err)
	}
	// Genuine replacement char at the truncation point survives.
	got, err = validateExtractedPDFText("caf�", true)
	if err != nil || got != "caf�" {
		t.Errorf("replacement char = %q, %v", got, err)
	}
}

func TestTruncateDocumentTextRuneBoundary(t *testing.T) {
	text := strings.Repeat("é", 1000) // 2 bytes each
	got := truncateDocumentText(text, 101)
	if !utf8.ValidString(got) || len(got) > 101 || !strings.HasSuffix(got, documentTruncationMarker) {
		t.Errorf("truncate = %d bytes valid=%v", len(got), utf8.ValidString(got))
	}
}

func TestOpenDocumentArchiveEntryCap(t *testing.T) {
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for i := 0; i <= maxDocumentArchiveEntries; i++ {
		w, err := zw.Create(fmt.Sprintf("entry-%d.xml", i))
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte("<x/>")); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := openDocumentArchive(buf.Bytes()); err == nil {
		t.Fatal("archive over entry cap accepted")
	}
}

func TestLoadDocumentSharedStringsEntryCapDegradesToBinary(t *testing.T) {
	shared := "<sst>" + strings.Repeat("<si/>", maxSharedStringEntries+1) + "</sst>"
	sheet := `<worksheet><sheetData><row><c r="A1" t="s"><v>0</v></c></row></sheetData></worksheet>`
	path := writeOOXMLTestArchive(t, ".xlsx", "many-shared", map[string]string{
		"xl/sharedStrings.xml":     shared,
		"xl/worksheets/sheet1.xml": sheet,
	})
	doc, err := LoadDocument(path)
	if err != nil {
		t.Fatal(err)
	}
	if doc.Kind != "binary" || doc.Text != "" {
		t.Fatalf("shared strings over entry cap = kind %q text len %d, want binary fallback", doc.Kind, len(doc.Text))
	}
}

func TestExtractSharedStringsRetainedByteCap(t *testing.T) {
	entry := "<si><t>" + strings.Repeat("x", officeTextCollectLimit) + "</t></si>"
	shared := "<sst>" + strings.Repeat(entry, maxSharedStringBytes/officeTextCollectLimit+1) + "</sst>"
	if _, err := extractSharedStrings(strings.NewReader(shared), nil); err == nil {
		t.Fatal("shared strings over retained byte cap accepted")
	}
}

func TestLoadDocumentSkipsSharedStringsWithoutWorksheets(t *testing.T) {
	path := writeOOXMLTestArchive(t, ".xlsx", "no-sheets", map[string]string{
		"xl/sharedStrings.xml": "<sst><si><t>unreferenced</t>",
	})
	doc, err := LoadDocument(path)
	if err != nil {
		t.Fatal(err)
	}
	if doc.Kind != "text" || doc.Text != "" {
		t.Fatalf("xlsx without worksheets = kind %q text %q, want empty text", doc.Kind, doc.Text)
	}
}

func TestSortDocumentEntriesTotalOrder(t *testing.T) {
	files := []*zip.File{
		{FileHeader: zip.FileHeader{Name: "xl/worksheets/sheet10.xml"}},
		{FileHeader: zip.FileHeader{Name: "xl/worksheets/sheetA.xml"}},
		{FileHeader: zip.FileHeader{Name: "xl/worksheets/sheet2.xml"}},
		{FileHeader: zip.FileHeader{Name: "xl/worksheets/sheet1.xml"}},
	}
	sortDocumentEntries(files)
	got := make([]string, 0, len(files))
	for _, file := range files {
		got = append(got, file.Name)
	}
	want := []string{
		"xl/worksheets/sheet1.xml",
		"xl/worksheets/sheet2.xml",
		"xl/worksheets/sheet10.xml",
		"xl/worksheets/sheetA.xml",
	}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("sorted entries = %v, want %v", got, want)
	}
}

func TestValidateExtractedPDFTextTrailingInvalid(t *testing.T) {
	// Arbitrary trailing invalid bytes are not stripped even when truncated:
	// they are not an incomplete rune, so the document degrades to binary.
	for _, text := range []string{"abc\xff\xff", "abc\x80\x80", "abc\xc3\x28"} {
		if _, err := validateExtractedPDFText(text, true); err == nil {
			t.Errorf("validateExtractedPDFText(%q, true) accepted invalid tail", text)
		}
	}
	// A genuine incomplete final rune (2 of 3 bytes) is dropped.
	got, err := validateExtractedPDFText("abc\xe4\xb8", true)
	if err != nil || got != "abc" {
		t.Errorf("incomplete rune = %q, %v; want abc", got, err)
	}
}

func TestFitDocumentTextBudgetCoversFraming(t *testing.T) {
	doc := DocumentAttachment{
		Path: "/tmp/big.txt", MediaType: "text/plain", Size: 1 << 20,
		Kind: "text", Text: strings.Repeat("a", MaxDocumentTextBytes),
	}
	fitted := FitDocumentText(doc, MaxDocumentTextBytes)
	if fitted.Kind != "text" || !fitted.Truncated {
		t.Fatalf("fitted = kind %s truncated %v", fitted.Kind, fitted.Truncated)
	}
	if n := len(fitted.PromptText()); n > MaxDocumentTextBytes {
		t.Errorf("rendered prompt = %d bytes, exceeds cap %d", n, MaxDocumentTextBytes)
	}
	if !strings.HasSuffix(fitted.Text, documentTruncationMarker) {
		t.Errorf("fitted text missing truncation marker")
	}
	// A budget too small for framing plus excerpt degrades to binary.
	if tiny := FitDocumentText(doc, 64); tiny.Kind != "binary" || tiny.Text != "" {
		t.Errorf("tiny budget = %+v, want binary", tiny)
	}
	// Within budget: untouched.
	small := DocumentAttachment{Path: "/tmp/s.txt", MediaType: "text/plain", Size: 5, Kind: "text", Text: "hello"}
	if got := FitDocumentText(small, MaxDocumentTextBytes); got != small {
		t.Errorf("small doc changed: %+v", got)
	}
}

func TestDocumentsPromptBytesWeightsNonASCII(t *testing.T) {
	cjk := DocumentAttachment{Path: "/tmp/c.txt", MediaType: "text/plain", Size: 30, Kind: "text", Text: strings.Repeat("漢", 10)}
	ascii := DocumentAttachment{Path: "/tmp/a.txt", MediaType: "text/plain", Size: 30, Kind: "text", Text: strings.Repeat("a", 30)}
	// Same byte length of text; CJK must weigh more so the bytes/3 estimator
	// does not undercount it.
	if DocumentsPromptBytes([]DocumentAttachment{cjk}) <= DocumentsPromptBytes([]DocumentAttachment{ascii}) {
		t.Errorf("CJK prompt bytes %d <= ASCII %d",
			DocumentsPromptBytes([]DocumentAttachment{cjk}),
			DocumentsPromptBytes([]DocumentAttachment{ascii}))
	}
}
