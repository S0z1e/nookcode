package llm

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/xml"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"
)

const (
	MaxDocumentBytes             int64 = 24 << 20
	MaxDocumentTextBytes               = 256 << 10
	MaxMessageDocumentTextBytes        = 512 << 10
	MaxDocumentsPerMessage             = 8
	maxDocumentArchiveBytes            = 64 << 20
	maxDocumentArchiveEntryBytes       = 32 << 20
	documentTruncationMarker           = "\n[truncated]"
)

// DocumentAttachment is a document prepared for one user message.
// Kind records the extraction state ("text" when Text carries extracted content,
// "binary" when only a tool-read fallback is sent), not the file format. Because
// Kind is serialized as "kind" inside persisted session messages, keep its JSON
// tag and values stable. RPC responses expose Kind as "extraction" and derive the
// external document "kind" (pdf/docx/xlsx/pptx/text) from Path's extension.
type DocumentAttachment struct {
	Path      string `json:"path"`
	MediaType string `json:"media_type"`
	Size      int64  `json:"size"`
	// Kind is the extraction state ("text" or "binary"), not the document format.
	Kind      string `json:"kind"`
	Text      string `json:"text,omitempty"`
	Truncated bool   `json:"truncated,omitempty"`
}

// DocumentsPromptBytes returns the approximate prompt byte cost of a document list.
func DocumentsPromptBytes(docs []DocumentAttachment) int {
	total := 0
	for _, doc := range docs {
		total += len(doc.PromptText()) + 2
	}
	return total
}

// PromptText renders an extracted document or a tool-read fallback for binary.
func (d DocumentAttachment) PromptText() string {
	header := fmt.Sprintf("Attached document %q (%s, %d bytes):", filepath.Base(d.Path), d.MediaType, d.Size)
	if d.Kind != "text" {
		return header + "\n[Text extraction unavailable; use the available tools to read this document.]"
	}
	return header + "\n" + d.Text
}

// FitDocumentText applies the remaining per-message extracted-text budget.
// When remaining budget is exhausted, Text is dropped and Kind becomes "binary"
// so PromptText emits the tool-read fallback instead of stale or partial text.
func FitDocumentText(doc DocumentAttachment, remaining int) DocumentAttachment {
	if doc.Kind != "text" || len(doc.Text) <= remaining {
		return doc
	}
	doc.Truncated = true
	if remaining <= 0 {
		doc.Kind = "binary"
		doc.Text = ""
		return doc
	}
	doc.Text = truncateDocumentText(doc.Text, remaining)
	return doc
}

// LoadDocument validates and extracts a supported document. Extraction errors
// degrade to binary; path, type, and size errors remain actionable errors.
func LoadDocument(path string) (DocumentAttachment, error) {
	ext := strings.ToLower(filepath.Ext(path))
	mediaTypes := map[string]string{
		".pdf":  "application/pdf",
		".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
		".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
		".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
		".txt":  "text/plain",
		".md":   "text/markdown",
		".csv":  "text/csv",
	}
	mediaType, ok := mediaTypes[ext]
	if !ok {
		return DocumentAttachment{}, fmt.Errorf("attach_document does not support %s", ext)
	}
	info, err := os.Stat(path)
	if err != nil {
		return DocumentAttachment{}, err
	}
	if info.Size() > MaxDocumentBytes {
		return DocumentAttachment{}, fmt.Errorf("document %s exceeds 24MiB", filepath.Base(path))
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return DocumentAttachment{}, err
	}
	doc := DocumentAttachment{Path: path, MediaType: mediaType, Size: info.Size(), Kind: "binary"}
	var text string
	switch ext {
	case ".txt", ".md", ".csv":
		text = string(data)
	case ".pdf":
		text, doc.Truncated, err = extractPDFText(data)
	case ".docx", ".xlsx", ".pptx":
		text, err = extractOfficeText(ext, data)
	}
	if err == nil {
		doc.Kind = "text"
		if ext != ".pdf" {
			doc.Truncated = len(text) > MaxDocumentTextBytes
		}
		doc.Text = truncateDocumentText(text, MaxDocumentTextBytes)
	}
	return doc, nil
}

func truncateDocumentText(text string, limit int) string {
	if len(text) <= limit {
		return text
	}
	if limit <= 0 {
		return ""
	}
	marker := documentTruncationMarker
	cut := limit - len(marker)
	if cut < 0 {
		marker = ""
		cut = limit
	}
	for cut > 0 && !utf8.ValidString(text[:cut]) {
		cut--
	}
	return text[:cut] + marker
}

type cappedDocumentWriter struct {
	buf       bytes.Buffer
	truncated bool
}

func (w *cappedDocumentWriter) Write(p []byte) (int, error) {
	remaining := MaxDocumentTextBytes - w.buf.Len()
	if len(p) > remaining {
		w.truncated = true
	}
	if remaining > 0 {
		if len(p) > remaining {
			w.buf.Write(p[:remaining])
		} else {
			w.buf.Write(p)
		}
	}
	return len(p), nil
}

// pdfExtractTimeout bounds external pdftotext execution; overridable in tests.
var pdfExtractTimeout = 30 * time.Second

func extractPDFText(data []byte) (string, bool, error) {
	ctx, cancel := context.WithTimeout(context.Background(), pdfExtractTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, "pdftotext", "-", "-")
	preparePDFCommandCancellation(cmd)
	// Bound post-kill pipe drain so orphaned pipe holders cannot stall Wait.
	cmd.WaitDelay = 2 * time.Second
	cmd.Stdin = bytes.NewReader(data)
	stdout := &cappedDocumentWriter{}
	cmd.Stdout = stdout
	cmd.Stderr = &bytes.Buffer{}
	if err := cmd.Run(); err != nil {
		if ctx.Err() == context.DeadlineExceeded {
			return "", false, fmt.Errorf("pdftotext timed out after %s: %w", pdfExtractTimeout, err)
		}
		return "", false, err
	}
	return stdout.buf.String(), stdout.truncated, nil
}

type documentArchive struct {
	files  map[string]*zip.File
	budget int64
}

func openDocumentArchive(data []byte) (*documentArchive, error) {
	zr, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return nil, err
	}
	archive := &documentArchive{files: make(map[string]*zip.File), budget: maxDocumentArchiveBytes}
	for _, file := range zr.File {
		archive.files[file.Name] = file
	}
	return archive, nil
}

func (a *documentArchive) read(name string) ([]byte, error) {
	file := a.files[name]
	if file == nil {
		return nil, fmt.Errorf("document archive entry %q is missing", name)
	}
	return a.readFile(file)
}

func (a *documentArchive) readFile(file *zip.File) ([]byte, error) {
	if file.UncompressedSize64 > maxDocumentArchiveEntryBytes {
		return nil, fmt.Errorf("document archive entry %q exceeds 32MiB", file.Name)
	}
	if file.UncompressedSize64 > uint64(a.budget) {
		return nil, fmt.Errorf("document archive exceeds 64MiB")
	}
	rc, err := file.Open()
	if err != nil {
		return nil, err
	}
	defer rc.Close()
	limit := min(int64(maxDocumentArchiveEntryBytes), a.budget)
	data, err := io.ReadAll(io.LimitReader(rc, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > limit {
		return nil, fmt.Errorf("document archive entry %q exceeds extraction limits", file.Name)
	}
	a.budget -= int64(len(data))
	return data, nil
}

func extractOfficeText(ext string, data []byte) (string, error) {
	archive, err := openDocumentArchive(data)
	if err != nil {
		return "", err
	}
	switch ext {
	case ".docx":
		entry, err := archive.read("word/document.xml")
		if err != nil {
			return "", err
		}
		return extractParagraphXMLText(entry)
	case ".xlsx":
		return archive.extractSpreadsheetText()
	case ".pptx":
		return archive.extractPresentationText()
	default:
		return "", fmt.Errorf("unsupported office document %q", ext)
	}
}

func extractParagraphXMLText(data []byte) (string, error) {
	decoder := xml.NewDecoder(bytes.NewReader(data))
	var out strings.Builder
	inText := false
	for {
		token, err := decoder.Token()
		if err == io.EOF {
			return out.String(), nil
		}
		if err != nil {
			return "", err
		}
		switch token := token.(type) {
		case xml.StartElement:
			switch token.Name.Local {
			case "t":
				inText = true
			case "tab":
				out.WriteByte('\t')
			}
		case xml.CharData:
			if inText {
				out.Write(token)
			}
		case xml.EndElement:
			switch token.Name.Local {
			case "t":
				inText = false
			case "p":
				out.WriteByte('\n')
			}
		}
	}
}

func (a *documentArchive) extractSpreadsheetText() (string, error) {
	var shared []string
	if a.files["xl/sharedStrings.xml"] != nil {
		data, err := a.read("xl/sharedStrings.xml")
		if err != nil {
			return "", err
		}
		shared, err = extractSharedStrings(data)
		if err != nil {
			return "", err
		}
	}
	files := make([]*zip.File, 0)
	for name, file := range a.files {
		if strings.HasPrefix(name, "xl/worksheets/") && strings.HasSuffix(name, ".xml") {
			files = append(files, file)
		}
	}
	sortDocumentEntries(files)
	var out strings.Builder
	for _, file := range files {
		data, err := a.readFile(file)
		if err != nil {
			return "", err
		}
		text, err := extractWorksheetText(data, shared)
		if err != nil {
			return "", err
		}
		out.WriteString(text)
	}
	return out.String(), nil
}

func extractSharedStrings(data []byte) ([]string, error) {
	decoder := xml.NewDecoder(bytes.NewReader(data))
	var values []string
	var current strings.Builder
	inItem, inText := false, false
	for {
		token, err := decoder.Token()
		if err == io.EOF {
			return values, nil
		}
		if err != nil {
			return nil, err
		}
		switch token := token.(type) {
		case xml.StartElement:
			switch token.Name.Local {
			case "si":
				inItem = true
				current.Reset()
			case "t":
				inText = true
			}
		case xml.CharData:
			if inItem && inText {
				current.Write(token)
			}
		case xml.EndElement:
			switch token.Name.Local {
			case "t":
				inText = false
			case "si":
				values = append(values, current.String())
				inItem = false
			}
		}
	}
}

func extractWorksheetText(data []byte, shared []string) (string, error) {
	decoder := xml.NewDecoder(bytes.NewReader(data))
	var out strings.Builder
	var cell strings.Builder
	inCell, inValue, inText, sharedCell := false, false, false, false
	for {
		token, err := decoder.Token()
		if err == io.EOF {
			return out.String(), nil
		}
		if err != nil {
			return "", err
		}
		switch token := token.(type) {
		case xml.StartElement:
			switch token.Name.Local {
			case "c":
				inCell = true
				sharedCell = false
				cell.Reset()
				for _, attr := range token.Attr {
					if attr.Name.Local == "t" && attr.Value == "s" {
						sharedCell = true
					}
				}
			case "v":
				inValue = true
			case "t":
				inText = true
			}
		case xml.CharData:
			if inCell && (inValue || inText) {
				cell.Write(token)
			}
		case xml.EndElement:
			switch token.Name.Local {
			case "v":
				inValue = false
			case "t":
				inText = false
			case "c":
				value := cell.String()
				if sharedCell && strings.TrimSpace(value) != "" {
					index, err := strconv.Atoi(strings.TrimSpace(value))
					if err != nil || index < 0 || index >= len(shared) {
						return "", fmt.Errorf("invalid shared string index %q", value)
					}
					value = shared[index]
				}
				out.WriteString(value)
				out.WriteByte('\n')
				inCell = false
			}
		}
	}
}

func (a *documentArchive) extractPresentationText() (string, error) {
	files := make([]*zip.File, 0)
	for name, file := range a.files {
		if strings.HasPrefix(name, "ppt/slides/slide") && strings.HasSuffix(name, ".xml") {
			files = append(files, file)
		}
	}
	sortDocumentEntries(files)
	var out strings.Builder
	for _, file := range files {
		data, err := a.readFile(file)
		if err != nil {
			return "", err
		}
		text, err := extractParagraphXMLText(data)
		if err != nil {
			return "", err
		}
		out.WriteString(text)
	}
	return out.String(), nil
}

func sortDocumentEntries(files []*zip.File) {
	sort.Slice(files, func(i, j int) bool {
		left, right := files[i].Name, files[j].Name
		leftNumber, rightNumber := documentEntryNumber(left), documentEntryNumber(right)
		if leftNumber >= 0 && rightNumber >= 0 {
			return leftNumber < rightNumber
		}
		return left < right
	})
}

func documentEntryNumber(name string) int {
	base := filepath.Base(name)
	base = strings.TrimSuffix(base, filepath.Ext(base))
	index := len(base)
	for index > 0 && base[index-1] >= '0' && base[index-1] <= '9' {
		index--
	}
	if index == len(base) {
		return -1
	}
	number, err := strconv.Atoi(base[index:])
	if err != nil {
		return -1
	}
	return number
}
