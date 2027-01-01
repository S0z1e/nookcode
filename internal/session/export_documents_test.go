package session

import (
	"strings"
	"testing"

	"nook/internal/llm"
)

func TestFormatMarkdownIncludesDocuments(t *testing.T) {
	out := FormatMarkdown("s1", []llm.Message{{Role: "user", Content: "see attached", Documents: []llm.DocumentAttachment{
		{Path: "/tmp/report.pdf", MediaType: "application/pdf", Kind: "binary"},
	}}})
	if !strings.Contains(out, "_Attached document: `/tmp/report.pdf` (application/pdf, binary)_") {
		t.Errorf("export missing document line:\n%s", out)
	}
}
