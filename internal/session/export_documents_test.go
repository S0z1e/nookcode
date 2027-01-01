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

func TestFormatMarkdownSanitizesAttachmentPaths(t *testing.T) {
	out := FormatMarkdown("s`1\n# forged", []llm.Message{{Role: "user", Content: "hi",
		Files:     []llm.TextAttachment{{Path: "/tmp/a`b\n# forged.txt"}},
		Documents: []llm.DocumentAttachment{{Path: "/tmp/x`\n## Turn 99.pdf", MediaType: "application/pdf", Kind: "binary"}},
		Images:    []llm.Image{{Path: "/tmp/i`\r\n.png", MediaType: "image/png"}},
	}})
	for _, forged := range []string{"\n# forged", "\n## Turn 99"} {
		if strings.Contains(out, forged) {
			t.Errorf("export contains injected line %q:\n%s", forged, out)
		}
	}
	for _, line := range strings.Split(out, "\n") {
		if strings.HasPrefix(line, "_Attached") && strings.Count(line, "`") != 2 {
			t.Errorf("attachment line has unbalanced code span: %q", line)
		}
	}
}
