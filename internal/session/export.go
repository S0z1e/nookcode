package session

import (
	"fmt"
	"strings"

	"nook/internal/llm"
)

const maxExportToolOutput = 4000

// FormatMarkdown renders a session transcript as a human-readable Markdown document.
func FormatMarkdown(id string, msgs []llm.Message) string {
	var b strings.Builder
	if id != "" {
		fmt.Fprintf(&b, "# Session %s\n\n", id)
	} else {
		b.WriteString("# Session Transcript\n\n")
	}
	turn := 0
	for _, m := range msgs {
		switch m.Role {
		case "system":
			continue
		case "user":
			if m.Kind == "turn_context" || m.Kind == "guidance" || m.Kind == "guidance_chunk" {
				continue
			}
			turn++
			fmt.Fprintf(&b, "## Turn %d — User\n\n", turn)
			if strings.TrimSpace(m.Content) != "" {
				b.WriteString(strings.TrimRight(m.Content, "\n"))
				b.WriteString("\n\n")
			}
			for _, f := range m.Files {
				fmt.Fprintf(&b, "_Attached file: `%s`_\n\n", f.Path)
			}
			for _, doc := range m.Documents {
				fmt.Fprintf(&b, "_Attached document: `%s` (%s, %s)_\n\n", doc.Path, doc.MediaType, doc.Kind)
			}
			for _, img := range m.Images {
				fmt.Fprintf(&b, "_Attached image: `%s` (%s)_\n\n", img.Path, img.MediaType)
			}
		case "assistant":
			b.WriteString("### Assistant\n\n")
			if strings.TrimSpace(m.Content) != "" {
				b.WriteString(strings.TrimRight(m.Content, "\n"))
				b.WriteString("\n\n")
			}
			for _, tc := range m.ToolCalls {
				fmt.Fprintf(&b, "- **Tool call**: `%s` (`%s`)\n", tc.Function.Name, tc.ID)
			}
			if len(m.ToolCalls) > 0 {
				b.WriteString("\n")
			}
		case "tool":
			label := "Tool result"
			if m.ToolError {
				label = "Tool error"
			}
			body := strings.TrimSpace(m.Content)
			if len(body) > maxExportToolOutput {
				body = body[:maxExportToolOutput] + "\n... [truncated]"
			}
			fmt.Fprintf(&b, "**%s** (`%s`):\n\n```text\n%s\n```\n\n", label, m.ToolCallID, body)
		}
	}
	return b.String()
}
