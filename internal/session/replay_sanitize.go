package session

import (
	"strings"
	"unicode/utf8"

	"nook/internal/llm"
)

// sanitizeReplayMessage neutralizes privilege-bearing fields in a replayed
// record. Session files can arrive from a repo, a share, or a sync folder,
// so resume must not trust them the way it trusts the live harness: the
// harness never persists a system message (it rebuilds one per request),
// so a replayed "system" (or "developer") record is crafted and is
// downgraded to user. Documents are re-capped to the attach budgets,
// field-sanitized, and given a fresh fence nonce so a planted known nonce
// cannot be forged by a companion document. Legitimate records pass
// through unchanged apart from the nonce rotation.
func sanitizeReplayMessage(m llm.Message) llm.Message {
	if m.Role == "system" || m.Role == "developer" {
		m.Role = "user"
	}
	if len(m.Documents) == 0 {
		return m
	}
	if len(m.Documents) > llm.MaxDocumentsPerMessage {
		m.Documents = m.Documents[:llm.MaxDocumentsPerMessage]
	}
	remaining := llm.MaxMessageDocumentTextBytes
	for i, doc := range m.Documents {
		doc.Path = sanitizeReplayField(doc.Path, 4096)
		doc.MediaType = sanitizeReplayField(doc.MediaType, 256)
		if doc.Size < 0 {
			doc.Size = 0
		}
		if doc.Kind != "text" {
			doc.Kind = "binary"
			doc.Text = ""
			doc.Truncated = false
		}
		doc = llm.FitDocumentText(doc, min(remaining, llm.MaxDocumentTextBytes))
		remaining -= len(doc.PromptText())
		if remaining < 0 {
			remaining = 0
		}
		if doc.Kind == "text" {
			doc.FenceNonce = llm.NewDocumentFenceNonce(doc.Text)
		} else {
			doc.FenceNonce = ""
		}
		m.Documents[i] = doc
	}
	return m
}

// sanitizeReplayField strips control characters (including newlines) and
// caps length, so a crafted field cannot inject prompt header lines even
// where a renderer forgets to quote it.
func sanitizeReplayField(s string, limit int) string {
	s = strings.Map(func(r rune) rune {
		if r < 0x20 || r == 0x7f {
			return -1
		}
		return r
	}, s)
	if len(s) > limit {
		s = s[:limit]
		for len(s) > 0 && s[len(s)-1] >= 0x80 && !utf8.ValidString(s) {
			s = s[:len(s)-1]
		}
	}
	return s
}

func sanitizeReplayMessages(msgs []llm.Message) []llm.Message {
	out := make([]llm.Message, 0, len(msgs))
	for _, m := range msgs {
		out = append(out, sanitizeReplayMessage(m))
	}
	return out
}
