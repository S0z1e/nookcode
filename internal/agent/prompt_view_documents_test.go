package agent

import (
	"testing"

	"nook/internal/llm"
)

func TestPersistedHistoryIncludesDocuments(t *testing.T) {
	base := []llm.Message{{Role: "user", Content: "hi"}}
	withDoc := []llm.Message{{Role: "user", Content: "hi", Documents: []llm.DocumentAttachment{
		{Path: "/tmp/a.pdf", MediaType: "application/pdf", Size: 3, Kind: "text", Text: "abc"},
	}}}
	h1, _, _ := hashPersistedHistory(base)
	h2, _, _ := hashPersistedHistory(withDoc)
	if h1 == h2 {
		t.Error("hash ignores documents")
	}
	if messagesMatchPersisted(withDoc, base) {
		t.Error("equality ignores documents")
	}
	if !messagesMatchPersisted(withDoc, withDoc) {
		t.Error("identical documents should match")
	}
}
