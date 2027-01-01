package agent

import (
	"hash/maphash"

	"nook/internal/llm"
)

// hashDocuments folds document attachments into the persisted-history hash so
// a session differing only by documents is not mistaken for already synced.
func hashDocuments(h *maphash.Hash, docs []llm.DocumentAttachment) {
	hashInt64(h, int64(len(docs)))
	for i := range docs {
		doc := &docs[i]
		hashStr(h, doc.Path)
		hashStr(h, doc.MediaType)
		hashInt64(h, doc.Size)
		hashStr(h, doc.Kind)
		hashStr(h, doc.Text)
		hashBool(h, doc.Truncated)
	}
}
