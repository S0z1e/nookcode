package agent

import (
	"fmt"
	"strings"

	"nook/internal/llm"
	"nook/internal/session"
)

// hydrateRetainedMedia reloads immutable image and video blobs for messages
// retained across compaction so the next request carries their bytes rather
// than unavailable-media placeholders.
func hydrateRetainedMedia(msgs []llm.Message) {
	session.HydrateImages(msgs)
	session.HydrateVideos(msgs)
}

// writeSummaryMediaRefs appends compact text references for attached images and
// videos to a summary entry, never base64 bytes.
func writeSummaryMediaRefs(b *strings.Builder, m llm.Message, limit int) {
	for _, img := range m.Images {
		if b.Len()+128 > limit {
			b.WriteString("[additional image references omitted]\n")
			break
		}
		fmt.Fprintf(b, "[image reference] %s sha256=%s media=%s\n", truncateForSummary(img.Path, 256), truncateForSummary(img.Digest, 64), truncateForSummary(img.MediaType, 64))
	}
	for _, vid := range m.Videos {
		if b.Len()+128 > limit {
			b.WriteString("[additional video references omitted]\n")
			break
		}
		fmt.Fprintf(b, "[video: %s] sha256=%s media=%s\n", truncateForSummary(vid.Path, 256), truncateForSummary(vid.Digest, 64), truncateForSummary(vid.MediaType, 64))
	}
}
