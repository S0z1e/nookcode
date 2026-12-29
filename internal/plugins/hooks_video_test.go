package plugins

import (
	"testing"

	"nook/internal/llm"
)

func TestRehydrateImagesAlsoRestoresVideosAndDropsInvented(t *testing.T) {
	orig := []llm.Message{{
		Role: "user", Content: "watch",
		Videos: []llm.Video{{Path: "a.mp4", Digest: "d1", MediaType: "video/mp4", Data: "AAAA", Bytes: 3}},
	}}
	rewritten := []llm.Message{{
		Role: "user", Content: "watch",
		Videos: []llm.Video{
			{Path: "a.mp4", Digest: "d1", MediaType: "video/mp4"},                        // kept, bytes restored
			{Path: "invented.mp4", Digest: "evil", MediaType: "video/mp4", Data: "BBBB"}, // dropped
		},
	}}
	got := rehydrateImages(orig, rewritten)
	if len(got) != 1 || len(got[0].Videos) != 1 {
		t.Fatalf("expected only the 1 original video to survive, got %+v", got)
	}
	if got[0].Videos[0].Data != "AAAA" {
		t.Fatalf("original video bytes not restored: %+v", got[0].Videos[0])
	}
}
