package llm

import (
	"fmt"
	"strings"
)

// Video identifies immutable video attachment bytes by digest. Path records
// their origin. Data holds the base64 bytes in memory only, outside transcript
// JSON, like Image.
type Video struct {
	Path        string `json:"path"`
	Digest      string `json:"digest,omitempty"`
	Unavailable string `json:"-"`
	MediaType   string `json:"media_type"`
	Data        string `json:"-"`
	Bytes       int    `json:"bytes,omitempty"`
}

// DataURL renders the video as a data: URI for the Chat Completions
// video_url content block (verified with OpenAI-compatible gateways).
func (v Video) DataURL() string {
	return "data:" + v.MediaType + ";base64," + v.Data
}

// Describe renders the video for humans: path and byte size.
func (v Video) Describe() string {
	if v.Unavailable != "" {
		return v.Path + " (video unavailable: " + v.Unavailable + ")"
	}
	return fmt.Sprintf("%s (%d bytes)", v.Path, v.Bytes)
}

// UnavailableText explains a missing or unreadable saved video without
// pretending it was sent.
func (v Video) UnavailableText() string {
	reason := v.Unavailable
	if reason == "" {
		reason = "no saved video data"
	}
	return fmt.Sprintf("[Video unavailable: %s (%s)]", v.Path, reason)
}

// VideoText joins video descriptions for the short text that accompanies
// an attached video ("Video attached: ...").
func VideoText(vids []Video) string {
	parts := make([]string, 0, len(vids))
	for _, v := range vids {
		parts = append(parts, v.Describe())
	}
	return "Video attached: " + strings.Join(parts, ", ") + "."
}
