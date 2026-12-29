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

// MaxRequestVideoBytes caps the total raw video payload carried by one model
// request. Single videos are already capped at 50 MiB and at most four may be
// queued per message; 100 MiB fits two full-size clips (or several shorter
// clips) while refusing 150-200 MiB multi-video resends before they reach the
// provider on every step of a turn.
const MaxRequestVideoBytes = 100 << 20

// VideoRequestBytes returns the inline payload bytes carried by v in a
// request. Videos whose blob is missing (Data == "", sent as a text
// placeholder) do not count toward the request cap.
func VideoRequestBytes(v Video) int {
	if v.Data == "" {
		return 0
	}
	if v.Bytes > 0 {
		return v.Bytes
	}
	return len(v.Data) * 3 / 4
}

func requestVideoBytes(v *Video) int {
	if v == nil {
		return 0
	}
	return VideoRequestBytes(*v)
}

// RequestVideoBytes sums the inline video payload bytes carried by messages.
func RequestVideoBytes(messages []Message) int {
	total := 0
	for i := range messages {
		for j := range messages[i].Videos {
			total += VideoRequestBytes(messages[i].Videos[j])
		}
	}
	return total
}

// CheckRequestVideoCap refuses a request whose videos exceed MaxRequestVideoBytes
// before any network request is sent.
func CheckRequestVideoCap(messages []Message) error {
	total := RequestVideoBytes(messages)
	if total > MaxRequestVideoBytes {
		return fmt.Errorf("request videos total %d bytes (%.1f MiB), over the per-request cap of %d bytes (%d MiB); attach fewer or smaller videos or start a new session",
			total, float64(total)/(1<<20), MaxRequestVideoBytes, MaxRequestVideoBytes>>20)
	}
	return nil
}
