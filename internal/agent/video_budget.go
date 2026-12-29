package agent

import (
	"hash/maphash"
	"strings"

	"nook/internal/llm"
)

// maxRequestVideoBytes mirrors llm.MaxRequestVideoBytes for package-local checks.
const maxRequestVideoBytes = llm.MaxRequestVideoBytes

// videoTokenBytesDivisor estimates video tokens from raw (decoded) video bytes
// at roughly one token per KiB. Video token cost scales with frames/resolution
// rather than base64 characters: counting len(Data)/3 would treat base64 text
// length as plain-text tokens (~0.5 tokens per raw byte), while ignoring videos
// left multi-megabyte payloads uncounted. Path/media metadata adds framing bytes.
const videoTokenBytesDivisor = 1024

func videoRawBytes(v *llm.Video) int {
	if v.Bytes > 0 {
		return v.Bytes
	}
	if v.Data != "" {
		return len(v.Data) * 3 / 4
	}
	return 0
}

// addVideoOverhead adds per-video framing bytes to total and returns the summed
// estimated video tokens for m.Videos.
func addVideoOverhead(m *llm.Message, total *int) (videoTokens int) {
	for i := range m.Videos {
		v := &m.Videos[i]
		*total += len(v.Path) + len(v.MediaType) + len(v.Digest) + 64
		if raw := videoRawBytes(v); raw > 0 {
			videoTokens += (raw + videoTokenBytesDivisor - 1) / videoTokenBytesDivisor
		}
	}
	return videoTokens
}

// videoInputEnabled reports whether the active client API and model input
// modalities allow video content parts on the wire. Only chat serializes
// video_url parts today, and only when the model declares "video" input.
func (c *Config) videoInputEnabled() bool {
	if c == nil || c.Exec == nil || !c.Exec.VideoInput {
		return false
	}
	return c.Client == nil || c.Client.Mode() == "chat"
}

func videoPlaceholderLines(vids []llm.Video) []string {
	lines := make([]string, 0, len(vids))
	for i := range vids {
		if p := vids[i].Path; p != "" {
			lines = append(lines, "[video omitted: "+p+": active model does not support video input]")
		} else {
			lines = append(lines, "[video omitted: active model does not support video input]")
		}
	}
	return lines
}

// omitUnsupportedVideos replaces videos in a transient view message with short
// text placeholders when the active model/API cannot accept video input. The
// caller's in-memory and persisted session history is never modified, so
// switching back to a video-capable chat model sends the videos again.
func (c *Config) omitUnsupportedVideos(m *llm.Message) {
	if len(m.Videos) == 0 || c.videoInputEnabled() {
		return
	}
	m.Content = appendVideoPlaceholders(m.Content, m.Videos)
	m.Videos = nil
}

func appendVideoPlaceholders(content string, vids []llm.Video) string {
	if len(vids) == 0 {
		return content
	}
	joined := strings.Join(videoPlaceholderLines(vids), "\n")
	if content == "" {
		return joined
	}
	return content + "\n" + joined
}

// estimateMessageBase computes messageBaseBytes for a view where videos are
// omitted when videoCapable is false, keeping estimateRepairedPromptStats equal
// to estimatePromptStats(promptViewRepaired(...)).
func estimateMessageBase(m *llm.Message, contentLen int, videoCapable bool) (int, int, int) {
	if !videoCapable && len(m.Videos) > 0 {
		placeholder := strings.Join(videoPlaceholderLines(m.Videos), "\n")
		if contentLen > 0 {
			contentLen += 1 + len(placeholder)
		} else {
			contentLen += len(placeholder)
		}
		cp := *m
		cp.Videos = nil
		return messageBaseBytes(&cp, contentLen)
	}
	return messageBaseBytes(m, contentLen)
}

func hashVideos(h *maphash.Hash, vids []llm.Video) {
	hashInt64(h, int64(len(vids)))
	for i := range vids {
		v := &vids[i]
		hashStr(h, v.Path)
		hashStr(h, v.MediaType)
		hashStr(h, v.Digest)
		hashInt64(h, int64(v.Bytes))
		if v.Digest == "" {
			hashStr(h, v.Data)
		}
	}
}

// TurnWithHistoryFits checks the new task and its turn context together with
// the existing conversation history, including videos carried by older turns.
func (c *Config) TurnWithHistoryFits(history []llm.Message, task, turnContext llm.Message) bool {
	if len(history) == 0 {
		return c.FreshTurnFits(task, turnContext)
	}
	msgs := make([]llm.Message, 0, len(history)+2)
	msgs = append(msgs, history...)
	msgs = append(msgs, task, turnContext)
	return c.checkpointContextFits(msgs, c.Tools)
}
