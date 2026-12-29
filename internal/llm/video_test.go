package llm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestChatWireMessageWithVideos(t *testing.T) {
	vid := Video{Path: "clip.mp4", MediaType: "video/mp4", Data: "aGVsbG8=", Bytes: 5}
	img := Image{Path: "pic.png", MediaType: "image/png", Data: "aW1n", Width: 2, Height: 2, Bytes: 3}
	m := Message{Role: "user", Content: "what color?", Videos: []Video{vid}, Images: []Image{img}, Files: []TextAttachment{{Path: "a.txt", Content: "hi"}}}
	b, err := json.Marshal(chatRequest{Model: "m", Messages: toChatWireMessages([]Message{m}), Stream: true})
	if err != nil {
		t.Fatal(err)
	}
	var req map[string]any
	if err := json.Unmarshal(b, &req); err != nil {
		t.Fatal(err)
	}
	msgs := req["messages"].([]any)
	content := msgs[0].(map[string]any)["content"].([]any)
	var foundVideo, foundImage, foundText bool
	for _, p := range content {
		pm := p.(map[string]any)
		switch pm["type"] {
		case "video_url":
			foundVideo = true
			if pm["video_url"].(map[string]any)["url"] != "data:video/mp4;base64,aGVsbG8=" {
				t.Fatalf("video url = %v", pm["video_url"])
			}
		case "image_url":
			foundImage = true
		case "text":
			if pm["text"] == "what color?" {
				foundText = true
			}
		default:
			t.Fatalf("unexpected part type: %v", pm)
		}
	}
	if !foundVideo || !foundImage || !foundText {
		t.Fatalf("parts missing video/image/text (video=%v image=%v text=%v): %s", foundVideo, foundImage, foundText, b)
	}

	// Video-only (no images) still uses parts, never a plain string or image_url.
	vOnly := toChatWireMessage(Message{Role: "user", Content: "color?", Videos: []Video{vid}})
	vb, _ := json.Marshal(vOnly)
	if !strings.Contains(string(vb), `"type":"video_url"`) || strings.Contains(string(vb), "image_url") {
		t.Fatalf("video-only wire = %s", vb)
	}

	// Unavailable video (no Data) degrades to explicit text, never an empty video_url.
	lost := toChatWireMessage(Message{Role: "user", Content: "look", Videos: []Video{{Path: "lost.mp4", MediaType: "video/mp4", Unavailable: "saved video blob is missing"}}})
	lb, _ := json.Marshal(lost)
	if strings.Contains(string(lb), "video_url") || !strings.Contains(string(lb), "Video unavailable") || !strings.Contains(string(lb), "lost.mp4") {
		t.Fatalf("unavailable video wire = %s", lb)
	}
}

func TestVideoJSONRoundTripAndBytesOmitted(t *testing.T) {
	m := Message{
		Role: "user", Kind: "task", Content: "watch",
		Videos: []Video{{Path: "a/b.mp4", Digest: strings.Repeat("a", 64), MediaType: "video/mp4", Bytes: 2048, Data: "SECRETBASE64"}},
	}
	raw, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	s := string(raw)
	if strings.Contains(s, "SECRETBASE64") {
		t.Fatalf("session JSON must not contain video bytes: %s", s)
	}
	for _, key := range []string{`"videos"`, `"path":"a/b.mp4"`, `"media_type":"video/mp4"`, `"bytes":2048`} {
		if !strings.Contains(s, key) {
			t.Fatalf("session JSON missing %s: %s", key, s)
		}
	}
	var back Message
	if err := json.Unmarshal(raw, &back); err != nil {
		t.Fatal(err)
	}
	if len(back.Videos) != 1 || back.Videos[0].Path != "a/b.mp4" || back.Videos[0].MediaType != "video/mp4" || back.Videos[0].Digest != m.Videos[0].Digest || back.Videos[0].Data != "" {
		t.Fatalf("roundtrip videos = %+v", back.Videos)
	}
	if got := m.Videos[0].DataURL(); got != "data:video/mp4;base64,SECRETBASE64" {
		t.Fatalf("DataURL = %q", got)
	}
}

func TestStreamChatSendsVideoURLToEndpoint(t *testing.T) {
	var body []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		buf := make([]byte, 1<<20)
		n, _ := r.Body.Read(buf)
		body = buf[:n]
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"red\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	defer srv.Close()
	c := &Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "chat"}
	_, _, err := c.Chat(context.Background(), []Message{{
		Role: "user", Content: "what color?", Videos: []Video{{Path: "tiny.mp4", MediaType: "video/mp4", Data: "AAEC", Bytes: 3}},
	}}, nil, nil)
	if err != nil {
		t.Fatalf("chat Stream failed: %v", err)
	}
	s := string(body)
	if !strings.Contains(s, `"video_url":{"url":"data:video/mp4;base64,AAEC"}`) || strings.Contains(s, `"image_url"`) {
		t.Fatalf("chat request body missing video_url or pretending video is image: %s", s)
	}
}

func TestStreamRejectsVideoOnNonChatAPIsBeforeNetwork(t *testing.T) {
	for _, api := range []string{"responses", "anthropic", "gemini"} {
		t.Run(api, func(t *testing.T) {
			var calls atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				w.WriteHeader(http.StatusOK)
			}))
			defer srv.Close()
			c := &Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: api}
			_, _, err := c.Chat(context.Background(), []Message{{
				Role: "user", Content: "watch", Videos: []Video{{Path: "tiny.mp4", MediaType: "video/mp4", Data: "AAEC"}},
			}}, nil, nil)
			if err == nil || !strings.Contains(err.Error(), "video") || !strings.Contains(err.Error(), api) {
				t.Fatalf("Stream error = %v, want clear unsupported video error naming api %q", err, api)
			}
			if calls.Load() != 0 {
				t.Fatalf("api %s sent %d HTTP requests despite unsupported video input", api, calls.Load())
			}
		})
	}
}
