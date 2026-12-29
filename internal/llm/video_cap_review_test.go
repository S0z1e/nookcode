package llm

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestStreamVideoCapRefusesBeforeNetwork(t *testing.T) {
	const capBytes = 100 << 20 // expected per-request raw video cap (100 MiB)
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()

	halfOver := capBytes/2 + (1 << 20)
	msgs := []Message{{Role: "user", Content: "watch", Videos: []Video{
		{Path: "a.mp4", MediaType: "video/mp4", Bytes: halfOver, Data: "AAAA"},
		{Path: "b.mp4", MediaType: "video/mp4", Bytes: halfOver, Data: "BBBB"},
	}}}
	c := &Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "chat"}
	_, _, err := c.Chat(context.Background(), msgs, nil, nil)
	if err == nil {
		t.Fatal("Stream accepted a request over the per-request video byte cap")
	}
	for _, want := range []string{"video", fmt.Sprint(capBytes), fmt.Sprint(2 * halfOver)} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("cap error %q missing %q", err, want)
		}
	}
	if calls.Load() != 0 {
		t.Fatalf("cap-exceeding request reached HTTP server %d times, want 0", calls.Load())
	}

	msgs[0].Videos[0].Bytes = capBytes / 2
	msgs[0].Videos[1].Bytes = capBytes / 2
	if _, _, err := c.Chat(context.Background(), msgs, nil, nil); err != nil {
		t.Fatalf("request at exact cap was refused: %v", err)
	}
	if calls.Load() != 1 {
		t.Fatalf("expected 1 HTTP call at exact cap, got %d", calls.Load())
	}
}

func TestRequestVideoBytesIgnoresUnavailableBlob(t *testing.T) {
	messages := []Message{{Role: "user", Content: "watch", Videos: []Video{
		{Path: "missing.mp4", MediaType: "video/mp4", Bytes: 80 << 20},
		{Path: "present.mp4", MediaType: "video/mp4", Bytes: 70 << 20, Data: "QUJD"},
	}}}
	if got := RequestVideoBytes(messages); got != 70<<20 {
		t.Fatalf("RequestVideoBytes = %d, want only inline video bytes %d", got, 70<<20)
	}
	if err := CheckRequestVideoCap(messages); err != nil {
		t.Fatalf("CheckRequestVideoCap counted unavailable blob: %v", err)
	}
	if got := VideoRequestBytes(Video{Path: "missing.mp4", Bytes: 80 << 20}); got != 0 {
		t.Fatalf("VideoRequestBytes(unavailable) = %d, want 0", got)
	}
}
