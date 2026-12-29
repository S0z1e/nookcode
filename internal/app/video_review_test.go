package app

import (
	"context"
	"encoding/base64"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"nook/internal/llm"
	"nook/internal/session"
)

func multiAPISSE(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/event-stream")
	switch {
	case strings.HasSuffix(r.URL.Path, "/messages"):
		_, _ = io.WriteString(w, "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"role\":\"assistant\",\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}\n\n"+
			"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"+
			"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n"+
			"data: {\"type\":\"content_block_stop\",\"index\":0}\n\n"+
			"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n"+
			"data: {\"type\":\"message_stop\"}\n\n")
	case strings.HasSuffix(r.URL.Path, "/responses"):
		_, _ = io.WriteString(w, "data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\n"+
			"data: {\"type\":\"response.completed\",\"response\":{\"output\":[],\"usage\":{\"input_tokens\":10,\"output_tokens\":2,\"total_tokens\":12}}}\n\n")
	case strings.Contains(r.URL.Path, "streamGenerateContent"):
		_, _ = io.WriteString(w, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"ok\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":10,\"candidatesTokenCount\":2,\"totalTokenCount\":12}}\n\n")
	default:
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n"+
			"data: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"total_tokens\":12}}\n\n"+
			"data: [DONE]\n\n")
	}
}

func TestSwitchModelWithHistoryVideos(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)

	type reqRecord struct {
		path string
		body string
	}
	var mu sync.Mutex
	var reqs []reqRecord
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		reqs = append(reqs, reqRecord{path: r.URL.Path, body: string(b)})
		mu.Unlock()
		multiAPISSE(w, r)
	}))
	defer srv.Close()

	t.Setenv("OPENAI_API_KEY", "test-key")
	t.Setenv("OPENAI_BASE_URL", srv.URL)

	root := t.TempDir()
	cfg := `{"defaultProvider":"mock","defaultModel":"vid-model","providers":{"mock":{
		"apiKey":"$OPENAI_API_KEY","baseUrl":"` + srv.URL + `","api":"chat",
		"models":[
			{"id":"vid-model","input":["text","image","video"]},
			{"id":"text-model","input":["text"]},
			{"id":"resp-model","api":"responses","input":["text"]},
			{"id":"anth-model","api":"anthropic","input":["text"]},
			{"id":"gem-model","api":"gemini","input":["text"]}
		]
	}}}`
	if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o600); err != nil {
		t.Fatal(err)
	}
	writeTestMP4(t, root, "tiny.mp4")

	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, Mode: "auto", MaxSteps: 3, Videos: []string{"tiny.mp4"}})
	if err != nil {
		t.Fatalf("Setup: %v", err)
	}
	defer a.Store.Close()
	r := &Runner{App: a, Print: func(string, ...any) {}}

	// Turn 1 with video on a video-capable chat model.
	r.Handle(context.Background(), "describe video")
	if r.LastErr != nil {
		t.Fatalf("initial video turn failed: %v", r.LastErr)
	}
	mu.Lock()
	if len(reqs) != 1 || !strings.Contains(reqs[0].body, `"video_url"`) {
		mu.Unlock()
		t.Fatalf("initial video turn did not send video_url: %+v", reqs)
	}
	mu.Unlock()
	var rawVideoData string
	for _, m := range a.History {
		for _, v := range m.Videos {
			rawVideoData = v.Data
		}
	}
	if rawVideoData == "" {
		t.Fatal("expected video Data in live history after turn 1")
	}

	// Also put a video on an assistant history message (persisted metadata only).
	saved, err := session.Load(a.Store.ID)
	if err != nil {
		t.Fatal(err)
	}
	var savedVid llm.Video
	for _, m := range saved {
		if len(m.Videos) > 0 {
			savedVid = m.Videos[0]
		}
	}
	if savedVid.Digest == "" {
		t.Fatal("expected persisted video digest")
	}
	asstWithVideo := llm.Message{Role: "assistant", Content: "earlier note", Videos: []llm.Video{savedVid}}
	if err := a.Store.Append(asstWithVideo); err != nil {
		t.Fatal(err)
	}
	asstLive := asstWithVideo
	asstLive.Videos[0].Data = rawVideoData
	a.History = append(a.History, asstLive)

	switchAndCheck := func(model, pathSuffix string, wantVideo bool) {
		t.Helper()
		if _, _, _, err := a.SwitchModel("", model); err != nil {
			t.Fatalf("SwitchModel(%s): %v", model, err)
		}
		mu.Lock()
		before := len(reqs)
		mu.Unlock()
		r.Handle(context.Background(), "plain text turn on "+model)
		if r.LastErr != nil {
			t.Fatalf("turn on %s failed: %v", model, r.LastErr)
		}
		mu.Lock()
		got := reqs[before:]
		mu.Unlock()
		if len(got) != 1 {
			t.Fatalf("model %s sent %d requests, want 1", model, len(got))
		}
		body := got[0].body
		if pathSuffix != "" && !strings.HasSuffix(got[0].path, pathSuffix) && !strings.Contains(got[0].path, pathSuffix) {
			t.Fatalf("model %s request path = %q, want containing %q", model, got[0].path, pathSuffix)
		}
		if wantVideo {
			if !strings.Contains(body, `"video_url"`) || !strings.Contains(body, rawVideoData) {
				t.Fatalf("switched back to %s but video_url missing from request", model)
			}
		} else {
			if strings.Contains(body, `"video_url"`) || strings.Contains(body, rawVideoData) {
				t.Fatalf("model %s received video_url or video bytes after switch", model)
			}
			if !strings.Contains(body, "video omitted") {
				t.Fatalf("model %s request missing omitted-video text placeholder", model)
			}
		}
		// In-memory and persisted session histories must keep their videos.
		persistedNow, err := session.Load(a.Store.ID)
		if err != nil {
			t.Fatal(err)
		}
		vCount := 0
		for _, m := range persistedNow {
			vCount += len(m.Videos)
		}
		if vCount != 2 {
			t.Fatalf("persisted history video entries = %d after switch to %s, want 2", vCount, model)
		}
	}

	switchAndCheck("resp-model", "/responses", false)
	switchAndCheck("anth-model", "/messages", false)
	switchAndCheck("gem-model", "streamGenerateContent", false)
	switchAndCheck("text-model", "/chat/completions", false)
	switchAndCheck("vid-model", "/chat/completions", true)
}

func TestAttachFileAndVideoContextChecks(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("OPENAI_API_KEY", "test-key")
	srv := sseMockServer(t, nil)
	defer srv.Close()
	t.Setenv("OPENAI_BASE_URL", srv.URL)

	root := t.TempDir()
	cfg := `{"providers":{"mock":{"apiKey":"$OPENAI_API_KEY","baseUrl":"` + srv.URL + `","api":"chat","models":[{"id":"mock","contextWindow":128000,"input":["text","video"]}]}}}`
	if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "notes.txt"), []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}
	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, Mode: "auto", MaxSteps: 2})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()

	// Small context budget without tool schemas: 20 MiB video (~20k estimated tokens) exceeds it.
	a.Cfg.Tools = nil
	a.Cfg.System = "sys"
	a.Cfg.Client.MaxTokens = 2048
	a.Cfg.ContextLimit = 16000
	a.PendingVideos = []llm.Video{{Path: "big.mp4", MediaType: "video/mp4", Bytes: 20 << 20, Data: "AAAA"}}
	if _, err := a.AttachFile("notes.txt"); err == nil || !strings.Contains(err.Error(), "budget") {
		t.Fatalf("AttachFile with large PendingVideos err = %v, want context budget refusal", err)
	}
	if len(a.PendingFiles) != 0 {
		t.Fatal("failed AttachFile queued a pending file")
	}
	if err := a.checkAttachmentContext(llm.Message{Role: "user", Kind: "task", Videos: a.PendingVideos}); err == nil {
		t.Fatal("checkAttachmentContext ignored large video without text files")
	}

	// Without PendingVideos the small text file fits.
	a.PendingVideos = nil
	if _, err := a.AttachFile("notes.txt"); err != nil {
		t.Fatalf("AttachFile of tiny text file failed: %v", err)
	}
	a.PendingFiles = nil
	// Historical videos also count when preflighting a new attachment.
	a.History = []llm.Message{{Role: "user", Kind: "task", Content: "old", Videos: []llm.Video{{Path: "old.mp4", MediaType: "video/mp4", Bytes: 20 << 20, Data: "AAAA"}}}}
	if _, err := a.AttachFile("notes.txt"); err == nil || !strings.Contains(err.Error(), "budget") {
		t.Fatalf("AttachFile with large historical video err = %v, want context budget refusal", err)
	}
	if len(a.PendingFiles) != 0 {
		t.Fatal("failed AttachFile with historical video queued a pending file")
	}
	a.History = nil

	// AttachVideo itself also checks context budget (14 MiB video > ~11k-token budget).
	bigData := make([]byte, 14<<20)
	copy(bigData[4:], []byte("ftyp"))
	bigData[12] = 'x'
	if err := os.WriteFile(filepath.Join(root, "medium.mp4"), bigData, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := a.AttachVideo("medium.mp4"); err == nil || !strings.Contains(err.Error(), "budget") {
		t.Fatalf("AttachVideo over context budget err = %v, want budget refusal", err)
	}
	if len(a.PendingVideos) != 0 {
		t.Fatal("refused AttachVideo was still queued")
	}
}

func TestHydrateVideosMemoryCache(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	store, err := session.New("video-mem-cache")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	payloadA := append([]byte("clip-A-"), make([]byte, 1024)...)
	payloadB := append([]byte("clip-B-different"), make([]byte, 2048)...)
	dataA := base64.StdEncoding.EncodeToString(payloadA)
	dataB := base64.StdEncoding.EncodeToString(payloadB)
	if err := store.Append(llm.Message{Role: "user", Kind: "task", Content: "watch A", Videos: []llm.Video{{Path: "dir/clip.mp4", MediaType: "video/mp4", Bytes: len(payloadA), Data: dataA}}}); err != nil {
		t.Fatal(err)
	}
	if err := store.Append(llm.Message{Role: "user", Kind: "task", Content: "watch B", Videos: []llm.Video{{Path: "dir/clip.mp4", MediaType: "video/mp4", Bytes: len(payloadB), Data: dataB}}}); err != nil {
		t.Fatal(err)
	}

	saved, err := session.Load(store.ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(saved) != 2 || saved[0].Videos[0].Data != "" || saved[0].Videos[0].Digest == "" {
		t.Fatalf("unexpected saved video metadata: %+v", saved[0].Videos)
	}
	digestA := saved[0].Videos[0].Digest
	digestB := saved[1].Videos[0].Digest
	if digestA == digestB {
		t.Fatal("different video payloads produced identical digests")
	}

	a := &App{}
	m1 := slices.Clone(saved[:1])
	m1[0].Videos = slices.Clone(saved[0].Videos)
	a.hydrateImages(m1)
	if m1[0].Videos[0].Data != dataA || m1[0].Videos[0].Unavailable != "" {
		t.Fatalf("first video hydration failed: %+v", m1[0].Videos[0])
	}

	// Remove blob A from disk: subsequent hydrates of A can ONLY succeed from memory.
	blobDir := filepath.Join(filepath.Dir(session.Dir()), "blobs", "video-sha256")
	if err := os.Remove(filepath.Join(blobDir, digestA)); err != nil {
		t.Fatalf("remove blob A: %v", err)
	}

	m2 := slices.Clone(saved[:1])
	m2[0].Videos = slices.Clone(saved[0].Videos)
	a.hydrateImages(m2)
	if m2[0].Videos[0].Data != dataA || m2[0].Videos[0].Unavailable != "" || m2[0].Videos[0].Digest != digestA {
		t.Fatalf("second hydrate of unchanged video did not hit memory cache: dataLen=%d unavail=%q", len(m2[0].Videos[0].Data), m2[0].Videos[0].Unavailable)
	}

	// Same path but different digest (content changed) must NOT reuse cached A bytes.
	mB := slices.Clone(saved[1:2])
	mB[0].Videos = slices.Clone(saved[1].Videos)
	a.hydrateImages(mB)
	if mB[0].Videos[0].Data != dataB || mB[0].Videos[0].Digest != digestB {
		t.Fatalf("video B hydration reused wrong cache entry or wrong bytes: digest=%s", mB[0].Videos[0].Digest)
	}

	// nil receiver remains safe.
	(*App)(nil).hydrateImages(mB)

	// Clearing caches drops video cache too: blob A is gone from disk, so it is now unavailable.
	a.clearImageCache()
	m3 := slices.Clone(saved[:1])
	m3[0].Videos = slices.Clone(saved[0].Videos)
	a.hydrateImages(m3)
	if m3[0].Videos[0].Data != "" || m3[0].Videos[0].Unavailable == "" {
		t.Fatalf("video cache survived clearImageCache (or hid missing blob): %+v", m3[0].Videos[0])
	}
}
