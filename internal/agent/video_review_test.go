package agent

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"nook/internal/checkpoint"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

func TestPromptViewVideoHashAndEquality(t *testing.T) {
	sumABCD := sha256.Sum256([]byte("ABCD"))
	realDigest := hex.EncodeToString(sumABCD[:])
	base := func() []llm.Message {
		return []llm.Message{{
			Role: "user", Kind: "task", Content: "watch",
			Videos: []llm.Video{{Path: "clip.mp4", Digest: realDigest, MediaType: "video/mp4", Bytes: 4, Data: "QUJDRA=="}},
		}}
	}
	baseHash, _, _ := hashPersistedHistory(base())

	for _, tc := range []struct {
		name  string
		mutFn func(*llm.Message)
	}{
		{"different digest", func(m *llm.Message) { m.Videos[0].Digest = strings.Repeat("b", 64) }},
		{"different path", func(m *llm.Message) { m.Videos[0].Path = "other.mp4" }},
		{"different media type", func(m *llm.Message) { m.Videos[0].MediaType = "video/webm" }},
		{"different byte size", func(m *llm.Message) { m.Videos[0].Bytes = 999 }},
		{"extra video", func(m *llm.Message) {
			m.Videos = append(m.Videos, llm.Video{Path: "b.mp4", Digest: strings.Repeat("b", 64), Bytes: 8})
		}},
		{"no videos", func(m *llm.Message) { m.Videos = nil }},
		{"different data without digest", func(m *llm.Message) {
			m.Videos[0].Digest = ""
			m.Videos[0].Data = "REVG"
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := base()
			b := base()
			// b plays the persisted transcript role (no inline Data).
			b[0].Videos[0].Data = ""
			tc.mutFn(&b[0])
			if tc.name == "different data without digest" {
				a[0].Videos[0].Digest = ""
			}
			hb, _, _ := hashPersistedHistory(b)
			if hb == baseHash {
				if tc.name != "different data without digest" {
					t.Fatalf("hashPersistedHistory ignored video change (%s)", tc.name)
				}
			}
			if messagesMatchPersisted(a, b) {
				t.Fatalf("messagesMatchPersisted treated video difference (%s) as equal", tc.name)
			}
		})
	}

	// Messages differing only in inline Data when Digest is empty hash differently.
	c0, d0 := base(), base()
	c0[0].Videos[0].Digest = ""
	d0[0].Videos[0].Digest = ""
	d0[0].Videos[0].Data = "REVG"
	if mustHashVideos(c0) == mustHashVideos(d0) {
		t.Fatal("hashPersistedHistory ignored Data when Digest is empty")
	}

	// Live hydrated message and saved reference-only message match on digest,
	// and identical video hashes are equal across the pair.
	a, b := base(), base()
	b[0].Videos[0].Data = ""
	if ha, hb := mustHashVideos(a), mustHashVideos(b); ha != hb {
		t.Fatalf("same video digest produced different hashes: %d vs %d", ha, hb)
	}
	if !messagesMatchPersisted(a, b) {
		t.Fatal("identical video references reported as not matching")
	}

	// Data-only messages without a digest still compare by content.
	c, d := base(), base()
	c[0].Videos[0].Digest = ""
	d[0].Videos[0].Digest = ""
	d[0].Videos[0].Data = "REVG"
	if messagesMatchPersisted(c, d) {
		t.Fatal("videos with same metadata and no digest matched despite differing raw Data")
	}
}

func mustHashVideos(msgs []llm.Message) uint64 {
	h, _, ok := hashPersistedHistory(msgs)
	if !ok {
		panic("hashPersistedHistory not hashable")
	}
	return h
}

func TestSessionMatchesRepairedDistinguishesVideos(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	store, err := session.New("video-hash-sync")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	persisted := llm.Message{
		Role: "user", Kind: "task", Content: "watch",
		Videos: []llm.Video{{Path: "clip.mp4", MediaType: "video/mp4", Bytes: 4, Data: "QUJDRA=="}},
	}
	if err := store.Append(persisted); err != nil {
		t.Fatal(err)
	}
	saved, err := session.Load(store.ID)
	if err != nil {
		t.Fatal(err)
	}
	live := slices.Clone(saved)
	live[0].Videos = slices.Clone(saved[0].Videos)
	live[0].Videos[0].Data = "QUJDRA=="

	cfg := &Config{Session: store}
	if !cfg.sessionMatchesRepaired(live) {
		t.Fatal("sessionMatchesRepaired failed to match hydrated live videos with saved references")
	}
	// Only Videos change; transcript file size and mtime stay unchanged.
	changed := slices.Clone(live)
	changed[0].Videos = slices.Clone(live[0].Videos)
	changed[0].Videos[0].Digest = strings.Repeat("f", 64)
	if cfg.sessionMatchesRepaired(changed) {
		t.Fatal("sessionMatchesRepaired cache hit ignored changed video digest")
	}
	changed[0].Videos[0].Digest = ""
	changed[0].Videos[0].Path = "other-name.mp4"
	if cfg.sessionMatchesRepaired(changed) {
		t.Fatal("sessionMatchesRepaired cache hit ignored changed video path")
	}
	if !cfg.sessionMatchesRepaired(live) {
		t.Fatal("sessionMatchesRepaired failed to match unchanged videos again")
	}
}

func TestVideoTokenAndByteEstimation(t *testing.T) {
	small := []llm.Message{{Role: "user", Kind: "task", Content: "describe"}}
	big := []llm.Message{{Role: "user", Kind: "task", Content: "describe", Videos: []llm.Video{{
		Path: "big.mp4", MediaType: "video/mp4", Digest: strings.Repeat("a", 64), Bytes: 40 << 20, Data: "AAAA",
	}}}}
	tokensSmall := estimatePromptTokens(small, nil)
	tokensBig := estimatePromptTokens(big, nil)
	if tokensBig <= tokensSmall+30000 {
		t.Fatalf("40 MiB video barely changed token estimate: without=%d with=%d", tokensSmall, tokensBig)
	}
	// Must not treat base64 payload size as plain text tokens (~14M tokens for 40 MiB raw).
	if tokensBig > 200000 {
		t.Fatalf("video token estimate looks like raw/base64 text length: %d tokens for 40 MiB video", tokensBig)
	}
	if tokensBigger := estimatePromptTokens([]llm.Message{{Role: "user", Content: "describe", Videos: []llm.Video{{Path: "bigger.mp4", Bytes: 80 << 20}}}}, nil); tokensBigger <= tokensBig {
		t.Fatalf("80 MiB video estimated at %d tokens, not more than 40 MiB (%d)", tokensBigger, tokensBig)
	}

	cfg := &Config{
		Client:       &llm.Client{API: "chat", MaxTokens: 2048},
		Exec:         &tools.Executor{VideoInput: true},
		ContextLimit: 32000,
	}
	if cfg.needsCompact(small) {
		t.Fatal("tiny text task unexpectedly needs compaction")
	}
	if !cfg.needsCompact(big) {
		t.Fatal("40 MiB video in history did not trigger needsCompact")
	}

	// View-level omission on non-video models also keeps their estimate small.
	cfg.Exec.VideoInput = false
	if cfg.needsCompact(big) {
		t.Fatal("video on non-video model was omitted from wire view yet still counted in context budget")
	}

	// Direct messageBaseBytes / estimatePromptStats accounting and exact view parity.
	baseB, _, _ := messageBaseBytes(&small[0], len(small[0].Content))
	vidB, vidImgs, vidTok := messageBaseBytes(&big[0], len(big[0].Content))
	if vidB <= baseB || vidImgs != 0 || vidTok < 40000 {
		t.Fatalf("messageBaseBytes video stats = (%d bytes, %d imgs, %d vidTok), base bytes %d", vidB, vidImgs, vidTok, baseB)
	}
	_, _, statVidTok := estimatePromptStats(big, nil)
	if statVidTok != vidTok {
		t.Fatalf("estimatePromptStats video tokens = %d, want %d", statVidTok, vidTok)
	}
	for _, capable := range []bool{true, false} {
		cfg.Exec.VideoInput = capable
		cfg.Client.API = "chat"
		repaired := append([]llm.Message{{Role: "system", Content: "sys"}}, slices.Clone(big)...)
		gb, gi, gv := estimateRepairedPromptStats(repaired, cfg.Tools, false, cfg.videoInputEnabled())
		wb, wi, wv := estimatePromptStats(cfg.promptViewRepaired(repaired), cfg.Tools)
		if gb != wb || gi != wi || gv != wv {
			t.Fatalf("videoCapable=%v estimateRepairedPromptStats (%d,%d,%d) != estimatePromptStats(view) (%d,%d,%d)", capable, gb, gi, gv, wb, wi, wv)
		}
	}
	if maxRequestVideoBytes != 100<<20 {
		t.Fatalf("maxRequestVideoBytes = %d, want %d", maxRequestVideoBytes, 100<<20)
	}
}

func TestPromptViewOmitsUnsupportedVideos(t *testing.T) {
	videoData := "aGVsbG8tdmlkZW8tc2VjcmV0"
	history := []llm.Message{
		{Role: "user", Kind: "task", Content: "watch", Videos: []llm.Video{{Path: "user.mp4", MediaType: "video/mp4", Bytes: 18, Data: videoData}}},
		{Role: "assistant", Content: "saw it", Videos: []llm.Video{{Path: "asst.mp4", MediaType: "video/mp4", Bytes: 18, Data: videoData}}},
	}

	t.Run("view strips for non-chat and chat without video input", func(t *testing.T) {
		for _, tc := range []struct {
			name, api string
			videoIn   bool
			want      bool
		}{
			{"chat video input", "chat", true, true},
			{"chat text only", "chat", false, false},
			{"responses with video flag", "responses", true, false},
			{"anthropic with video flag", "anthropic", true, false},
			{"gemini with video flag", "gemini", true, false},
		} {
			t.Run(tc.name, func(t *testing.T) {
				c := &Config{Client: &llm.Client{API: tc.api}, Exec: &tools.Executor{VideoInput: tc.videoIn}}
				out := c.promptView(history)
				for i, m := range out {
					if tc.want {
						if len(m.Videos) != 1 {
							t.Fatalf("msg %d lost videos on capable model", i)
						}
						continue
					}
					if len(m.Videos) != 0 {
						t.Fatalf("msg %d kept videos in view for unsupported model (%+v)", i, m.Videos)
					}
					if !strings.Contains(m.Content, "video omitted") || !strings.Contains(m.Content, "does not support video input") {
						t.Fatalf("msg %d content missing video placeholder: %q", i, m.Content)
					}
					if strings.Contains(m.Content, videoData) {
						t.Fatalf("msg %d placeholder leaked base64 video data", i)
					}
				}
				// Original persisted/in-memory history is untouched.
				for i := range history {
					if len(history[i].Videos) != 1 || history[i].Videos[0].Data != videoData {
						t.Fatalf("promptView mutated original history msg %d", i)
					}
				}
			})
		}
	})

	t.Run("Stream succeeds after switching to non-video model", func(t *testing.T) {
		for _, tc := range []struct {
			name, api string
			videoIn   bool
			sse       string
		}{
			{"anthropic api", "anthropic", false, anthropicTextSSE("done")},
			{"responses api", "responses", true, "data: {\"type\":\"response.output_text.delta\",\"delta\":\"done\"}\n\ndata: {\"type\":\"response.completed\",\"response\":{\"output\":[],\"usage\":{\"input_tokens\":10,\"output_tokens\":2,\"total_tokens\":12}}}\n\n"},
			{"gemini api", "gemini", false, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"done\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":10,\"candidatesTokenCount\":2,\"totalTokenCount\":12}}\n\n"},
			{"chat without video input", "chat", false, "data: {\"choices\":[{\"delta\":{\"content\":\"done\"}}]}\n\ndata: [DONE]\n\n"},
			{"chat with video input control", "chat", true, "data: {\"choices\":[{\"delta\":{\"content\":\"done\"}}]}\n\ndata: [DONE]\n\n"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var calls atomic.Int32
				var lastBody atomic.Value
				lastBody.Store("")
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					calls.Add(1)
					b, _ := io.ReadAll(r.Body)
					lastBody.Store(string(b))
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, tc.sse)
				}))
				defer srv.Close()

				c := &Config{
					Client:   &llm.Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: tc.api},
					Exec:     &tools.Executor{Root: t.TempDir(), VideoInput: tc.videoIn},
					MaxSteps: 2,
					Mode:     "auto",
				}
				if _, _, err := c.RunTask(context.Background(), slices.Clone(history), "next question"); err != nil {
					t.Fatalf("RunTask failed for %s: %v", tc.name, err)
				}
				if calls.Load() != 1 {
					t.Fatalf("HTTP calls = %d, want 1", calls.Load())
				}
				body := lastBody.Load().(string)
				if tc.videoIn && tc.api == "chat" {
					if !strings.Contains(body, `"video_url"`) || !strings.Contains(body, videoData) {
						t.Fatalf("video-capable chat request missing video_url: %s", body)
					}
				} else {
					if strings.Contains(body, `"video_url"`) || strings.Contains(body, videoData) {
						t.Fatalf("unsupported model received video parts/data: %s", body)
					}
					if !strings.Contains(body, "video omitted") {
						t.Fatalf("unsupported model request missing video placeholder text: %s", body)
					}
				}
			})
		}
	})
}

func anthropicTextSSE(text string) string {
	return fmt.Sprintf("data: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"role\":\"assistant\",\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}\n\n"+
		"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"+
		"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":%q}}\n\n"+
		"data: {\"type\":\"content_block_stop\",\"index\":0}\n\n"+
		"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n"+
		"data: {\"type\":\"message_stop\"}\n\n", text)
}

func TestAgentRequestVideoHardCapBeforeStream(t *testing.T) {
	const perFile = 40 << 20
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()

	vids := []llm.Video{
		{Path: "1.mp4", MediaType: "video/mp4", Bytes: perFile, Data: "AAAA"},
		{Path: "2.mp4", MediaType: "video/mp4", Bytes: perFile, Data: "BBBB"},
		{Path: "3.mp4", MediaType: "video/mp4", Bytes: perFile, Data: "CCCC"},
	}
	c := &Config{
		Client:   &llm.Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "chat"},
		Exec:     &tools.Executor{Root: t.TempDir(), VideoInput: true},
		MaxSteps: 1,
		// ContextLimit 0 isolates the hard per-request cap from compaction.
		ContextLimit: 0,
	}
	_, _, err := c.RunTask(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "watch", Videos: vids}}, "watch")
	if err == nil || !strings.Contains(err.Error(), "video") {
		t.Fatalf("RunTask with 120 MiB of videos err = %v, want clear per-request video cap refusal", err)
	}
	if calls.Load() != 0 {
		t.Fatalf("over-cap request sent %d HTTP requests, want 0", calls.Load())
	}
}

func TestCompactionHydratesVideosSummaryAndArtifacts(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	store, err := session.New("compact-video")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	videoData := "QUJDREVGR0hJSktMTU5P"
	taskMsg := llm.Message{
		Role: "user", Kind: "task", Content: "analyze this clip",
		Videos: []llm.Video{{Path: "clips/intro.mp4", MediaType: "video/mp4", Bytes: 16, Data: videoData}},
	}
	msgs := []llm.Message{
		{Role: "system", Content: "sys"},
		taskMsg,
		{Role: "assistant", Content: "analyzing"},
		{Role: "user", Kind: "steering", Content: "more detail"},
	}
	for _, m := range msgs[1:] {
		if err := store.Append(m); err != nil {
			t.Fatal(err)
		}
	}

	// Summary prompt references videos without embedding base64 bytes.
	prompt, err := BuildCompactPrompt(msgs, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(prompt, "[video:") || !strings.Contains(prompt, "clips/intro.mp4") {
		t.Fatalf("compact summary prompt missing video reference: %s", prompt)
	}
	if strings.Contains(prompt, videoData) {
		t.Fatal("compact summary prompt leaked base64 video bytes")
	}

	cfg := &Config{
		Session:      store,
		ContextLimit: 0,
		Exec:         &tools.Executor{Root: t.TempDir(), VideoInput: true},
		CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
			return "compact summary mentioning intro.mp4", llm.Usage{}, nil
		},
	}
	// Pass hydrated live history as the loop does.
	live := slices.Clone(msgs)
	out, _, err := cfg.Compact(context.Background(), live)
	if err != nil {
		t.Fatalf("Compact failed: %v", err)
	}

	foundTaskVideo := false
	foundArtifact := false
	for _, m := range out {
		if m.Kind == "checkpoint" {
			st, err := checkpoint.Decode([]byte(m.Content))
			if err != nil {
				t.Fatalf("decode checkpoint: %v", err)
			}
			for _, a := range st.Artifacts {
				if a.Kind == "video" && a.Path == "clips/intro.mp4" {
					foundArtifact = true
					if a.MediaType != "video/mp4" {
						t.Fatalf("video artifact media type = %q", a.MediaType)
					}
				}
			}
		}
		for _, v := range m.Videos {
			if v.Path == "clips/intro.mp4" {
				foundTaskVideo = true
				if v.Data != videoData || v.Unavailable != "" {
					t.Fatalf("retained video after compaction not hydrated: data=%q unavail=%q", v.Data, v.Unavailable)
				}
				// Next model request must carry the video part, never [Video unavailable].
				view := cfg.promptView([]llm.Message{m})
				if len(view[0].Videos) != 1 || view[0].Videos[0].Data != videoData {
					t.Fatalf("promptView lost hydrated video after compaction: %+v", view[0].Videos)
				}
			}
		}
	}
	if !foundTaskVideo {
		t.Fatal("compaction did not retain task message with its video")
	}
	if !foundArtifact {
		t.Fatal("checkpoint artifacts missing video path")
	}

	// Persisted transcript still stores no inline base64 bytes.
	saved, err := session.Load(store.ID)
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range saved {
		for _, v := range m.Videos {
			if v.Data != "" {
				t.Fatal("persisted transcript contains inline video Data")
			}
		}
	}
}
