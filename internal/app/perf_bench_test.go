package app

import (
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"image"
	"image/png"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"nook/internal/agent"
	"nook/internal/config"
	"nook/internal/llm"
	"nook/internal/plugins"
	"nook/internal/session"
	"nook/internal/tools"
)

type benchRoundTripper struct {
	body string
}

func (rt benchRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Body != nil {
		_, _ = io.Copy(io.Discard, req.Body)
		_ = req.Body.Close()
	}
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(rt.body)),
		Request:    req,
	}, nil
}

func benchPNG(b *testing.B) string {
	b.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 128, 128))
	for i := range img.Pix {
		img.Pix[i] = byte(i * 31)
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		b.Fatal(err)
	}
	return base64.StdEncoding.EncodeToString(buf.Bytes())
}

func BenchmarkRunOnceIncrementalHistory100Msgs(b *testing.B) {
	b.Setenv("HOME", b.TempDir())
	root := b.TempDir()

	store, err := session.Open("bench-100", session.OpenOptions{Workspace: root})
	if err != nil {
		b.Fatal(err)
	}
	defer store.Close()

	pngB64 := benchPNG(b)
	imgPath := filepath.Join(root, "shot.png")
	if err := os.WriteFile(imgPath, []byte("placeholder"), 0o600); err != nil {
		b.Fatal(err)
	}

	baseMsgs := make([]llm.Message, 0, 100)
	payload := strings.Repeat("context line for realistic transcript sizing. ", 12)
	for i := 0; i < 50; i++ {
		u := llm.Message{Role: "user", Kind: "task", Content: fmt.Sprintf("turn %d: %s", i, payload)}
		if i == 0 || i == 25 {
			u.Images = []llm.Image{{
				Path:      imgPath,
				MediaType: "image/png",
				Data:      pngB64,
			}}
		}
		a := llm.Message{Role: "assistant", Content: fmt.Sprintf("answer %d: %s", i, payload)}
		if err := store.Append(u); err != nil {
			b.Fatal(err)
		}
		if err := store.Append(a); err != nil {
			b.Fatal(err)
		}
		baseMsgs = append(baseMsgs, u, a)
	}
	loadedBase, err := session.Load(store.ID)
	if err != nil {
		b.Fatal(err)
	}
	session.HydrateImages(loadedBase)

	sseBody := "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n" +
		"data: {\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":5,\"total_tokens\":105}}\n\n" +
		"data: [DONE]\n\n"
	client := &llm.Client{
		BaseURL: "http://bench.local/v1",
		APIKey:  "bench-key",
		Model:   "bench-model",
		API:     "chat",
		HTTP:    &http.Client{Transport: benchRoundTripper{body: sseBody}},
	}
	pluginReg, _ := plugins.Discover(context.Background(), root, nil, true)
	exec := &tools.Executor{Root: root, Plugins: pluginReg}
	a := &App{
		Root:             root,
		WorkspaceTrusted: true,
		Store:            store,
		History:          slices.Clone(loadedBase),
		Plugins:          pluginReg,
		ContextLimit:     128000,
		Cfg: &agent.Config{
			Client:         client,
			Exec:           exec,
			Session:        store,
			Mode:           "auto",
			MaxSteps:       2,
			MaxLLMAttempts: 1,
			ContextLimit:   128000,
		},
	}
	r := &Runner{App: a, Print: func(string, ...any) {}}
	ctx := context.Background()

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if i > 0 && i%10 == 0 {
			b.StopTimer()
			if err := store.Rewrite(loadedBase); err != nil {
				b.Fatal(err)
			}
			a.History = slices.Clone(loadedBase)
			b.StartTimer()
		}
		r.runOnce(ctx, "next task")
		if r.LastErr != nil {
			b.Fatalf("runOnce failed: %v", r.LastErr)
		}
	}
}

func BenchmarkRunOnceZeroPluginHistoryPrep(b *testing.B) {
	root := b.TempDir()
	pluginReg, _ := plugins.Discover(context.Background(), root, nil, true)
	hist := make([]llm.Message, 0, 200)
	for i := 0; i < 100; i++ {
		hist = append(hist,
			llm.Message{Role: "user", Kind: "task", Content: fmt.Sprintf("task %d with some body text", i)},
			llm.Message{Role: "assistant", Content: fmt.Sprintf("response %d with detailed explanation", i)},
		)
	}
	a := &App{
		Root:     root,
		Plugins:  pluginReg,
		History:  hist,
		toolMode: agent.ToolModeDefault,
	}
	r := &Runner{App: a, Print: func(string, ...any) {}}
	ctx := context.Background()
	userMsg := llm.Message{Role: "user", Kind: "task", Content: "next question"}

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tc, out := r.prepareTurnHistory(ctx, userMsg)
		if tc.Kind != "turn_context" || len(out) != len(hist)+2 {
			b.Fatalf("unexpected history len=%d", len(out))
		}
	}
}

func BenchmarkListResolvedModels(b *testing.B) {
	provs := make(map[string]config.Provider, 5)
	cw := 200000
	mt := 8192
	for p := 0; p < 5; p++ {
		models := make([]config.Model, 0, 50)
		for m := 0; m < 50; m++ {
			models = append(models, config.Model{
				ID:            fmt.Sprintf("model-%02d-%02d", p, m),
				Name:          fmt.Sprintf("Model %d.%d", p, m),
				ContextWindow: &cw,
				MaxTokens:     &mt,
				Input:         []string{"text", "image"},
			})
		}
		provs[fmt.Sprintf("provider-%d", p)] = config.Provider{
			BaseURL: "https://api.example.com/v1",
			API:     "anthropic-messages",
			Model:   fmt.Sprintf("flat-%d", p),
			Models:  models,
		}
	}
	cfg := &config.File{Providers: provs}

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		got := ListResolvedModels(cfg)
		if len(got) != 5 || len(got[0].Models) != 51 {
			b.Fatalf("unexpected providers=%d models=%d", len(got), len(got[0].Models))
		}
	}
}
