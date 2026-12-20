package app

import (
	"bytes"
	"fmt"
	"image"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func sseMockServer(t *testing.T, onBody func([]byte)) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if onBody != nil {
			onBody(body)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi there\"}}]}\n\n")
		fmt.Fprint(w, "data: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
}

func mockServer(t *testing.T) *httptest.Server {
	t.Helper()
	return sseMockServer(t, nil)
}

func recordingServer(t *testing.T, bodies *[][]byte) *httptest.Server {
	t.Helper()
	return sseMockServer(t, func(body []byte) {
		*bodies = append(*bodies, body)
	})
}

// writeMockProvider gives a test root a configured provider, now that
// Setup requires one. OPENAI_BASE_URL still wins for the actual calls.
func writeMockProvider(t *testing.T, root string) {
	t.Helper()
	cfg := `{"providers": {"mock": {"apiKey": "$OPENAI_API_KEY", "baseUrl": "http://127.0.0.1:1", "api": "chat", "model": "mock"}}}`
	if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
}

// writeTestPNG writes a tiny valid PNG to root.
func writeTestPNG(t *testing.T, root, name string) {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 2, 2))
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, name), buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
}

// writeSwitchConfig writes two providers with distinct models, APIs and limits for /model tests.
func writeSwitchConfig(t *testing.T, root string) {
	t.Helper()
	cfg := `{
		"defaultProvider": "prov-a",
		"defaultModel": "a1",
		"providers": {
			"prov-a": {
				"baseUrl": "http://127.0.0.1:11/v1", "api": "chat", "apiKey": "$KEY_A",
				"models": [
					{"id": "a1", "contextWindow": 1000, "maxTokens": 100, "input": ["text"]},
					{"id": "a2", "api": "anthropic-messages", "contextWindow": 2000, "maxTokens": 200, "input": ["text", "image"]}
				]
			},
			"prov-b": {
				"baseUrl": "http://127.0.0.1:12/v1", "api": "openai-responses", "apiKey": "$KEY_B",
				"models": [{"id": "b1", "contextWindow": 3000, "maxTokens": 300}]
			},
			"prov-nokey": {
				"baseUrl": "http://127.0.0.1:13/v1", "api": "chat", "apiKey": "$KEY_MISSING",
				"models": [{"id": "n1"}]
			}
		}
	}`
	if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
}

func writeTestPlugin(t *testing.T, root, name, entry, src string) {
	t.Helper()
	dir := filepath.Join(root, ".agents", "plugins", name)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	manifest := fmt.Sprintf(`{"name": %q, "description": "%s plugin.", "version": "0.1.0", "entry": %q}`, name, name, entry)
	if err := os.WriteFile(filepath.Join(dir, "plugin.json"), []byte(manifest), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, entry), []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
}

func writePhase4Plugin(t *testing.T, root, name, src string) {
	t.Helper()
	writeTestPlugin(t, root, name, "note.js", src)
}

func newTestRunner(t *testing.T, withMockServer bool, prep func(root string)) (*App, *Runner, *[]string, string) {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OPENAI_API_KEY", "test-key")
	if withMockServer {
		srv := mockServer(t)
		t.Cleanup(srv.Close)
		t.Setenv("OPENAI_BASE_URL", srv.URL)
	}
	root := t.TempDir()
	writeMockProvider(t, root)
	if prep != nil {
		prep(root)
	}
	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, Mode: "auto", MaxSteps: 5})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = a.Store.Close() })
	var printed []string
	r := &Runner{
		App: a,
		Print: func(format string, args ...any) {
			printed = append(printed, fmt.Sprintf(format, args...))
		},
	}
	return a, r, &printed, root
}
