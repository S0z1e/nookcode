package rpc

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"nook/internal/agent"
	"nook/internal/app"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

type usageRegressionTransport func(*http.Request) (*http.Response, error)

func (f usageRegressionTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func usageRegressionServer(t *testing.T, _ bool) (*Server, *bytes.Buffer) {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	root := t.TempDir()
	store, err := session.Open("native", session.OpenOptions{Workspace: root})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { store.Close() })
	client := &llm.Client{API: "chat", Model: "fake", APIKey: "fake", BaseURL: "https://example.invalid", HTTP: &http.Client{Transport: usageRegressionTransport(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, Header: http.Header{}, Body: io.NopCloser(strings.NewReader("data: {\"choices\":[{\"delta\":{\"content\":\"answer\"}}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}\n\ndata: [DONE]\n\n"))}, nil
	})}}
	a := &app.App{Root: root, Store: store, Cfg: &agent.Config{Client: client, Session: store, Exec: &tools.Executor{Root: root}, Mode: "auto", MaxLLMAttempts: 1}}
	r := &app.Runner{App: a, Print: func(string, ...any) {}}
	out := new(bytes.Buffer)
	s := &Server{app: a, runner: r, out: out}
	a.Cfg.OnEvent = s.onEvent
	s.refreshState()
	return s, out
}

// fakeStep is one scripted LLM reply: each POST advances one step, the last repeats.
type fakeStep struct {
	kind            string // "tool" or "text"
	tool            string
	args            map[string]any
	additionalTools []fakeStep // subsequent calls in the same assistant batch
	text            string
	thinking        string // reasoning_content deltas, streamed before text
	delay           time.Duration
	onDispatch      func(context.Context)
}

func sseChunk(delta map[string]any, finish string, usage map[string]any) string {
	chunk := map[string]any{
		"id": "chatcmpl-mock", "object": "chat.completion.chunk",
		"created": 0, "model": "mock",
		"choices": []map[string]any{{"index": 0, "delta": delta, "finish_reason": finish}},
	}
	if usage != nil {
		chunk["usage"] = usage
	}
	b, _ := json.Marshal(chunk)
	return "data: " + string(b) + "\n\n"
}

func fakeHandler(t *testing.T, steps []fakeStep) http.HandlerFunc {
	t.Helper()
	var mu sync.Mutex
	idx := 0
	return func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		mu.Lock()
		step := steps[idx]
		if idx < len(steps)-1 {
			idx++
		}
		mu.Unlock()
		if step.onDispatch != nil {
			step.onDispatch(r.Context())
		}
		if step.delay > 0 {
			time.Sleep(step.delay)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, ok := w.(http.Flusher)
		if !ok {
			t.Error("ResponseWriter does not flush")
			return
		}
		usage := map[string]any{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
		var out strings.Builder
		switch step.kind {
		case "tool":
			for index, call := range append([]fakeStep{step}, step.additionalTools...) {
				argsJSON, _ := json.Marshal(call.args)
				out.WriteString(sseChunk(map[string]any{"tool_calls": []map[string]any{{
					"index": index, "id": fmt.Sprintf("call_mock%d", index+1), "type": "function",
					"function": map[string]any{"name": call.tool, "arguments": ""},
				}}}, "", nil))
				for i := 0; i < len(argsJSON); i += 3 {
					end := min(i+3, len(argsJSON))
					out.WriteString(sseChunk(map[string]any{"tool_calls": []map[string]any{{
						"index": index, "function": map[string]any{"arguments": string(argsJSON[i:end])},
					}}}, "", nil))
				}
			}
			out.WriteString(sseChunk(map[string]any{}, "tool_calls", usage))
		default:
			if step.thinking != "" {
				for _, word := range strings.Split(step.thinking, " ") {
					out.WriteString(sseChunk(map[string]any{"reasoning_content": word + " "}, "", nil))
				}
			}
			for _, word := range strings.Split(step.text, " ") {
				out.WriteString(sseChunk(map[string]any{"content": word + " "}, "", nil))
			}
			out.WriteString(sseChunk(map[string]any{}, "stop", usage))
		}
		out.WriteString("data: [DONE]\n\n")
		_, _ = fmt.Fprint(w, out.String())
		flusher.Flush()
	}
}

// driver is a scripted GUI: it writes requests to the server's stdin
// and reads decoded JSON lines from its stdout.
type driver struct {
	t       *testing.T
	inW     *io.PipeWriter
	outR    *io.PipeReader
	events  chan map[string]any
	pending []map[string]any
	done    chan error
}

func startDriver(t *testing.T, a *app.App, runner *app.Runner) *driver {
	t.Helper()
	inR, inW := io.Pipe()
	outR, outW := io.Pipe()
	d := &driver{
		t:      t,
		inW:    inW,
		outR:   outR,
		events: make(chan map[string]any, 200),
		done:   make(chan error, 1),
	}
	go func() {
		d.done <- Run(a, runner, inR, outW)
	}()
	go func() {
		sc := bufio.NewScanner(outR)
		sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
		for sc.Scan() {
			var rec map[string]any
			if err := json.Unmarshal(sc.Bytes(), &rec); err != nil {
				t.Errorf("server wrote a non-JSON line: %q (%v)", sc.Text(), err)
				continue
			}
			d.events <- rec
		}
		close(d.events)
	}()
	return d
}

// startTestDriver sets up a test app, launches an RPC driver, and waits for "ready".
func startTestDriver(t *testing.T, mode string, steps []fakeStep, opts ...func(root string)) (*driver, *app.App, string, map[string]any) {
	t.Helper()
	a, runner, root := setupTestApp(t, mode, steps, opts...)
	d := startDriver(t, a, runner)
	ready := d.waitFor("ready", 5*time.Second)
	return d, a, root, ready
}

func (d *driver) send(v map[string]any) {
	d.t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		d.t.Fatal(err)
	}
	if _, err := d.inW.Write(append(b, '\n')); err != nil {
		d.t.Fatalf("write to server stdin: %v", err)
	}
}

func (d *driver) sendRaw(line string) {
	d.t.Helper()
	if _, err := d.inW.Write([]byte(line + "\n")); err != nil {
		d.t.Fatalf("write to server stdin: %v", err)
	}
}

func (d *driver) next(timeout time.Duration) map[string]any {
	d.t.Helper()
	select {
	case rec, ok := <-d.events:
		if !ok {
			d.t.Fatal("server closed stdout")
		}
		return rec
	case <-time.After(timeout):
		d.t.Fatal("timed out waiting for an event from the server")
		return nil
	}
}

func (d *driver) waitFor(typ string, timeout time.Duration) map[string]any {
	d.t.Helper()
	deadline := time.Now().Add(timeout)
	for {
		for i, rec := range d.pending {
			if rec["type"] == typ {
				d.pending = append(d.pending[:i], d.pending[i+1:]...)
				return rec
			}
		}
		rest := time.Until(deadline)
		if rest <= 0 {
			d.t.Fatalf("timed out waiting for event type %q", typ)
		}
		rec := d.next(rest)
		if rec["type"] == typ {
			return rec
		}
		d.pending = append(d.pending, rec)
	}
}

func (d *driver) waitForResponse(id string, timeout time.Duration) map[string]any {
	d.t.Helper()
	deadline := time.Now().Add(timeout)
	for {
		for i, rec := range d.pending {
			if rec["type"] == "response" && rec["id"] == id {
				d.pending = append(d.pending[:i], d.pending[i+1:]...)
				return rec
			}
		}
		rest := time.Until(deadline)
		if rest <= 0 {
			d.t.Fatalf("timed out waiting for response to %q", id)
		}
		rec := d.next(rest)
		if rec["type"] == "response" && rec["id"] == id {
			return rec
		}
		d.pending = append(d.pending, rec)
	}
}

func (d *driver) noSettledWithin(timeout time.Duration) {
	d.t.Helper()
	for _, rec := range d.pending {
		if rec["type"] == "agent_settled" {
			d.t.Fatalf("unexpected agent_settled: %v", rec["text"])
		}
	}
	deadline := time.After(timeout)
	for {
		select {
		case rec, ok := <-d.events:
			if !ok {
				return
			}
			if rec["type"] == "agent_settled" {
				d.t.Fatalf("unexpected agent_settled: %v", rec["text"])
			}
		case <-deadline:
			return
		}
	}
}

func (d *driver) query(t *testing.T, id, typ string, extra map[string]any) map[string]any {
	t.Helper()
	req := map[string]any{"id": id, "type": typ}
	for k, v := range extra {
		req[k] = v
	}
	d.send(req)
	resp := d.waitFor("response", 5*time.Second)
	if resp["type"] != "response" {
		t.Fatalf("%s response = %v", typ, resp)
	}
	data, _ := resp["data"].(map[string]any)
	return data
}

func (d *driver) quit(t *testing.T) {
	t.Helper()
	d.send(map[string]any{"id": "q1", "type": "quit"})
	resp := d.waitFor("response", 5*time.Second)
	if resp["id"] != "q1" {
		t.Fatalf("quit response id = %v, want q1", resp["id"])
	}
	select {
	case err := <-d.done:
		if err != nil {
			t.Fatalf("server returned error: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("server did not exit after quit")
	}
}

func setupTestApp(t *testing.T, mode string, steps []fakeStep, writePlugins ...func(root string)) (*app.App, *app.Runner, string) {
	t.Helper()
	srv := httptest.NewServer(fakeHandler(t, steps))
	t.Cleanup(srv.Close)
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "t.txt"), []byte("theta\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := fmt.Sprintf(`{"providers": {"mock": {"apiKey": "$OPENAI_API_KEY", "baseUrl": %q, "api": "chat", "models": [{"id": "mock", "input": ["text", "image"]}, {"id": "mock2", "api": "openai-responses"}]}}}`, srv.URL+"/v1")
	if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, w := range writePlugins {
		w(root)
	}
	t.Setenv("OPENAI_API_KEY", "test")
	a, err := app.Setup(app.Params{
		WorkspaceTrust: "trust",
		Root:           root, Mode: mode, MaxSteps: 10,
		BackgroundThresholdSeconds: 0, DisableBackground: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = a.Store.Close() })
	runner := &app.Runner{App: a, Print: func(string, ...any) {}}
	return a, runner, root
}

func writeTestPlugin(t *testing.T, root, name, src string) {
	t.Helper()
	dir := filepath.Join(root, ".agents", "plugins", name)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	entry := name + ".js"
	manifest := fmt.Sprintf(`{"name": %q, "description": "%s plugin.", "version": "0.1.0", "entry": %q}`, name, name, entry)
	if err := os.WriteFile(filepath.Join(dir, "plugin.json"), []byte(manifest), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, entry), []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestWaitForReplaysEarlyEvents(t *testing.T) {
	d := &driver{t: t, events: make(chan map[string]any, 10), done: make(chan error, 1)}
	d.events <- map[string]any{"type": "turn_started", "text": "task"}
	d.events <- map[string]any{"type": "response", "id": "p1"}
	resp := d.waitFor("response", 5*time.Second)
	if resp["id"] != "p1" {
		t.Fatalf("response = %v, want id p1", resp)
	}
	ev := d.waitFor("turn_started", 5*time.Second)
	if ev["text"] != "task" {
		t.Fatalf("turn_started = %v, want the early event replayed", ev)
	}
	d.events <- map[string]any{"type": "tool_start", "tool": "read"}
	d.events <- map[string]any{"type": "tool_start", "tool": "write"}
	if ev := d.waitFor("tool_start", 5*time.Second); ev["tool"] != "read" {
		t.Fatalf("first tool_start = %v, want read", ev["tool"])
	}
	if ev := d.waitFor("tool_start", 5*time.Second); ev["tool"] != "write" {
		t.Fatalf("second tool_start = %v, want write", ev["tool"])
	}
}
