package rpc

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"nook/internal/app"
	"nook/internal/llm"
)

func waitEffortResponse(d *driver, id string, timeout time.Duration) map[string]any {
	d.t.Helper()
	deadline := time.Now().Add(timeout)
	for {
		for i, rec := range d.pending {
			if (rec["type"] == "response" || rec["type"] == "error") && rec["id"] == id {
				d.pending = append(d.pending[:i], d.pending[i+1:]...)
				return rec
			}
		}
		rest := time.Until(deadline)
		if rest <= 0 {
			d.t.Fatalf("timed out waiting for response to %q", id)
		}
		rec := d.next(rest)
		if (rec["type"] == "response" || rec["type"] == "error") && rec["id"] == id {
			return rec
		}
		d.pending = append(d.pending, rec)
	}
}

func setupEffortRPCApp(t *testing.T, handler http.Handler) (*app.App, *app.Runner, string) {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("OPENAI_API_KEY", "test")
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "t.txt"), []byte("theta\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := fmt.Sprintf(`{"providers":{"mock":{"apiKey":"$OPENAI_API_KEY","baseUrl":%q,"api":"chat","models":[{"id":"reasoning","reasoning":true,"effort":"low","contextWindow":1000000,"efforts":["low","medium","high"]},{"id":"restricted","reasoning":true,"effort":"low","efforts":["low"]},{"id":"legacy"}]}}}`, srv.URL+"/v1")
	if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	a, err := app.Setup(app.Params{WorkspaceTrust: "trust", Root: root, Mode: "auto", MaxSteps: 10, BackgroundThresholdSeconds: 0, DisableBackground: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = a.Store.Close() })
	runner := &app.Runner{App: a, Print: func(string, ...any) {}}
	return a, runner, root
}

func TestSetEffortDuringTurnAppliesToNextRequest(t *testing.T) {
	var requests atomic.Int32
	firstStarted := make(chan struct{})
	releaseFirst := make(chan struct{})
	bodies := make(chan map[string]any, 2)
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var decoded map[string]any
		_ = json.Unmarshal(body, &decoded)
		bodies <- decoded
		n := requests.Add(1)
		if n == 1 {
			close(firstStarted)
			<-releaseFirst
		}
		w.Header().Set("Content-Type", "text/event-stream")
		usage := map[string]any{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
		if n == 1 {
			_, _ = fmt.Fprint(w, sseChunk(map[string]any{"tool_calls": []map[string]any{{
				"index": 0, "id": "call_effort", "type": "function",
				"function": map[string]any{"name": "read", "arguments": ""},
			}}}, "", nil))
			_, _ = fmt.Fprint(w, sseChunk(map[string]any{"tool_calls": []map[string]any{{
				"index": 0, "function": map[string]any{"arguments": `{"path":"t.txt"}`},
			}}}, "", nil))
			_, _ = fmt.Fprint(w, sseChunk(map[string]any{}, "tool_calls", usage))
		} else {
			_, _ = fmt.Fprint(w, sseChunk(map[string]any{"content": "done"}, "", nil))
			_, _ = fmt.Fprint(w, sseChunk(map[string]any{}, "stop", usage))
		}
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	})
	a, runner, _ := setupEffortRPCApp(t, handler)
	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "read the file"})
	waitEffortResponse(d, "p1", 5*time.Second)
	select {
	case <-firstStarted:
	case <-time.After(5 * time.Second):
		t.Fatal("first LLM request did not start")
	}
	d.send(map[string]any{"id": "e1", "type": "set_effort", "effort": "high"})
	effortResponse := waitEffortResponse(d, "e1", 5*time.Second)
	close(releaseFirst)
	d.waitFor("agent_settled", 10*time.Second)
	if effortResponse["type"] != "response" {
		t.Fatalf("set_effort during a running turn failed: %v", effortResponse["error"])
	}
	first := <-bodies
	second := <-bodies
	if first["reasoning_effort"] != "low" {
		t.Errorf("first request reasoning_effort = %v, want low", first["reasoning_effort"])
	}
	if second["reasoning_effort"] != "high" {
		t.Errorf("next request after set_effort reasoning_effort = %v, want high", second["reasoning_effort"])
	}

	d.send(map[string]any{"id": "e2", "type": "set_effort", "effort": ""})
	clearResponse := waitEffortResponse(d, "e2", 5*time.Second)
	if clearResponse["type"] != "response" {
		t.Fatalf("clearing session effort failed: %v", clearResponse["error"])
	}
	state := d.query(t, "state", "get_state", nil)
	if state["effort"] != "low" || state["session_effort"] != "" || state["model_default_effort"] != "low" {
		t.Errorf("state after clearing effort = %v", state)
	}
	d.quit(t)
}

func TestSetModelEffortFallback(t *testing.T) {
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("unexpected LLM request")
	})
	a, runner, _ := setupEffortRPCApp(t, handler)
	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)

	d.send(map[string]any{"id": "e1", "type": "set_effort", "effort": "high"})
	if resp := waitEffortResponse(d, "e1", 5*time.Second); resp["type"] != "response" {
		t.Fatalf("set_effort high failed: %v", resp["error"])
	}
	d.send(map[string]any{"id": "m1", "type": "set_model", "provider": "mock", "model": "restricted"})
	resp := waitEffortResponse(d, "m1", 5*time.Second)
	if resp["type"] != "response" {
		t.Fatalf("set_model restricted failed: %v", resp["error"])
	}
	data, _ := resp["data"].(map[string]any)
	if data["effort"] != "low" || data["effort_fallback"] != true || data["model_default_effort"] != "low" {
		t.Errorf("set_model restricted data = %v", data)
	}
	state := d.query(t, "state1", "get_state", nil)
	if state["session_effort"] != "" || state["effort"] != "low" {
		t.Errorf("state after fallback = %v", state)
	}

	d.send(map[string]any{"id": "m2", "type": "set_model", "provider": "mock", "model": "reasoning", "effort": "high"})
	if resp := waitEffortResponse(d, "m2", 5*time.Second); resp["type"] != "response" {
		t.Fatalf("set_model reasoning failed: %v", resp["error"])
	}
	d.send(map[string]any{"id": "m3", "type": "set_model", "provider": "mock", "model": "legacy"})
	resp = waitEffortResponse(d, "m3", 5*time.Second)
	data, _ = resp["data"].(map[string]any)
	if resp["type"] != "response" || data["effort"] != "" || data["effort_fallback"] != true || data["model_default_effort"] != "" {
		t.Errorf("set_model legacy response = %v", resp)
	}

	d.send(map[string]any{"id": "m4", "type": "set_model", "provider": "mock", "model": "restricted", "effort": "high"})
	if resp := waitEffortResponse(d, "m4", 5*time.Second); resp["type"] == "response" {
		t.Fatal("set_model with an explicitly unsupported effort should fail")
	}
	state = d.query(t, "state2", "get_state", nil)
	if state["model"] != "legacy" {
		t.Errorf("failed set_model changed current model: %v", state["model"])
	}
	d.quit(t)
}

func TestAttachDocumentRPC(t *testing.T) {
	bodies := make(chan map[string]any, 1)
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		bodies <- body
		w.Header().Set("Content-Type", "text/event-stream")
		usage := map[string]any{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
		_, _ = fmt.Fprint(w, sseChunk(map[string]any{"content": "done"}, "", nil))
		_, _ = fmt.Fprint(w, sseChunk(map[string]any{}, "stop", usage))
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	})
	a, runner, root := setupEffortRPCApp(t, handler)
	path := filepath.Join(root, "note.txt")
	if err := os.WriteFile(path, []byte("hello document"), 0o644); err != nil {
		t.Fatal(err)
	}
	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)
	d.send(map[string]any{"id": "a1", "type": "attach_document", "path": path})
	resp := waitEffortResponse(d, "a1", 5*time.Second)
	if resp["type"] != "response" {
		t.Fatalf("attach_document failed: %v", resp["error"])
	}
	data, _ := resp["data"].(map[string]any)
	want := map[string]any{
		"attached": true, "path": path, "name": "note.txt", "media_type": "text/plain",
		"kind": "text", "bytes": float64(len("hello document")), "extraction": "text",
		"extracted_bytes": float64(len("hello document")), "truncated": false,
	}
	if !reflect.DeepEqual(data, want) {
		t.Errorf("attach_document data = %v, want %v", data, want)
	}
	d.send(map[string]any{"id": "l1", "type": "list_pending_documents"})
	resp = waitEffortResponse(d, "l1", 5*time.Second)
	data, _ = resp["data"].(map[string]any)
	documents, _ := data["documents"].([]any)
	if len(documents) != 1 {
		t.Fatalf("list_pending_documents = %v", data)
	}
	row, _ := documents[0].(map[string]any)
	listWant := map[string]any{
		"path": path, "name": "note.txt", "media_type": "text/plain", "kind": "text",
		"bytes": float64(len("hello document")), "extraction": "text",
		"extracted_bytes": float64(len("hello document")), "truncated": false,
	}
	if !reflect.DeepEqual(row, listWant) {
		t.Errorf("list_pending_documents row = %v, want %v", row, listWant)
	}

	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "summarize"})
	waitEffortResponse(d, "p1", 5*time.Second)
	d.waitFor("agent_settled", 10*time.Second)
	body := <-bodies
	messages, _ := body["messages"].([]any)
	expected := fmt.Sprintf("Attached document %q (text/plain, %d bytes):\nhello document", "note.txt", len("hello document"))
	found := false
	for _, value := range messages {
		message, _ := value.(map[string]any)
		if text, ok := message["content"].(string); ok && strings.Contains(text, expected) {
			found = true
		}
		parts, _ := message["content"].([]any)
		for _, value := range parts {
			part, _ := value.(map[string]any)
			if part["text"] == expected {
				found = true
			}
		}
	}
	if !found {
		t.Errorf("upstream request does not contain extracted document text %q: %v", expected, body)
	}
	d.send(map[string]any{"id": "l2", "type": "list_pending_documents"})
	resp = waitEffortResponse(d, "l2", 5*time.Second)
	data, _ = resp["data"].(map[string]any)
	documents, _ = data["documents"].([]any)
	if len(documents) != 0 {
		t.Errorf("pending documents after send = %v, want empty", documents)
	}
	d.quit(t)
}

func TestAttachDocumentRPCMetadata(t *testing.T) {
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("unexpected LLM request")
	})
	a, runner, root := setupEffortRPCApp(t, handler)
	longPath := filepath.Join(root, "long.txt")
	longText := strings.Repeat("a", llm.MaxDocumentTextBytes+100)
	if err := os.WriteFile(longPath, []byte(longText), 0o644); err != nil {
		t.Fatal(err)
	}
	binaryPath := filepath.Join(root, "bad.pdf")
	if err := os.WriteFile(binaryPath, []byte("not a pdf"), 0o644); err != nil {
		t.Fatal(err)
	}
	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)

	d.send(map[string]any{"id": "long", "type": "attach_document", "path": longPath})
	resp := waitEffortResponse(d, "long", 5*time.Second)
	data, _ := resp["data"].(map[string]any)
	if resp["type"] != "response" || data["kind"] != "text" || data["extraction"] != "text" ||
		data["bytes"] != float64(len(longText)) || data["extracted_bytes"] != float64(llm.MaxDocumentTextBytes) || data["truncated"] != true {
		t.Errorf("truncated document response = %v", resp)
	}

	d.send(map[string]any{"id": "binary", "type": "attach_document", "path": binaryPath})
	resp = waitEffortResponse(d, "binary", 5*time.Second)
	data, _ = resp["data"].(map[string]any)
	if resp["type"] != "response" || data["media_type"] != "application/pdf" || data["kind"] != "pdf" ||
		data["extraction"] != "binary" || data["extracted_bytes"] != float64(0) || data["truncated"] != false {
		t.Errorf("binary document response = %v", resp)
	}
	d.quit(t)
}

func TestSetEffortRPCSpecErrorMessages(t *testing.T) {
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		usage := map[string]any{"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
		_, _ = fmt.Fprint(w, sseChunk(map[string]any{"content": "ok"}, "", nil))
		_, _ = fmt.Fprint(w, sseChunk(map[string]any{}, "stop", usage))
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	})
	a, runner, _ := setupEffortRPCApp(t, handler)
	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)

	const wantRequires = `set_effort requires effort (low|medium|high, or "" for model default)`
	for _, tc := range []struct {
		id   string
		body map[string]any
		want string
	}{
		{"missing", map[string]any{"id": "missing", "type": "set_effort"}, wantRequires},
		{"null", map[string]any{"id": "null", "type": "set_effort", "effort": nil}, wantRequires},
		{"invalid", map[string]any{"id": "invalid", "type": "set_effort", "effort": "ultra"}, wantRequires},
	} {
		d.send(tc.body)
		resp := waitEffortResponse(d, tc.id, 5*time.Second)
		if resp["type"] != "error" || resp["error"] != tc.want {
			t.Errorf("set_effort %s response = %v, want error %q", tc.id, resp, tc.want)
		}
	}

	// set_model without effort (Effort == nil) keeps its own preserve/fallback semantics.
	d.send(map[string]any{"id": "m1", "type": "set_model", "provider": "mock", "model": "restricted"})
	if resp := waitEffortResponse(d, "m1", 5*time.Second); resp["type"] != "response" {
		t.Fatalf("set_model without effort failed: %v", resp)
	}
	d.send(map[string]any{"id": "e4", "type": "set_effort", "effort": "high"})
	if resp := waitEffortResponse(d, "e4", 5*time.Second); resp["type"] != "error" ||
		resp["error"] != `model "restricted" does not support effort "high" (available: low)` {
		t.Errorf("unsupported effort error = %v", resp)
	}

	d.send(map[string]any{"id": "m2", "type": "set_model", "provider": "mock", "model": "legacy"})
	if resp := waitEffortResponse(d, "m2", 5*time.Second); resp["type"] != "response" {
		t.Fatalf("set_model legacy failed: %v", resp)
	}
	d.send(map[string]any{"id": "e5", "type": "set_effort", "effort": "high"})
	if resp := waitEffortResponse(d, "e5", 5*time.Second); resp["type"] != "error" ||
		resp["error"] != `model "legacy" does not support effort "high" (available: none)` {
		t.Errorf("non-reasoning effort error = %v", resp)
	}

	// Failed calls never leak session_effort into state.
	state := d.query(t, "effort-spec-state", "get_state", nil)
	if state["session_effort"] != "" {
		t.Fatalf("session_effort after rejected set_effort = %v, want empty", state["session_effort"])
	}
	d.quit(t)
}

func TestSetEffortResetRestoresDefaultNextRequest(t *testing.T) {
	efforts := make(chan any, 8)
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		efforts <- body["reasoning_effort"]
		w.Header().Set("Content-Type", "text/event-stream")
		usage := map[string]any{"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
		_, _ = fmt.Fprint(w, sseChunk(map[string]any{"content": "ok"}, "", nil))
		_, _ = fmt.Fprint(w, sseChunk(map[string]any{}, "stop", usage))
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	})
	a, runner, _ := setupEffortRPCApp(t, handler)
	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)

	nextRequestEffort := func() string {
		t.Helper()
		select {
		case v := <-efforts:
			s, _ := v.(string)
			return s
		case <-time.After(5 * time.Second):
			t.Fatal("timed out waiting for LLM request")
			return ""
		}
	}
	runTurn := func(id, msg string) string {
		t.Helper()
		d.send(map[string]any{"id": id, "type": "prompt", "message": msg})
		resp := waitEffortResponse(d, id, 5*time.Second)
		if resp["type"] != "response" {
			t.Fatalf("prompt %s failed: %v", id, resp)
		}
		return nextRequestEffort()
	}
	setEffort := func(id string, effort string) map[string]any {
		t.Helper()
		d.send(map[string]any{"id": id, "type": "set_effort", "effort": effort})
		resp := waitEffortResponse(d, id, 5*time.Second)
		if resp["type"] != "response" {
			t.Fatalf("set_effort %q failed: %v", effort, resp)
		}
		data, _ := resp["data"].(map[string]any)
		return data
	}

	if got := runTurn("turn-1", "first"); got != "low" {
		t.Fatalf("initial request effort = %q, want model default low", got)
	}
	if data := setEffort("set-high", "high"); data["effort"] != "high" || data["session_effort"] != "high" || data["model_default_effort"] != "low" {
		t.Fatalf("set high response = %v", data)
	}
	if got := runTurn("turn-2", "second"); got != "high" {
		t.Fatalf("request effort after high override = %q, want high", got)
	}
	if data := setEffort("set-empty", ""); data["effort"] != "low" || data["session_effort"] != "" || data["model_default_effort"] != "low" {
		t.Fatalf("clear effort response = %v", data)
	}
	if got := runTurn("turn-3", "third"); got != "low" {
		t.Fatalf("request effort after clearing override = %q, want model default low", got)
	}
	d.quit(t)
}

func TestAttachDocumentRPCSpecErrorsAndBudget(t *testing.T) {
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("unexpected LLM request")
	})
	a, runner, root := setupEffortRPCApp(t, handler)
	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)

	writeFile := func(name string, data []byte) string {
		t.Helper()
		p := filepath.Join(root, name)
		if err := os.WriteFile(p, data, 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	attach := func(id, path string) map[string]any {
		t.Helper()
		d.send(map[string]any{"id": id, "type": "attach_document", "path": path})
		return waitEffortResponse(d, id, 10*time.Second)
	}

	for _, tc := range []struct {
		id   string
		name string
		want string
	}{
		{"ext-exe", "tool.exe", "attach_document does not support .exe"},
		{"ext-zip", "pack.zip", "attach_document does not support .zip"},
		{"ext-png", "pic.png", "attach_document does not support .png"},
	} {
		p := writeFile(tc.name, []byte("x"))
		if resp := attach(tc.id, p); resp["type"] != "error" || resp["error"] != tc.want {
			t.Errorf("attach %s response = %v, want error %q", tc.name, resp, tc.want)
		}
	}

	big := writeFile("huge.txt", []byte("x"))
	if err := os.Truncate(big, 24*1024*1024+1); err != nil {
		t.Fatal(err)
	}
	if resp := attach("oversize", big); resp["type"] != "error" || resp["error"] != "document huge.txt exceeds 24MiB" {
		t.Errorf("oversize response = %v", resp)
	}

	small := writeFile("ok.txt", []byte("small body"))
	for i := 1; i <= llm.MaxDocumentsPerMessage; i++ {
		if resp := attach(fmt.Sprintf("ok-%d", i), small); resp["type"] != "response" {
			t.Fatalf("document %d attach failed: %v", i, resp)
		}
	}
	if resp := attach("over-8", small); resp["type"] != "error" || resp["error"] != "at most 8 documents per message" {
		t.Fatalf("9th document response = %v", resp)
	}
	d.send(map[string]any{"id": "list", "type": "list_pending_documents"})
	resp := waitEffortResponse(d, "list", 5*time.Second)
	data, _ := resp["data"].(map[string]any)
	if docs, _ := data["documents"].([]any); len(docs) != llm.MaxDocumentsPerMessage {
		t.Fatalf("pending documents after failed 9th = %d, want %d", len(docs), llm.MaxDocumentsPerMessage)
	}
	d.quit(t)
}

func TestAttachDocumentRPCContextBudget(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("unexpected LLM request")
	}))
	t.Cleanup(srv.Close)
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("OPENAI_API_KEY", "test")
	root := t.TempDir()
	cfg := fmt.Sprintf(`{"providers":{"mock":{"apiKey":"$OPENAI_API_KEY","baseUrl":%q,"api":"chat","models":[{"id":"wide"},{"id":"tinyctx","contextWindow":190000}]}}}`, srv.URL+"/v1")
	if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	a, err := app.Setup(app.Params{WorkspaceTrust: "trust", Root: root, Mode: "auto", MaxSteps: 10, BackgroundThresholdSeconds: 0, DisableBackground: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = a.Store.Close() })
	runner := &app.Runner{App: a, Print: func(string, ...any) {}}
	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)

	d.send(map[string]any{"id": "model", "type": "set_model", "provider": "mock", "model": "tinyctx"})
	if resp := waitEffortResponse(d, "model", 5*time.Second); resp["type"] != "response" {
		t.Fatalf("set_model tinyctx failed: %v", resp)
	}

	attach := func(id, name string) map[string]any {
		t.Helper()
		p := filepath.Join(root, name)
		if err := os.WriteFile(p, []byte(strings.Repeat("a", 160*1024)), 0o644); err != nil {
			t.Fatal(err)
		}
		d.send(map[string]any{"id": id, "type": "attach_document", "path": p})
		return waitEffortResponse(d, id, 10*time.Second)
	}
	if resp := attach("doc1", "one.txt"); resp["type"] != "response" {
		t.Fatalf("first document failed: %v", resp)
	}
	if resp := attach("doc2", "two.txt"); resp["type"] != "response" {
		t.Fatalf("second document failed: %v", resp)
	}
	resp := attach("doc3", "three.txt")
	msg, _ := resp["error"].(string)
	if resp["type"] != "error" || !strings.Contains(msg, "input budget") {
		t.Fatalf("over-budget document RPC response = %v, want input budget error", resp)
	}
	d.send(map[string]any{"id": "list", "type": "list_pending_documents"})
	lresp := waitEffortResponse(d, "list", 5*time.Second)
	ldata, _ := lresp["data"].(map[string]any)
	docs, _ := ldata["documents"].([]any)
	if len(docs) != 2 {
		t.Fatalf("pending documents after rejected RPC attach = %d, want 2", len(docs))
	}
	d.quit(t)
}
