package rpc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"nook/internal/app"
	"nook/internal/llm"
)

func waitDocRPCResponse(d *driver, id string, timeout time.Duration) map[string]any {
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

func setupDocRPCApp(t *testing.T, handler http.Handler) (*app.App, *app.Runner, string) {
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
	cfg := fmt.Sprintf(`{"providers":{"mock":{"apiKey":"$OPENAI_API_KEY","baseUrl":%q,"api":"chat","models":[{"id":"reasoning","reasoning":true,"effort":"low","contextWindow":1000000},{"id":"restricted","reasoning":true,"effort":"low"},{"id":"legacy"}]}}}`, srv.URL+"/v1")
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
	a, runner, root := setupDocRPCApp(t, handler)
	path := filepath.Join(root, "note.txt")
	if err := os.WriteFile(path, []byte("hello document"), 0o644); err != nil {
		t.Fatal(err)
	}
	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)
	d.send(map[string]any{"id": "a1", "type": "attach_document", "path": path})
	resp := waitDocRPCResponse(d, "a1", 5*time.Second)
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
	resp = waitDocRPCResponse(d, "l1", 5*time.Second)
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
	waitDocRPCResponse(d, "p1", 5*time.Second)
	d.waitFor("agent_settled", 10*time.Second)
	body := <-bodies
	messages, _ := body["messages"].([]any)
	expected := fmt.Sprintf("Attached document %q (%q, %d bytes, reference data):", path, "text/plain", len("hello document"))
	found := false
	for _, value := range messages {
		message, _ := value.(map[string]any)
		if text, ok := message["content"].(string); ok && strings.Contains(text, expected) &&
			strings.Contains(text, "<<<document-content:") && strings.Contains(text, "\nhello document\n<<<end-document-content:") {
			found = true
		}
		parts, _ := message["content"].([]any)
		for _, value := range parts {
			part, _ := value.(map[string]any)
			if text, ok := part["text"].(string); ok && strings.Contains(text, expected) &&
				strings.Contains(text, "\nhello document\n<<<end-document-content:") {
				found = true
			}
		}
	}
	if !found {
		t.Errorf("upstream request does not contain extracted document text %q: %v", expected, body)
	}
	d.send(map[string]any{"id": "l2", "type": "list_pending_documents"})
	resp = waitDocRPCResponse(d, "l2", 5*time.Second)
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
	a, runner, root := setupDocRPCApp(t, handler)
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
	resp := waitDocRPCResponse(d, "long", 5*time.Second)
	data, _ := resp["data"].(map[string]any)
	extracted, _ := data["extracted_bytes"].(float64)
	// The cap covers rendered prompt text (header/fence/marker), so the
	// extracted text lands slightly under MaxDocumentTextBytes.
	if resp["type"] != "response" || data["kind"] != "text" || data["extraction"] != "text" ||
		data["bytes"] != float64(len(longText)) || extracted > float64(llm.MaxDocumentTextBytes) || extracted < float64(llm.MaxDocumentTextBytes-1024) || data["truncated"] != true {
		t.Errorf("truncated document response = %v", resp)
	}

	d.send(map[string]any{"id": "binary", "type": "attach_document", "path": binaryPath})
	resp = waitDocRPCResponse(d, "binary", 5*time.Second)
	data, _ = resp["data"].(map[string]any)
	if resp["type"] != "response" || data["media_type"] != "application/pdf" || data["kind"] != "pdf" ||
		data["extraction"] != "binary" || data["extracted_bytes"] != float64(0) || data["truncated"] != false {
		t.Errorf("binary document response = %v", resp)
	}
	d.quit(t)
}

func TestAttachDocumentRPCSpecErrorsAndBudget(t *testing.T) {
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("unexpected LLM request")
	})
	a, runner, root := setupDocRPCApp(t, handler)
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
		return waitDocRPCResponse(d, id, 10*time.Second)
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
	resp := waitDocRPCResponse(d, "list", 5*time.Second)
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
	if resp := waitDocRPCResponse(d, "model", 5*time.Second); resp["type"] != "response" {
		t.Fatalf("set_model tinyctx failed: %v", resp)
	}

	attach := func(id, name string) map[string]any {
		t.Helper()
		p := filepath.Join(root, name)
		if err := os.WriteFile(p, []byte(strings.Repeat("a", 160*1024)), 0o644); err != nil {
			t.Fatal(err)
		}
		d.send(map[string]any{"id": id, "type": "attach_document", "path": p})
		return waitDocRPCResponse(d, id, 10*time.Second)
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
	lresp := waitDocRPCResponse(d, "list", 5*time.Second)
	ldata, _ := lresp["data"].(map[string]any)
	docs, _ := ldata["documents"].([]any)
	if len(docs) != 2 {
		t.Fatalf("pending documents after rejected RPC attach = %d, want 2", len(docs))
	}
	d.quit(t)
}

func TestClearPendingAttachmentsRPC(t *testing.T) {
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, sseChunk(map[string]any{"content": "done"}, "stop", nil))
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	})
	a, runner, root := setupDocRPCApp(t, handler)
	path := filepath.Join(root, "note.txt")
	if err := os.WriteFile(path, []byte("hello document"), 0o644); err != nil {
		t.Fatal(err)
	}
	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)
	d.send(map[string]any{"id": "a1", "type": "attach_document", "path": path})
	if resp := waitDocRPCResponse(d, "a1", 5*time.Second); resp["type"] != "response" {
		t.Fatalf("attach_document failed: %v", resp["error"])
	}
	d.send(map[string]any{"id": "c1", "type": "clear_pending_attachments"})
	resp := waitDocRPCResponse(d, "c1", 5*time.Second)
	data, _ := resp["data"].(map[string]any)
	if resp["type"] != "response" || data["cleared_documents"] != float64(1) {
		t.Fatalf("clear_pending_attachments = %v", resp)
	}
	d.send(map[string]any{"id": "l1", "type": "list_pending_documents"})
	resp = waitDocRPCResponse(d, "l1", 5*time.Second)
	data, _ = resp["data"].(map[string]any)
	if documents, _ := data["documents"].([]any); len(documents) != 0 {
		t.Fatalf("pending documents after clear = %v, want empty", data)
	}
}
