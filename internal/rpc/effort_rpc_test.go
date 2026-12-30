package rpc

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"nook/internal/app"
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
