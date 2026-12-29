package rpc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"nook/internal/checkpoint"
	"nook/internal/llm"
)

func TestCompactionRetriesThroughRPC(t *testing.T) {
	for _, automatic := range []bool{true, false} {
		name := "manual"
		if automatic {
			name = "automatic"
		}
		t.Run(name, func(t *testing.T) {
			a, runner, _ := setupTestApp(t, "auto", []fakeStep{{kind: "text", text: "done"}})
			var summaryCalls atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var request struct {
					Messages []llm.Message `json:"messages"`
				}
				if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
					t.Error(err)
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				text := "verification complete"
				isCompaction := len(request.Messages) > 0 &&
					(strings.Contains(request.Messages[0].Content, "compact conversation summaries") ||
						strings.Contains(request.Messages[len(request.Messages)-1].Content, "Context compaction requested."))
				if isCompaction {
					if summaryCalls.Add(1) == 1 {
						w.Header().Set("Retry-After", "1")
						w.WriteHeader(http.StatusForbidden)
						fmt.Fprint(w, "RBAC: access denied")
						return
					}
					text = "verification summary"
				}
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, sseChunk(map[string]any{"content": text}, "stop", map[string]any{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})+"data: [DONE]\n\n")
			}))
			defer srv.Close()
			a.Cfg.Client.BaseURL = srv.URL
			a.Cfg.Client.MaxTokens = 1000
			a.Cfg.ContextLimit = 10000
			if automatic {
				a.Cfg.LastPromptTokens = 8000
			}
			d := startDriver(t, a, runner)
			d.waitFor("ready", 5*time.Second)
			d.send(map[string]any{"id": "prompt", "type": "prompt", "message": "verify the build"})
			d.waitFor("response", 5*time.Second)
			if !automatic {
				d.waitFor("agent_settled", 5*time.Second)
				d.send(map[string]any{"id": "compact", "type": "compact"})
			}
			retry := d.waitFor("step_retry", 5*time.Second)
			if !strings.Contains(fmt.Sprint(retry["text"]), "Compaction failed") {
				t.Fatalf("retry not labelled as compaction: %v", retry)
			}
			d.waitFor("compacted", 5*time.Second)
			if automatic {
				settled := d.waitFor("agent_settled", 5*time.Second)
				if settled["error"] != nil || settled["reason"] != "end_turn" || settled["text"] != "verification complete" {
					t.Fatalf("transient compaction error ended the turn: %v", settled)
				}
			} else {
				d.waitFor("response", 5*time.Second)
			}
			if summaryCalls.Load() != 2 {
				t.Fatalf("summary calls = %d, want failed attempt plus retry", summaryCalls.Load())
			}
			d.quit(t)
		})
	}
}

func TestCheckpointEvictionEmitsRPCNoticeAndAudit(t *testing.T) {
	a, runner, _ := setupTestApp(t, "auto", []fakeStep{{kind: "text", text: "done"}})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, sseChunk(map[string]any{"content": "compact summary"}, "stop", map[string]any{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})+"data: [DONE]\n\n")
	}))
	defer srv.Close()
	a.Cfg.Client.BaseURL = srv.URL
	a.Cfg.Client.MaxTokens = 1000
	a.Cfg.ContextLimit = 500000

	// Seed a valid near-limit checkpoint and one additional failure so manual
	// compact triggers eviction immediately (fast even under -race).
	obsText := "exit status 1\n" + strings.Repeat("err\n", 100)
	obsExcerpt, err := checkpoint.Observe(obsText, 4096)
	if err != nil {
		t.Fatal(err)
	}
	seed := checkpoint.State{
		Version: checkpoint.Version,
		Failures: []checkpoint.Failure{{
			Fingerprint: strings.Repeat("1", 64),
			Source:      "tool:0",
			Tool:        "bash",
			Command:     "fail-0",
			Output:      obsExcerpt,
		}},
	}
	for i := 0; ; i++ {
		next := seed
		next.Artifacts = append(append([]checkpoint.Artifact(nil), seed.Artifacts...), checkpoint.Artifact{
			Kind:   "workspace_path",
			Path:   fmt.Sprintf("dir/file-%04d-%s", i, strings.Repeat("p", 900)),
			Source: fmt.Sprintf("src:%d", i),
		})
		b, encErr := checkpoint.Encode(next)
		if encErr != nil {
			break
		}
		seed = next
		if checkpoint.MaxBytes-len(b) < 960 {
			pad := checkpoint.MaxBytes - len(b) - 80
			if pad > 16 {
				padded := seed
				padded.Artifacts = append(append([]checkpoint.Artifact(nil), seed.Artifacts...), checkpoint.Artifact{
					Kind:   "workspace_path",
					Path:   fmt.Sprintf("dir/pad-%s", strings.Repeat("p", pad)),
					Source: "src:pad",
				})
				if b2, err2 := checkpoint.Encode(padded); err2 == nil && len(b2) <= checkpoint.MaxBytes {
					seed = padded
				}
			}
			break
		}
	}
	seedBytes, err := checkpoint.Encode(seed)
	if err != nil {
		t.Fatal(err)
	}
	cpMsg := llm.Message{Role: "user", Kind: "checkpoint", Content: string(seedBytes)}
	task := llm.Message{Role: "user", Kind: "task", Content: "check failures"}
	assistant := llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "c-1", Type: "function", Function: llm.FunctionCall{Name: "bash", Arguments: `{"command":"fail-1"}`}}}}
	toolMsg := llm.Message{
		Role:        "tool",
		ToolCallID:  "c-1",
		Content:     obsText,
		ToolError:   true,
		Observation: &llm.ToolObservation{Tool: "bash", Fingerprint: strings.Repeat("2", 64), Command: "fail-1", Failure: &obsExcerpt},
	}
	for _, m := range []llm.Message{cpMsg, task, assistant, toolMsg} {
		if err := a.Store.Append(m); err != nil {
			t.Fatal(err)
		}
		a.History = append(a.History, m)
	}

	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)
	d.send(map[string]any{"id": "compact", "type": "compact"})

	notice := d.waitFor("notice", 5*time.Second)
	if !strings.Contains(fmt.Sprint(notice["text"]), "artifacts=") || !strings.Contains(fmt.Sprint(notice["text"]), "evicted/compacted") {
		t.Fatalf("unexpected eviction notice: %v", notice)
	}
	d.waitFor("compacted", 5*time.Second)
	d.waitFor("response", 5*time.Second)
	d.quit(t)

	auditBytes, err := os.ReadFile(a.Store.AuditPath())
	if err != nil || !strings.Contains(string(auditBytes), `"kind":"checkpoint_eviction"`) {
		t.Fatalf("expected checkpoint_eviction audit record, err=%v audit=%q", err, string(auditBytes))
	}
}

func TestCompactedEventManual(t *testing.T) {
	d, _, _, _ := startTestDriver(t, "auto", []fakeStep{{kind: "text", text: "hello world"}})
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "Say hello"})
	d.waitFor("response", 5*time.Second)
	d.waitFor("agent_settled", 5*time.Second)

	d.send(map[string]any{"id": "c1", "type": "compact"})
	ev := d.waitFor("compacted", 5*time.Second)
	if ev["messages"] != float64(4) {
		t.Fatalf("compacted messages = %v, want 4 (task, summary, user_hard_rules, checkpoint)", ev["messages"])
	}
	if ev["summary_tokens"] != float64(10) { // summary (5) + gap audit (5)
		t.Fatalf("compacted summary_tokens = %v, want 10 (summary + gap audit)", ev["summary_tokens"])
	}
	if ev["compact_mode"] != "summary_fork" && ev["compact_mode"] != "summary_flat" {
		t.Fatalf("compacted compact_mode = %v, want summary_fork or summary_flat", ev["compact_mode"])
	}
	if before, _ := ev["before_tokens"].(float64); before <= 0 {
		t.Fatalf("compacted before_tokens = %v, want > 0", ev["before_tokens"])
	}
	if after, _ := ev["after_tokens"].(float64); after <= 0 {
		t.Fatalf("compacted after_tokens = %v, want > 0", ev["after_tokens"])
	}
	resp := d.waitFor("response", 5*time.Second)
	if resp["id"] != "c1" || resp["type"] != "response" {
		t.Fatalf("compact response = %v", resp)
	}
	data := d.query(t, "h1", "history", nil)
	msgs, _ := data["messages"].([]any)
	if len(msgs) != 4 {
		t.Fatalf("post-compact history = %d messages, want 4 (including <user-hard-rules>)", len(msgs))
	}
	only, _ := msgs[1].(map[string]any)
	if only["role"] != "user" || !strings.Contains(fmt.Sprintf("%v", only["content"]), "Previous conversation summary:") {
		t.Fatalf("post-compact message = %v", only)
	}
	d.quit(t)
}

func TestCompactedEventAuto(t *testing.T) {
	tinyWindow := func(root string) {
		path := filepath.Join(root, ".nook.json")
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var cfg map[string]any
		if err := json.Unmarshal(raw, &cfg); err != nil {
			t.Fatal(err)
		}
		mock := cfg["providers"].(map[string]any)["mock"].(map[string]any)
		models := mock["models"].([]any)
		models[0].(map[string]any)["contextWindow"] = 10000
		models[0].(map[string]any)["maxTokens"] = 1000
		mock["models"] = models
		out, err := json.Marshal(cfg)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, out, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	a, runner, _ := setupTestApp(t, "auto", []fakeStep{{kind: "text", text: "hello world"}}, tinyWindow)
	a.Cfg.LastPromptTokens = 8000
	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "Say hello"})
	d.waitFor("response", 5*time.Second)
	ev := d.waitFor("compacted", 5*time.Second)
	if ev["messages"] != float64(5) || ev["summary_tokens"] != float64(10) {
		t.Fatalf("compacted = %v, want messages 5 (incl. user_hard_rules) summary_tokens 10 (summary + gap audit)", ev)
	}
	d.waitFor("agent_settled", 5*time.Second)
	d.quit(t)
}
