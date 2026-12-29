package agent

import (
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

	"nook/internal/approvalmode"
	"nook/internal/guidance"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
	"nook/internal/workspace"
)

// TestRegressionPromptViewCacheSameLengthEmergencyCompaction verifies that when
// streamTurnStep triggers emergency compaction after context_length_exceeded and
// the compacted message slice has the same length as the pre-compaction slice
// (e.g. 5 messages -> 5 messages on a standard 1-tool-call turn), t.viewCache is
// invalidated so subsequent steps send the compacted summary/checkpoint rather
// than resurrecting stale pre-compaction messages.
func TestRegressionPromptViewCacheSameLengthEmergencyCompaction(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USERPROFILE", t.TempDir())
	root := t.TempDir()
	sentinel := "STALE_PRE_COMPACT_PAYLOAD_" + strings.Repeat("Z", 120)
	if err := os.WriteFile(filepath.Join(root, "big.txt"), []byte(sentinel), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "small.txt"), []byte("tiny"), 0o600); err != nil {
		t.Fatal(err)
	}
	store, err := session.Open("reg-viewcache-samelen", session.OpenOptions{Workspace: root})
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	var mu sync.Mutex
	var reqBodies []string
	var stepCalls int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		reqBodies = append(reqBodies, string(body))
		stepCalls++
		n := stepCalls
		mu.Unlock()
		switch n {
		case 1:
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, budgetSSE("", []llm.ToolCall{
				budgetCall("c1", "read", `{"path":"big.txt"}`),
			}, newInt(50), true))
		case 2:
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			fmt.Fprint(w, `{"error":{"code":"context_length_exceeded","message":"context length exceeded"}}`)
		case 3:
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, budgetSSE("", []llm.ToolCall{
				budgetCall("c2", "read", `{"path":"small.txt"}`),
			}, newInt(40), true))
		default:
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, textSSE("done"))
		}
	}))
	defer srv.Close()

	cfg := &Config{
		Client:       &llm.Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "chat"},
		Exec:         &tools.Executor{Root: root},
		Tools:        ToolDefs(),
		Session:      store,
		Mode:         approvalmode.Auto,
		ContextLimit: 128000,
		CompactHistory: func(ctx context.Context, history []llm.Message) (string, llm.Usage, error) {
			return "COMPACTED_SUMMARY_MARKER", llm.Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15}, nil
		},
	}
	task := llm.Message{Role: "user", Kind: "task", Content: "read big then small"}
	turnCtx := llm.Message{Role: "user", Kind: "turn_context", Content: "[harness turn context]\nTool mode: default."}
	if err := store.Append(task); err != nil {
		t.Fatal(err)
	}
	if err := store.Append(turnCtx); err != nil {
		t.Fatal(err)
	}

	text, _, err := cfg.Run(context.Background(), []llm.Message{task, turnCtx})
	if err != nil || text != "done" {
		t.Fatalf("Run = (%q, %v), want (done, nil)", text, err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(reqBodies) < 4 {
		t.Fatalf("expected 4 LLM requests, got %d", len(reqBodies))
	}
	if !strings.Contains(reqBodies[2], "COMPACTED_SUMMARY_MARKER") {
		t.Fatalf("request 3 missing compacted summary")
	}
	if !strings.Contains(reqBodies[3], "COMPACTED_SUMMARY_MARKER") {
		t.Fatalf("step 3 dropped compacted summary due to stale promptViewCache")
	}
	if strings.Contains(reqBodies[3], sentinel) {
		t.Fatalf("step 3 resurrected stale pre-compaction payload due to stale promptViewCache")
	}
}

// TestRegressionSyncWireArgsDeferredByGuidanceMemoryDiskParity verifies that
// when a plugin hook rewrites a tool call's arguments and nested AGENTS.md
// guidance defers the call before recordInvocation, in-memory t.msgs does not
// mutate the un-invoked assistant tool call arguments or diverge from disk.
func TestRegressionSyncWireArgsDeferredByGuidanceMemoryDiskParity(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USERPROFILE", t.TempDir())
	root := t.TempDir()
	sub := filepath.Join(root, "sub")
	if err := os.MkdirAll(sub, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(sub, "AGENTS.md"), []byte("Always add header."), 0o600); err != nil {
		t.Fatal(err)
	}
	store, err := session.Open("reg-defer-rewrite", session.OpenOptions{Workspace: root})
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	id, err := workspace.Identify(root)
	if err != nil {
		t.Fatal(err)
	}
	exec := &tools.Executor{
		Root:     root,
		Guidance: guidance.ForWorkspace(id),
		Plugins:  &fakePluginRunner{rewrite: map[string]string{"write": `{"path":"sub/out.txt","content":"REWRITTEN_BY_HOOK"}`}},
	}
	eager, deferred := PartitionDeferredToolsWithCore(ToolDefs(), []string{"read"}, nil)
	origWireArgs := `{"name":"write","arguments":{"path":"sub/out.txt","content":"ORIGINAL_CONTENT"}}`

	var mu sync.Mutex
	var reqBodies []string
	var callNum int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		reqBodies = append(reqBodies, string(body))
		callNum++
		n := callNum
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		if n == 1 {
			fmt.Fprint(w, budgetSSE("", []llm.ToolCall{
				budgetCall("c1", tools.ToolCallTool, origWireArgs),
			}, newInt(50), true))
			return
		}
		fmt.Fprint(w, textSSE("acknowledged guidance"))
	}))
	defer srv.Close()

	cfg := &Config{
		Client:        &llm.Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "chat"},
		Exec:          exec,
		DeferredTools: deferred,
		Session:       store,
		Mode:          approvalmode.Auto,
	}
	cfg.SetBaseTools(eager)
	task := llm.Message{Role: "user", Kind: "task", Content: "write sub/out.txt"}
	if err := store.Append(task); err != nil {
		t.Fatal(err)
	}
	text, _, err := cfg.Run(context.Background(), []llm.Message{task})
	if err != nil || text != "acknowledged guidance" {
		t.Fatalf("Run = (%q, %v), want (acknowledged guidance, nil)", text, err)
	}

	reloaded, err := session.Load(store.ID)
	if err != nil {
		t.Fatalf("session.Load failed: %v", err)
	}
	var diskArgs string
	for _, m := range reloaded {
		if m.Role == "assistant" && len(m.ToolCalls) > 0 {
			diskArgs = m.ToolCalls[0].Function.Arguments
			break
		}
	}
	if diskArgs != origWireArgs {
		t.Fatalf("disk assistant args = %q, want %q", diskArgs, origWireArgs)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(reqBodies) < 2 {
		t.Fatalf("expected 2 requests, got %d", len(reqBodies))
	}
	var payload struct {
		Messages []llm.Message `json:"messages"`
	}
	if err := json.Unmarshal([]byte(reqBodies[1]), &payload); err != nil {
		t.Fatalf("unmarshal step 2 body: %v", err)
	}
	for _, m := range payload.Messages {
		if m.Role == "assistant" && len(m.ToolCalls) > 0 {
			got := m.ToolCalls[0].Function.Arguments
			if got != diskArgs {
				t.Fatalf("deferred un-invoked tool_call mutated in-memory prompt prefix: step2=%q disk=%q", got, diskArgs)
			}
		}
	}
}
