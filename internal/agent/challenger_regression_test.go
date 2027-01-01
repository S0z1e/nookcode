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
		switch n {
		case 1:
			// write is deferred (only read is eager), so load it via
			// tool_search first; without this the gate rejects the
			// tool_call before guidance is ever consulted and the
			// regression below passes vacuously.
			fmt.Fprint(w, budgetSSE("", []llm.ToolCall{
				budgetCall("c_search", tools.ToolSearchTool, `{"query":"write"}`),
			}, newInt(50), true))
		case 2:
			fmt.Fprint(w, budgetSSE("", []llm.ToolCall{
				budgetCall("c1", tools.ToolCallTool, origWireArgs),
			}, newInt(50), true))
		default:
			fmt.Fprint(w, textSSE("acknowledged guidance"))
		}
	}))
	defer srv.Close()

	cfg := &Config{
		Client:        &llm.Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "chat"},
		Exec:          exec,
		Tools:         eager,
		DeferredTools: deferred,
		Session:       store,
		Mode:          approvalmode.Auto,
	}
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
	// Prove the write actually reached guidance deferral (not the
	// tool_search gate): a guidance_deferred result for c1, the nested
	// guidance delivered, and the file never written.
	var diskArgs string
	var guidanceDeferred, guidanceDelivered bool
	for _, m := range reloaded {
		if m.Role == "assistant" {
			for _, tc := range m.ToolCalls {
				if tc.ID == "c1" {
					diskArgs = tc.Function.Arguments
				}
			}
		}
		if m.Kind == guidanceDeferredKind && m.ToolCallID == "c1" &&
			strings.Contains(m.Content, "reconsider this operation after reviewing the updated project guidance") {
			guidanceDeferred = true
		}
		if strings.Contains(m.Content, "Always add header.") {
			guidanceDelivered = true
		}
		if strings.Contains(m.Content, "has not been loaded via tool_search") {
			t.Fatalf("tool_call was gate-rejected instead of guidance-deferred: %q", m.Content)
		}
	}
	if !guidanceDeferred {
		t.Fatal("no guidance_deferred result for c1; guidance deferral never happened")
	}
	if !guidanceDelivered {
		t.Fatal("nested AGENTS.md guidance was not delivered")
	}
	if _, err := os.Stat(filepath.Join(sub, "out.txt")); !os.IsNotExist(err) {
		t.Fatalf("deferred write executed anyway: stat err = %v", err)
	}
	if diskArgs != origWireArgs {
		t.Fatalf("disk assistant args = %q, want %q", diskArgs, origWireArgs)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(reqBodies) < 3 {
		t.Fatalf("expected 3 requests, got %d", len(reqBodies))
	}
	var payload struct {
		Messages []llm.Message `json:"messages"`
	}
	if err := json.Unmarshal([]byte(reqBodies[2]), &payload); err != nil {
		t.Fatalf("unmarshal step 3 body: %v", err)
	}
	for _, m := range payload.Messages {
		if m.Role == "assistant" {
			for _, tc := range m.ToolCalls {
				if tc.ID == "c1" && tc.Function.Arguments != diskArgs {
					t.Fatalf("deferred un-invoked tool_call mutated in-memory prompt prefix: step3=%q disk=%q", tc.Function.Arguments, diskArgs)
				}
			}
		}
	}
}
