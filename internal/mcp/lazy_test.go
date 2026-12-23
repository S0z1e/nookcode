package mcp_test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"nook/internal/mcp"
)

// mockMCP is a minimal Streamable HTTP MCP server that counts lifecycle
// requests, so tests can observe whether the manager connected.
type mockMCP struct {
	srv *httptest.Server

	mu         sync.Mutex
	initialize int
	listTools  int
	callTool   int
}

func newMockMCP(t *testing.T) *mockMCP {
	t.Helper()
	m := &mockMCP{}
	m.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodDelete {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		var req struct {
			ID     json.RawMessage `json:"id"`
			Method string          `json:"method"`
			Params json.RawMessage `json:"params"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		if req.Method == "notifications/initialized" {
			w.WriteHeader(http.StatusAccepted)
			return
		}
		m.mu.Lock()
		defer m.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		switch req.Method {
		case "initialize":
			m.initialize++
			_ = json.NewEncoder(w).Encode(map[string]any{
				"jsonrpc": "2.0", "id": req.ID,
				"result": map[string]any{
					"protocolVersion": mcp.ProtocolVersion,
					"capabilities":    map[string]any{"tools": map[string]any{}},
				},
			})
		case "tools/list":
			m.listTools++
			_ = json.NewEncoder(w).Encode(map[string]any{
				"jsonrpc": "2.0", "id": req.ID,
				"result": map[string]any{"tools": []map[string]any{{
					"name":        "sum",
					"description": "Add a and b",
					"inputSchema": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"a": map[string]any{"type": "number"},
							"b": map[string]any{"type": "number"},
						},
					},
				}}},
			})
		case "tools/call":
			m.callTool++
			var p struct {
				Name      string             `json:"name"`
				Arguments map[string]float64 `json:"arguments"`
			}
			_ = json.Unmarshal(req.Params, &p)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"jsonrpc": "2.0", "id": req.ID,
				"result": map[string]any{"content": []map[string]any{
					{"type": "text", "text": "3"},
				}},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(m.srv.Close)
	return m
}

func (m *mockMCP) counts() (initialize, listTools, callTool int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.initialize, m.listTools, m.callTool
}

func hasTool(mgr *mcp.Manager, name string) bool {
	for _, def := range mgr.ToolDefs() {
		if def.Function.Name == name {
			return true
		}
	}
	return false
}

const toolName = "mcp__mock__sum"

func TestLazyMCPMountsOnDemandAndCachesCatalog(t *testing.T) {
	ctx := context.Background()
	server := newMockMCP(t)
	statePath := filepath.Join(t.TempDir(), "mcp-state.json")
	cfg := map[string]mcp.ServerConfig{"mock": {URL: server.srv.URL}}

	first := mcp.ConnectLazy(ctx, cfg, t.TempDir(), statePath, 0)
	if !hasTool(first, toolName) {
		t.Fatalf("tool not registered on first run: %+v", first.ToolDefs())
	}
	if init, _, _ := server.counts(); init != 1 {
		t.Fatalf("first run initialize = %d, want 1", init)
	}
	if err := first.Close(); err != nil {
		t.Fatal(err)
	}

	second := mcp.ConnectLazy(ctx, cfg, t.TempDir(), statePath, 0)
	defer func() { _ = second.Close() }()
	if init, _, _ := server.counts(); init != 1 {
		t.Fatalf("cached server was connected again: initialize = %d", init)
	}
	if !hasTool(second, toolName) {
		t.Fatal("cached tool catalog was not registered")
	}

	out, err := second.Call(ctx, toolName, `{"a":1,"b":2}`)
	if err != nil {
		t.Fatalf("Call: %v", err)
	}
	if out != "3" {
		t.Fatalf("Call = %q", out)
	}
	if init, _, calls := server.counts(); init != 2 || calls != 1 {
		t.Fatalf("lazy mount counts: initialize=%d calls=%d, want 2/1", init, calls)
	}
}

func TestLazyMCPIdleUnloadKeepsCatalogButKeepStaysMounted(t *testing.T) {
	ctx := context.Background()
	server := newMockMCP(t)
	statePath := filepath.Join(t.TempDir(), "mcp-state.json")

	auto := mcp.ConnectLazy(ctx, map[string]mcp.ServerConfig{"mock": {URL: server.srv.URL}},
		t.TempDir(), statePath, 100*time.Millisecond)
	// The HTTP client does not expose a close hook, so give the 100ms idle
	// timeout and its 50ms tick a wide margin and prove the unload by the
	// remount below.
	time.Sleep(500 * time.Millisecond)
	if !hasTool(auto, toolName) {
		t.Fatal("unloaded server lost its cached tools")
	}
	if _, err := auto.Call(ctx, toolName, `{"a":1,"b":2}`); err != nil {
		t.Fatalf("Call after unload: %v", err)
	}
	if init, _, _ := server.counts(); init != 2 {
		t.Fatalf("idle server was not remounted: initialize = %d, want 2", init)
	}
	_ = auto.Close()

	keepState := filepath.Join(t.TempDir(), "mcp-state.json")
	keep := mcp.ConnectLazy(ctx, map[string]mcp.ServerConfig{"mock": {URL: server.srv.URL, Keep: true}},
		t.TempDir(), keepState, 100*time.Millisecond)
	defer func() { _ = keep.Close() }()
	time.Sleep(500 * time.Millisecond)
	if _, err := keep.Call(ctx, toolName, `{"a":1,"b":2}`); err != nil {
		t.Fatalf("Call on keep server: %v", err)
	}
	if init, _, _ := server.counts(); init != 3 {
		t.Fatalf("keep server was unloaded and remounted: initialize = %d, want 3", init)
	}
}

func TestLazyMCPConfigChangeInvalidatesCatalog(t *testing.T) {
	ctx := context.Background()
	first := newMockMCP(t)
	second := newMockMCP(t)
	statePath := filepath.Join(t.TempDir(), "mcp-state.json")

	mgr := mcp.ConnectLazy(ctx, map[string]mcp.ServerConfig{"mock": {URL: first.srv.URL}},
		t.TempDir(), statePath, 0)
	_ = mgr.Close()

	mgr2 := mcp.ConnectLazy(ctx, map[string]mcp.ServerConfig{"mock": {URL: second.srv.URL}},
		t.TempDir(), statePath, 0)
	defer func() { _ = mgr2.Close() }()
	if init, _, _ := second.counts(); init != 1 {
		t.Fatalf("changed config did not reconnect: initialize = %d", init)
	}
}

func TestLazyMCPToleratesCorruptStateAndDisabledServers(t *testing.T) {
	ctx := context.Background()
	statePath := filepath.Join(t.TempDir(), "mcp-state.json")
	if err := os.WriteFile(statePath, []byte("{not json"), 0o600); err != nil {
		t.Fatal(err)
	}
	server := newMockMCP(t)
	mgr := mcp.ConnectLazy(ctx, map[string]mcp.ServerConfig{
		"mock":     {URL: server.srv.URL},
		"disabled": {URL: server.srv.URL, Disabled: true},
	}, t.TempDir(), statePath, 0)
	defer func() { _ = mgr.Close() }()
	if !hasTool(mgr, toolName) {
		t.Fatal("corrupt catalog prevented connecting")
	}
	if init, _, _ := server.counts(); init != 1 {
		t.Fatalf("initialize = %d, want only the enabled server", init)
	}
	// The corrupt file is replaced by a valid catalog.
	data, err := os.ReadFile(statePath)
	if err != nil {
		t.Fatal(err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("catalog was not rewritten: %v (%q)", err, data)
	}
}

func TestLazyMCPFallsBackToCachedToolsWhenConnectFails(t *testing.T) {
	ctx := context.Background()
	server := newMockMCP(t)
	statePath := filepath.Join(t.TempDir(), "mcp-state.json")
	first := mcp.ConnectLazy(ctx, map[string]mcp.ServerConfig{"mock": {URL: server.srv.URL}},
		t.TempDir(), statePath, 0)
	_ = first.Close()

	// Same server name, changed config that cannot connect: the stale cache
	// must still expose the tools instead of making them vanish.
	broken := mcp.ConnectLazy(ctx, map[string]mcp.ServerConfig{"mock": {URL: "http://127.0.0.1:1/mcp"}},
		t.TempDir(), statePath, 0)
	defer func() { _ = broken.Close() }()
	if !hasTool(broken, toolName) {
		t.Fatal("cached tools disappeared when the changed server failed to connect")
	}
	if len(broken.Errors()) == 0 {
		t.Fatal("the connection failure was not reported")
	}
}
