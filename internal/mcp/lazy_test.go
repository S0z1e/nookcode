package mcp_test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"nook/internal/mcp"
)

// newCountingHTTPMCPServer creates a test Streamable HTTP MCP server that counts
// initialize, tools/list, and tools/call requests, and optionally blocks tool
// execution on a channel for in-flight testing.
func newCountingHTTPMCPServer(t *testing.T, toolName string, callGate chan struct{}, callStarted chan struct{}) (srv *httptest.Server, initCount, listCount, callCount *atomic.Int32) {
	t.Helper()
	initCount = &atomic.Int32{}
	listCount = &atomic.Int32{}
	callCount = &atomic.Int32{}

	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			ID     json.RawMessage `json:"id"`
			Method string          `json:"method"`
			Params json.RawMessage `json:"params"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if len(req.ID) == 0 || string(req.ID) == "null" {
			w.WriteHeader(http.StatusAccepted)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		enc := json.NewEncoder(w)
		switch req.Method {
		case "initialize":
			initCount.Add(1)
			_ = enc.Encode(map[string]any{
				"jsonrpc": "2.0",
				"id":      req.ID,
				"result": map[string]any{
					"protocolVersion": mcp.ProtocolVersion,
					"serverInfo":      map[string]any{"name": "mock-http", "version": "1.0"},
					"capabilities":    map[string]any{"tools": map[string]any{}},
				},
			})
		case "tools/list":
			listCount.Add(1)
			_ = enc.Encode(map[string]any{
				"jsonrpc": "2.0",
				"id":      req.ID,
				"result": map[string]any{
					"tools": []map[string]any{{
						"name":        toolName,
						"description": "Test tool " + toolName,
						"inputSchema": map[string]any{
							"type":       "object",
							"properties": map[string]any{"msg": map[string]any{"type": "string"}},
						},
					}},
				},
			})
		case "tools/call":
			callCount.Add(1)
			if callStarted != nil {
				select {
				case callStarted <- struct{}{}:
				default:
				}
			}
			if callGate != nil {
				<-callGate
			}
			_ = enc.Encode(map[string]any{
				"jsonrpc": "2.0",
				"id":      req.ID,
				"result": map[string]any{
					"content": []map[string]any{{"type": "text", "text": "ok:" + toolName}},
				},
			})
		}
	}))
	t.Cleanup(srv.Close)
	return srv, initCount, listCount, callCount
}

func TestLazyMountCacheHitAndOnDemandCall(t *testing.T) {
	ctx := context.Background()
	statePath := filepath.Join(t.TempDir(), "mcp-state.json")
	srv, initCount, listCount, callCount := newCountingHTTPMCPServer(t, "ping", nil, nil)
	cfgs := map[string]mcp.ServerConfig{
		"demo": {URL: srv.URL},
	}

	// First run: cache miss -> connects eagerly and populates cache.
	mgr1 := mcp.ConnectWithOptions(ctx, cfgs, t.TempDir(), mcp.Options{
		LazyMount: true,
		StatePath: statePath,
	})
	defer mgr1.Close()
	if errs := mgr1.Errors(); len(errs) != 0 {
		t.Fatalf("unexpected errors on first connect: %v", errs)
	}
	if initCount.Load() != 1 || listCount.Load() != 1 {
		t.Fatalf("first run: init=%d list=%d, want 1, 1", initCount.Load(), listCount.Load())
	}
	if !mgr1.Has("mcp__demo__ping") {
		t.Fatal("expected mcp__demo__ping to be registered")
	}
	_ = mgr1.Close()

	// Second run: cache hit -> does NOT connect at startup, but tools are registered.
	mgr2 := mcp.ConnectWithOptions(ctx, cfgs, t.TempDir(), mcp.Options{
		LazyMount: true,
		StatePath: statePath,
	})
	defer mgr2.Close()
	if initCount.Load() != 1 {
		t.Fatalf("second run startup connected unexpectedly: init=%d, want 1", initCount.Load())
	}
	if mgr2.Mounted("demo") {
		t.Fatal("expected demo not to be mounted on cache hit")
	}
	if !mgr2.Has("mcp__demo__ping") {
		t.Fatal("expected cached tool mcp__demo__ping to be registered")
	}

	// Calling the cached tool mounts the server on demand and succeeds.
	out, err := mgr2.Call(ctx, "mcp__demo__ping", `{"msg":"hi"}`)
	if err != nil {
		t.Fatalf("on-demand Call failed: %v", err)
	}
	if out != "ok:ping" {
		t.Fatalf("Call output = %q, want %q", out, "ok:ping")
	}
	if !mgr2.Mounted("demo") {
		t.Fatal("expected demo to be mounted after Call")
	}
	if initCount.Load() != 2 || listCount.Load() != 2 || callCount.Load() != 1 {
		t.Fatalf("after on-demand call: init=%d list=%d call=%d, want 2, 2, 1",
			initCount.Load(), listCount.Load(), callCount.Load())
	}
}

func TestCacheInvalidationAndMultiWorkspaceSafety(t *testing.T) {
	ctx := context.Background()
	statePath := filepath.Join(t.TempDir(), "mcp-state.json")
	srvA, initA, _, _ := newCountingHTTPMCPServer(t, "tool_a", nil, nil)
	srvB, initB, _, _ := newCountingHTTPMCPServer(t, "tool_b", nil, nil)

	// Workspace 1 caches server "shared" pointing to srvA and "only_a".
	cfgWS1 := map[string]mcp.ServerConfig{
		"shared": {URL: srvA.URL},
		"only_a": {URL: srvA.URL},
	}
	m1 := mcp.ConnectWithOptions(ctx, cfgWS1, t.TempDir(), mcp.Options{LazyMount: true, StatePath: statePath})
	_ = m1.Close()
	if initA.Load() != 2 {
		t.Fatalf("ws1 initA=%d, want 2", initA.Load())
	}

	// Workspace 2 has "shared" pointing to srvB (config changed!) and does NOT have "only_a".
	cfgWS2 := map[string]mcp.ServerConfig{
		"shared": {URL: srvB.URL},
	}
	m2 := mcp.ConnectWithOptions(ctx, cfgWS2, t.TempDir(), mcp.Options{LazyMount: true, StatePath: statePath})
	_ = m2.Close()
	if initB.Load() != 1 {
		t.Fatalf("ws2 initB=%d, want 1 (config change should miss cache)", initB.Load())
	}

	// Re-opening Workspace 1 must still hit cache for BOTH "shared" and "only_a"!
	m3 := mcp.ConnectWithOptions(ctx, cfgWS1, t.TempDir(), mcp.Options{LazyMount: true, StatePath: statePath})
	defer m3.Close()
	if initA.Load() != 2 {
		t.Fatalf("ws1 reopen connected unexpectedly: initA=%d, want 2 (other workspace must not evict)", initA.Load())
	}
	if !m3.Has("mcp__shared__tool_a") || !m3.Has("mcp__only_a__tool_a") {
		t.Fatal("expected ws1 cached tools to remain intact")
	}
}

func TestCorruptCacheFallsBackCleanly(t *testing.T) {
	ctx := context.Background()
	statePath := filepath.Join(t.TempDir(), "mcp-state.json")
	if err := os.WriteFile(statePath, []byte("{corrupt json!!!"), 0o600); err != nil {
		t.Fatal(err)
	}
	srv, initCount, _, _ := newCountingHTTPMCPServer(t, "recover", nil, nil)
	mgr := mcp.ConnectWithOptions(ctx, map[string]mcp.ServerConfig{
		"demo": {URL: srv.URL},
	}, t.TempDir(), mcp.Options{
		LazyMount: true,
		StatePath: statePath,
	})
	defer mgr.Close()
	if errs := mgr.Errors(); len(errs) != 0 {
		t.Fatalf("unexpected errors on corrupt cache fallback: %v", errs)
	}
	if initCount.Load() != 1 {
		t.Fatalf("expected fallback connect, init=%d", initCount.Load())
	}
	if !mgr.Has("mcp__demo__recover") {
		t.Fatal("expected tool to be registered after fallback")
	}
}

func TestEnvVarStatePathOverride(t *testing.T) {
	ctx := context.Background()
	statePath := filepath.Join(t.TempDir(), "env-state.json")
	t.Setenv("NOOK_MCP_STATE", statePath)
	srv, _, _, _ := newCountingHTTPMCPServer(t, "envtool", nil, nil)

	mgr := mcp.ConnectWithOptions(ctx, map[string]mcp.ServerConfig{
		"demo": {URL: srv.URL},
	}, t.TempDir(), mcp.Options{LazyMount: true})
	_ = mgr.Close()

	if _, err := os.Stat(statePath); err != nil {
		t.Fatalf("expected NOOK_MCP_STATE file to be created at %s: %v", statePath, err)
	}
}

func TestIdleUnloadKeepAndRemount(t *testing.T) {
	ctx := context.Background()
	statePath := filepath.Join(t.TempDir(), "mcp-state.json")
	srvIdle, initIdle, _, _ := newCountingHTTPMCPServer(t, "idle_tool", nil, nil)
	srvKeep, initKeep, _, _ := newCountingHTTPMCPServer(t, "keep_tool", nil, nil)

	mgr := mcp.ConnectWithOptions(ctx, map[string]mcp.ServerConfig{
		"ephemeral": {URL: srvIdle.URL},
		"pinned":    {URL: srvKeep.URL, Keep: true},
	}, t.TempDir(), mcp.Options{
		LazyMount:   true,
		IdleTimeout: 60 * time.Millisecond,
		IdleTick:    15 * time.Millisecond,
		StatePath:   statePath,
	})
	defer mgr.Close()

	if !mgr.Mounted("ephemeral") || !mgr.Mounted("pinned") {
		t.Fatal("expected both servers mounted on initial cache miss")
	}

	// Wait for idle unload of ephemeral server.
	deadline := time.Now().Add(1 * time.Second)
	for mgr.Mounted("ephemeral") && time.Now().Before(deadline) {
		time.Sleep(15 * time.Millisecond)
	}
	if mgr.Mounted("ephemeral") {
		t.Fatal("expected ephemeral server to unload after idle timeout")
	}
	if !mgr.Mounted("pinned") {
		t.Fatal("expected keep:true server to remain mounted")
	}
	if !mgr.Has("mcp__ephemeral__idle_tool") {
		t.Fatal("expected unloaded server's tools to remain registered")
	}

	// Calling the unloaded server's tool remounts it cleanly.
	out, err := mgr.Call(ctx, "mcp__ephemeral__idle_tool", `{}`)
	if err != nil {
		t.Fatalf("remount Call failed: %v", err)
	}
	if out != "ok:idle_tool" {
		t.Fatalf("Call output = %q, want ok:idle_tool", out)
	}
	if initIdle.Load() != 2 {
		t.Fatalf("expected ephemeral server to reconnect once, init=%d", initIdle.Load())
	}
	if initKeep.Load() != 1 {
		t.Fatalf("expected pinned server to stay connected without reconnecting, init=%d", initKeep.Load())
	}
}

func TestIdleTimeoutZeroNeverUnloads(t *testing.T) {
	ctx := context.Background()
	srv, _, _, _ := newCountingHTTPMCPServer(t, "stay", nil, nil)
	mgr := mcp.ConnectWithOptions(ctx, map[string]mcp.ServerConfig{
		"demo": {URL: srv.URL},
	}, t.TempDir(), mcp.Options{
		LazyMount:   false,
		IdleTimeout: 0,
	})
	defer mgr.Close()

	time.Sleep(60 * time.Millisecond)
	if !mgr.Mounted("demo") {
		t.Fatal("expected IdleTimeout=0 to never unload client")
	}
}

func TestInFlightProtectionPreventsMidFlightUnload(t *testing.T) {
	ctx := context.Background()
	callGate := make(chan struct{})
	callStarted := make(chan struct{}, 1)
	srv, _, _, _ := newCountingHTTPMCPServer(t, "slow", callGate, callStarted)

	mgr := mcp.ConnectWithOptions(ctx, map[string]mcp.ServerConfig{
		"slowsrv": {URL: srv.URL},
	}, t.TempDir(), mcp.Options{
		LazyMount:   false,
		IdleTimeout: 50 * time.Millisecond,
		IdleTick:    15 * time.Millisecond,
	})
	defer mgr.Close()

	done := make(chan error, 1)
	go func() {
		_, err := mgr.Call(ctx, "mcp__slowsrv__slow", `{}`)
		done <- err
	}()

	<-callStarted
	// Wait longer than IdleTimeout while the call is in flight.
	time.Sleep(120 * time.Millisecond)
	if !mgr.Mounted("slowsrv") {
		t.Fatal("server was unloaded while a tool call was in flight")
	}

	// Release the in-flight call; endCall must refresh lastUsed so it is not
	// unloaded immediately on the next tick.
	close(callGate)
	if err := <-done; err != nil {
		t.Fatalf("in-flight Call failed: %v", err)
	}
	if !mgr.Mounted("slowsrv") {
		t.Fatal("server should still be mounted immediately after call completion")
	}

	// After IdleTimeout elapses post-completion, it should unload.
	deadline := time.Now().Add(1 * time.Second)
	for mgr.Mounted("slowsrv") && time.Now().Before(deadline) {
		time.Sleep(15 * time.Millisecond)
	}
	if mgr.Mounted("slowsrv") {
		t.Fatal("expected server to unload after idle timeout post-call")
	}
}

func TestConcurrentLazyMountSingleflight(t *testing.T) {
	ctx := context.Background()
	statePath := filepath.Join(t.TempDir(), "mcp-state.json")
	srv, initCount, listCount, callCount := newCountingHTTPMCPServer(t, "burst", nil, nil)
	cfgs := map[string]mcp.ServerConfig{
		"demo": {URL: srv.URL},
	}

	// Populate cache on run 1.
	m1 := mcp.ConnectWithOptions(ctx, cfgs, t.TempDir(), mcp.Options{LazyMount: true, StatePath: statePath})
	_ = m1.Close()

	// Run 2 hits cache and mounts on demand; 6 concurrent calls must share one mount.
	m2 := mcp.ConnectWithOptions(ctx, cfgs, t.TempDir(), mcp.Options{LazyMount: true, StatePath: statePath})
	defer m2.Close()

	const workers = 6
	start := make(chan struct{})
	errs := make(chan error, workers)
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			out, err := m2.Call(ctx, "mcp__demo__burst", `{}`)
			if err != nil {
				errs <- err
				return
			}
			if out != "ok:burst" {
				errs <- context.DeadlineExceeded
			}
		}()
	}
	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent Call failed: %v", err)
	}
	if initCount.Load() != 2 || listCount.Load() != 2 || callCount.Load() != workers {
		t.Fatalf("singleflight mount: init=%d list=%d call=%d, want 2, 2, %d",
			initCount.Load(), listCount.Load(), callCount.Load(), workers)
	}
}
