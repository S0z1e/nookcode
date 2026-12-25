package lsp_test

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"nook/internal/lsp"
	"nook/internal/tools"
)

// TestHelperMockLSPServer acts as a real stdio LSP server when invoked with
// NOOK_MOCK_LSP_SERVER=1 by the end-to-end test below.
func TestHelperMockLSPServer(t *testing.T) {
	if os.Getenv("NOOK_MOCK_LSP_SERVER") != "1" {
		return
	}
	r := bufio.NewReader(os.Stdin)
	write := func(v any) {
		b, _ := json.Marshal(v)
		fmt.Fprintf(os.Stdout, "Content-Length: %d\r\n\r\n%s", len(b), b)
	}
	for {
		contentLen := -1
		for {
			line, err := r.ReadString('\n')
			if err != nil {
				os.Exit(0)
			}
			line = strings.TrimRight(line, "\r\n")
			if line == "" {
				break
			}
			if k, v, ok := strings.Cut(line, ":"); ok && strings.EqualFold(strings.TrimSpace(k), "Content-Length") {
				contentLen, _ = strconv.Atoi(strings.TrimSpace(v))
			}
		}
		if contentLen <= 0 {
			continue
		}
		buf := make([]byte, contentLen)
		if _, err := io.ReadFull(r, buf); err != nil {
			os.Exit(0)
		}
		var req struct {
			ID     json.RawMessage `json:"id"`
			Method string          `json:"method"`
			Params json.RawMessage `json:"params"`
		}
		if err := json.Unmarshal(buf, &req); err != nil {
			continue
		}
		switch req.Method {
		case "initialize":
			write(map[string]any{
				"jsonrpc": "2.0",
				"id":      req.ID,
				"result":  map[string]any{"capabilities": map[string]any{"hoverProvider": true, "definitionProvider": true, "referencesProvider": true}},
			})
		case "textDocument/didOpen":
			var p struct {
				TextDocument struct {
					URI  string `json:"uri"`
					Text string `json:"text"`
				} `json:"textDocument"`
			}
			_ = json.Unmarshal(req.Params, &p)
			var diags []lsp.Diagnostic
			if strings.Contains(p.TextDocument.Text, "BROKEN") {
				diags = append(diags, lsp.Diagnostic{
					Range:    lsp.Range{Start: lsp.Position{Line: 1, Character: 4}, End: lsp.Position{Line: 1, Character: 10}},
					Severity: 1,
					Source:   "mocklsp",
					Message:  "undefined: BROKEN",
				})
			}
			write(map[string]any{
				"jsonrpc": "2.0",
				"method":  "textDocument/publishDiagnostics",
				"params": map[string]any{
					"uri":         p.TextDocument.URI,
					"diagnostics": diags,
				},
			})
		case "textDocument/definition":
			var p struct {
				TextDocument struct {
					URI string `json:"uri"`
				} `json:"textDocument"`
			}
			_ = json.Unmarshal(req.Params, &p)
			write(map[string]any{
				"jsonrpc": "2.0",
				"id":      req.ID,
				"result": []lsp.Location{
					{URI: p.TextDocument.URI, Range: lsp.Range{Start: lsp.Position{Line: 0, Character: 5}}},
				},
			})
		case "textDocument/references":
			var p struct {
				TextDocument struct {
					URI string `json:"uri"`
				} `json:"textDocument"`
			}
			_ = json.Unmarshal(req.Params, &p)
			write(map[string]any{
				"jsonrpc": "2.0",
				"id":      req.ID,
				"result": []lsp.Location{
					{URI: p.TextDocument.URI, Range: lsp.Range{Start: lsp.Position{Line: 0, Character: 5}}},
					{URI: p.TextDocument.URI, Range: lsp.Range{Start: lsp.Position{Line: 2, Character: 1}}},
				},
			})
		case "textDocument/hover":
			write(map[string]any{
				"jsonrpc": "2.0",
				"id":      req.ID,
				"result": map[string]any{
					"contents": map[string]any{
						"kind":  "markdown",
						"value": "func Greet() string",
					},
				},
			})
		case "textDocument/documentSymbol":
			write(map[string]any{
				"jsonrpc": "2.0",
				"id":      req.ID,
				"result": []map[string]any{
					{
						"name":   "Server",
						"kind":   23,
						"detail": "struct",
						"range":  lsp.Range{Start: lsp.Position{Line: 0, Character: 0}, End: lsp.Position{Line: 10, Character: 1}},
						"children": []map[string]any{
							{
								"name":  "Greet",
								"kind":  6,
								"range": lsp.Range{Start: lsp.Position{Line: 2, Character: 0}, End: lsp.Position{Line: 4, Character: 1}},
							},
						},
					},
				},
			})
		case "workspace/symbol":
			var p struct {
				Query string `json:"query"`
			}
			_ = json.Unmarshal(req.Params, &p)
			write(map[string]any{
				"jsonrpc": "2.0",
				"id":      req.ID,
				"result": []map[string]any{
					{
						"name":          "Greet",
						"kind":          12,
						"containerName": "Server",
						"location": map[string]any{
							"uri":   lsp.PathToURI(os.Getenv("NOOK_MOCK_LSP_SAMPLE")),
							"range": lsp.Range{Start: lsp.Position{Line: 0, Character: 5}},
						},
					},
				},
			})
		case "shutdown":
			write(map[string]any{"jsonrpc": "2.0", "id": req.ID, "result": nil})
		case "exit":
			os.Exit(0)
		}
	}
}

func TestLSPManagerAndToolDispatchEndToEnd(t *testing.T) {
	root := t.TempDir()
	sample := filepath.Join(root, "main.mock")
	if err := os.WriteFile(sample, []byte("func Greet() {}\nvar x = BROKEN\nGreet()\n"), 0644); err != nil {
		t.Fatal(err)
	}

	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	mgr := lsp.NewManager(root, map[string]lsp.ServerConfig{
		"mock": {
			Command:    exe,
			Args:       []string{"-test.run=^TestHelperMockLSPServer$"},
			Extensions: []string{".mock"},
			LanguageID: "mock",
			Env:        map[string]string{"NOOK_MOCK_LSP_SERVER": "1", "NOOK_MOCK_LSP_SAMPLE": sample},
		},
	})
	defer mgr.Close()

	exec := &tools.Executor{Root: root, LSP: mgr}
	ctx := context.Background()

	// 1. Diagnostics
	res, err := exec.Dispatch(ctx, tools.LSPTool, `{"action":"diagnostics","path":"main.mock"}`)
	if err != nil {
		t.Fatalf("diagnostics failed: %v", err)
	}
	if !strings.Contains(res.Text, "main.mock:2:5 [error] (mocklsp) undefined: BROKEN") {
		t.Fatalf("unexpected diagnostics output: %q", res.Text)
	}

	// 2. Definition
	res, err = exec.Dispatch(ctx, tools.LSPTool, `{"action":"definition","path":"main.mock","line":3,"character":2}`)
	if err != nil {
		t.Fatalf("definition failed: %v", err)
	}
	if !strings.Contains(res.Text, "main.mock:1:6") {
		t.Fatalf("unexpected definition output: %q", res.Text)
	}

	// 3. References
	res, err = exec.Dispatch(ctx, tools.LSPTool, `{"action":"references","path":"main.mock","line":1,"character":6}`)
	if err != nil {
		t.Fatalf("references failed: %v", err)
	}
	if !strings.Contains(res.Text, "main.mock:1:6") || !strings.Contains(res.Text, "main.mock:3:2") {
		t.Fatalf("unexpected references output: %q", res.Text)
	}

	// 4. Hover
	res, err = exec.Dispatch(ctx, tools.LSPTool, `{"action":"hover","path":"main.mock","line":1,"character":6}`)
	if err != nil {
		t.Fatalf("hover failed: %v", err)
	}
	if res.Text != "func Greet() string" {
		t.Fatalf("unexpected hover output: %q", res.Text)
	}

	// 5. Document symbols (hierarchical)
	res, err = exec.Dispatch(ctx, tools.LSPTool, `{"action":"document_symbols","path":"main.mock"}`)
	if err != nil {
		t.Fatalf("document_symbols failed: %v", err)
	}
	if !strings.Contains(res.Text, "[Struct] Server (L1-11)") || !strings.Contains(res.Text, "  [Method] Greet (L3-5)") {
		t.Fatalf("unexpected document_symbols output: %q", res.Text)
	}

	// 6. Workspace symbols
	res, err = exec.Dispatch(ctx, tools.LSPTool, `{"action":"workspace_symbols","path":"main.mock","query":"Greet"}`)
	if err != nil {
		t.Fatalf("workspace_symbols failed: %v", err)
	}
	if !strings.Contains(res.Text, "main.mock:1 [Function] Server.Greet") {
		t.Fatalf("unexpected workspace_symbols output: %q", res.Text)
	}

	// 7. Workspace jail rejects path traversal
	if _, err := exec.Dispatch(ctx, tools.LSPTool, `{"action":"diagnostics","path":"../escape.mock"}`); err == nil {
		t.Fatal("expected workspace escape error")
	}
}

func TestLSPManagerIdleUnloadAndRestart(t *testing.T) {
	root := t.TempDir()
	sample := filepath.Join(root, "main.mock")
	if err := os.WriteFile(sample, []byte("func Greet() {}\n"), 0644); err != nil {
		t.Fatal(err)
	}
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	mgr := lsp.NewManager(root, map[string]lsp.ServerConfig{
		"mock": {
			Command:    exe,
			Args:       []string{"-test.run=^TestHelperMockLSPServer$"},
			Extensions: []string{".mock"},
			LanguageID: "mock",
			Env:        map[string]string{"NOOK_MOCK_LSP_SERVER": "1", "NOOK_MOCK_LSP_SAMPLE": sample},
		},
	})
	mgr.SetIdleTimeout(60*time.Millisecond, 15*time.Millisecond)
	defer mgr.Close()

	ctx := context.Background()
	out, err := mgr.Query(ctx, "hover", sample, 1, 6, "")
	if err != nil || out != "func Greet() string" {
		t.Fatalf("first hover = (%q, %v)", out, err)
	}
	if mgr.RunningCount() != 1 {
		t.Fatalf("RunningCount = %d, want 1", mgr.RunningCount())
	}

	deadline := time.Now().Add(2 * time.Second)
	for mgr.RunningCount() > 0 && time.Now().Before(deadline) {
		time.Sleep(15 * time.Millisecond)
	}
	if mgr.RunningCount() != 0 {
		t.Fatalf("expected idle LSP server to unload, RunningCount = %d", mgr.RunningCount())
	}

	// Next query transparently restarts the server.
	out, err = mgr.Query(ctx, "hover", sample, 1, 6, "")
	if err != nil || out != "func Greet() string" {
		t.Fatalf("hover after restart = (%q, %v)", out, err)
	}
	if mgr.RunningCount() != 1 {
		t.Fatalf("RunningCount after restart = %d, want 1", mgr.RunningCount())
	}
}
