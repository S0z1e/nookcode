package tools

import (
	"context"
	"os"
	"strings"
	"testing"
)

type fakeMCPRunner struct {
	tool string
	out  string
}

func (f fakeMCPRunner) Has(name string) bool { return name == f.tool }
func (f fakeMCPRunner) Call(context.Context, string, string) (string, error) {
	return f.out, nil
}

func TestMCPOutputSpillsToOutputDir(t *testing.T) {
	root := t.TempDir()
	outDir := t.TempDir()
	large := "HEAD-MARKER\n" + strings.Repeat("x", mcpOutputInlineMaxBytes*2) + "\nTAIL-MARKER"
	e := &Executor{
		Root:      root,
		OutputDir: outDir,
		MCP:       fakeMCPRunner{tool: "mcp__demo__dump", out: large},
	}

	res, err := e.Dispatch(context.Background(), "mcp__demo__dump", `{}`)
	if err != nil {
		t.Fatalf("Dispatch failed: %v", err)
	}
	if !res.Truncated || res.OutputFile == "" {
		t.Fatalf("expected truncated spilled output, got truncated=%v file=%q", res.Truncated, res.OutputFile)
	}
	if !strings.Contains(res.Text, "HEAD-MARKER") || !strings.Contains(res.Text, "TAIL-MARKER") || !strings.Contains(res.Text, res.OutputFile) {
		t.Fatalf("inline preview missing head, tail, or file path: %q", res.Text)
	}
	if len(res.Text) > mcpOutputInlineMaxBytes+512 {
		t.Fatalf("inline preview too large: %d bytes", len(res.Text))
	}
	saved, err := os.ReadFile(res.OutputFile)
	if err != nil {
		t.Fatalf("read spilled output: %v", err)
	}
	if string(saved) != large {
		t.Fatalf("spilled file length=%d, want %d", len(saved), len(large))
	}

	// Spilled file must be readable via read tool.
	got, err := e.Read(ReadArgs{Path: res.OutputFile, Offset: 1, Limit: 1})
	if err != nil || !strings.Contains(got, "HEAD-MARKER") {
		t.Fatalf("read spilled file = (%q, %v)", got, err)
	}

	// Small outputs stay inline without creating a file.
	e.MCP = fakeMCPRunner{tool: "mcp__demo__small", out: "ok"}
	smallRes, err := e.Dispatch(context.Background(), "mcp__demo__small", `{}`)
	if err != nil {
		t.Fatalf("small Dispatch failed: %v", err)
	}
	if smallRes.Truncated || smallRes.OutputFile != "" || smallRes.Text != "ok" {
		t.Fatalf("unexpected small result: %+v", smallRes)
	}
}
