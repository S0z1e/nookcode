package agent

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"nook/internal/llm"
	"nook/internal/tools"
)

func TestSegmentedReadOnlyPrefetchRespectsBarriersAndIncludesLSP(t *testing.T) {
	if !isParallelReadOnlyTool("read") || !isParallelReadOnlyTool("grep") || !isParallelReadOnlyTool("glob") || !isParallelReadOnlyTool(tools.LSPTool) {
		t.Fatal("expected read, grep, glob, and lsp to be parallel read-only")
	}
	for _, blocked := range []string{"bash", "edit", "write", tools.ApplyPatchTool, tools.GitStatusTool, "webfetch", "ask_user"} {
		if isParallelReadOnlyTool(blocked) {
			t.Fatalf("tool %q must not be prefetched speculatively", blocked)
		}
	}

	root := t.TempDir()
	aPath := filepath.Join(root, "a.txt")
	bPath := filepath.Join(root, "b.txt")
	if err := os.WriteFile(aPath, []byte("before\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bPath, []byte("hello\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	cfg := &Config{
		Exec:  &tools.Executor{Root: root},
		Tools: ToolDefs(),
	}
	tr := &taskRun{c: cfg, ctx: context.Background()}
	calls := []llm.ToolCall{
		{ID: "c1", Type: "function", Function: llm.FunctionCall{Name: "edit", Arguments: `{"path":"a.txt","oldText":"before","newText":"after"}`}},
		{ID: "c2", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{"path":"a.txt"}`}},
		{ID: "c3", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{"path":"b.txt"}`}},
	}

	// At index 0 (edit barrier), no prefetch starts.
	tr.maybeStartReadOnlyPrefetch(calls, 0)
	if tr.prefetch != nil {
		tr.stopReadOnlyPrefetch()
		t.Fatal("expected no prefetch at edit barrier")
	}

	// Simulate edit completing.
	if _, err := cfg.Exec.Dispatch(context.Background(), "edit", calls[0].Function.Arguments); err != nil {
		t.Fatalf("edit failed: %v", err)
	}

	// At index 1, segment [1, 3) prefetches read a.txt and read b.txt concurrently.
	tr.maybeStartReadOnlyPrefetch(calls, 1)
	if tr.prefetch == nil || tr.prefetch.end != 3 {
		tr.stopReadOnlyPrefetch()
		t.Fatalf("expected prefetch segment ending at 3, got %+v", tr.prefetch)
	}
	resA, errA, okA := tr.takePrefetched(1, calls[1].Function.Arguments)
	resB, errB, okB := tr.takePrefetched(2, calls[2].Function.Arguments)
	tr.stopReadOnlyPrefetch()

	if !okA || errA != nil || !strings.Contains(resA.Text, "after") {
		t.Fatalf("prefetched read a.txt = (ok=%v, err=%v, text=%q)", okA, errA, resA.Text)
	}
	if !okB || errB != nil || !strings.Contains(resB.Text, "hello") {
		t.Fatalf("prefetched read b.txt = (ok=%v, err=%v, text=%q)", okB, errB, resB.Text)
	}
}
