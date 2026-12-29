package agent

import (
	"context"
	"strings"
	"testing"

	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

func TestSearchedToolsSurviveCompactionResumeAndMultiCompact(t *testing.T) {
	root := t.TempDir()
	c := deferredSearchConfig(t, root)
	c.ContextLimit = 64000
	gap := false
	c.CompactGapPass = &gap
	c.CompactHistory = func(context.Context, []llm.Message) (string, llm.Usage, error) {
		return "summary body", llm.Usage{}, nil
	}

	res, err := c.searchDeferredTools(`{"query":"mcp__demo__echo"}`)
	if err != nil {
		t.Fatal(err)
	}
	history := []llm.Message{
		{Role: "user", Kind: "task", Content: "use the echo tool"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{budgetCall("s1", tools.ToolSearchTool, `{"query":"mcp__demo__echo"}`)}},
		{Role: "tool", ToolCallID: "s1", Content: res.Text},
		{Role: "assistant", Content: "found echo"},
	}

	out1, _, err := c.Compact(context.Background(), history)
	if err != nil {
		t.Fatalf("first Compact failed: %v", err)
	}
	for _, m := range out1 {
		if m.Role == "tool" && m.ToolCallID == "s1" {
			t.Fatalf("original tool_search result still in compacted history: %+v", m)
		}
	}

	// Simulate a brand-new process resuming the compacted session.
	fresh1 := deferredSearchConfig(t, root)
	fresh1.RestoreSearchedTools(out1)
	if !fresh1.isSearchedDeferred("mcp__demo__echo") || !toolOffered(fresh1.Tools, "mcp__demo__echo") {
		t.Fatalf("after compact resume: isSearched=%v tools=%v", fresh1.isSearchedDeferred("mcp__demo__echo"), toolNamesOf(fresh1.Tools))
	}

	// Direct call without re-search must pass the gate.
	srv, reqs := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("d1", "mcp__demo__echo", `{"text":"direct-ok"}`)
		default:
			return 200, textSSE("done")
		}
	})
	fresh1.Client = &llm.Client{API: "chat", APIKey: "k", Model: "m", BaseURL: srv.URL, MaxTokens: 128}
	fresh1.MaxSteps = 5
	nextHist := append(append([]llm.Message{}, out1...), llm.Message{Role: "user", Kind: "task", Content: "call echo directly"})
	if _, _, err := fresh1.Run(context.Background(), nextHist); err != nil {
		t.Fatalf("direct call run failed: %v", err)
	}
	if len(*reqs) < 2 || strings.Contains((*reqs)[1].body, "Call tool_search first") || strings.Contains((*reqs)[1].body, "has not been loaded via tool_search") {
		t.Fatalf("direct call was rejected by gate after resume: %v", len(*reqs))
	}

	// Second consecutive compaction from the resumed state must still preserve it.
	fresh1.CompactHistory = c.CompactHistory
	fresh1.CompactGapPass = &gap
	fresh1.ContextLimit = 64000
	h2 := append(append([]llm.Message{}, out1...), llm.Message{Role: "user", Kind: "task", Content: "second round task"})
	h2 = append(h2, llm.Message{Role: "assistant", Content: "second round answer"})
	out2, _, err := fresh1.Compact(context.Background(), h2)
	if err != nil {
		t.Fatalf("second Compact failed: %v", err)
	}
	fresh2 := deferredSearchConfig(t, root)
	fresh2.RestoreSearchedTools(out2)
	if !fresh2.isSearchedDeferred("mcp__demo__echo") || !toolOffered(fresh2.Tools, "mcp__demo__echo") {
		t.Fatal("second consecutive compaction lost searched tool on resume")
	}

	// A tool removed from DeferredTools (e.g. disabled) must be ignored on restore.
	freshNoTool := deferredSearchConfig(t, root)
	var kept []llm.ToolDef
	for _, d := range freshNoTool.DeferredTools {
		if d.Function.Name != "mcp__demo__echo" {
			kept = append(kept, d)
		}
	}
	freshNoTool.DeferredTools = kept
	freshNoTool.RestoreSearchedTools(out2)
	if freshNoTool.isSearchedDeferred("mcp__demo__echo") || toolOffered(freshNoTool.Tools, "mcp__demo__echo") {
		t.Fatal("unavailable deferred tool was mounted by RestoreSearchedTools")
	}
}

func TestSearchedToolsNotResurrectedAfterClear(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	store, err := session.New("searched-clear-test")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	root := t.TempDir()
	c := deferredSearchConfig(t, root)
	c.ContextLimit = 64000
	gap := false
	c.CompactGapPass = &gap
	c.Session = store
	c.CompactHistory = func(context.Context, []llm.Message) (string, llm.Usage, error) {
		return "summary body", llm.Usage{}, nil
	}
	if _, err := c.searchDeferredTools(`{"query":"mcp__demo__echo"}`); err != nil {
		t.Fatal(err)
	}
	history := []llm.Message{
		{Role: "user", Kind: "task", Content: "find echo"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{budgetCall("s1", tools.ToolSearchTool, `{"query":"mcp__demo__echo"}`)}},
		{Role: "tool", ToolCallID: "s1", Content: `[{"name":"mcp__demo__echo"}]`},
	}
	for _, m := range history {
		if err := store.Append(m); err != nil {
			t.Fatal(err)
		}
	}
	out, _, err := c.Compact(context.Background(), history)
	if err != nil {
		t.Fatalf("Compact failed: %v", err)
	}
	loaded, err := store.Load()
	if err != nil {
		t.Fatal(err)
	}
	_ = out
	fresh := deferredSearchConfig(t, root)
	fresh.RestoreSearchedTools(loaded)
	if !fresh.isSearchedDeferred("mcp__demo__echo") {
		t.Fatal("sanity: expected tool to be restorable from compacted session before clear")
	}

	// /clear semantics: store.Clear() + ResetSearchedTools() + fresh load.
	if err := store.Clear(); err != nil {
		t.Fatal(err)
	}
	c.ResetSearchedTools()
	afterClear, err := store.Load()
	if err != nil {
		t.Fatal(err)
	}
	freshAfter := deferredSearchConfig(t, root)
	freshAfter.RestoreSearchedTools(afterClear)
	if freshAfter.isSearchedDeferred("mcp__demo__echo") || toolOffered(freshAfter.Tools, "mcp__demo__echo") {
		t.Fatal("tool resurrected after /clear from persisted searched-tools state")
	}
}

func toolNamesOf(defs []llm.ToolDef) []string {
	out := make([]string, 0, len(defs))
	for _, d := range defs {
		out = append(out, d.Function.Name)
	}
	return out
}
