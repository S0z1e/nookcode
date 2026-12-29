package agent

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"nook/internal/llm"
	"nook/internal/tools"
)

func toolNameList(defs []llm.ToolDef) []string {
	out := make([]string, len(defs))
	for i, d := range defs {
		out[i] = d.Function.Name
	}
	return out
}

func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestSearchedToolsKindExcludedFromSummaryAndPromptViewSafe(t *testing.T) {
	c := deferredSearchConfig(t, t.TempDir())
	c.ContextLimit = 64000
	c.CompactHistory = func(_ context.Context, msgs []llm.Message) (string, llm.Usage, error) {
		for _, m := range msgs {
			if m.Kind == searchedToolsKind {
				t.Error("searched_tools message was passed into summary model input")
			}
		}
		return "summary body", llm.Usage{}, nil
	}
	history := []llm.Message{
		{Role: "user", Kind: "task", Content: "find tools"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{budgetCall("ts1", tools.ToolSearchTool, `{"query":"echo"}`)}},
		{Role: "tool", ToolCallID: "ts1", Content: `[{"name":"mcp__demo__echo"}]`},
		{Role: "user", Kind: searchedToolsKind, Content: `["mcp__demo__echo"]`},
	}
	c.RestoreSearchedTools(history)

	// Flat summary prompt never includes searched_tools metadata JSON.
	prompt, err := buildCompactPrompt(history, nil, 128<<10)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(prompt, `["mcp__demo__echo"]`) {
		t.Fatalf("searched_tools content leaked into flat summary prompt: %q", prompt)
	}

	// Compaction output carries a single refreshed searched_tools record.
	out, _, err := c.Compact(context.Background(), history)
	if err != nil {
		t.Fatalf("Compact failed: %v", err)
	}
	metaCount := 0
	for _, m := range out {
		if m.Kind == searchedToolsKind {
			metaCount++
			var names []string
			if err := json.Unmarshal([]byte(m.Content), &names); err != nil || !equalStrings(names, []string{"mcp__demo__echo"}) {
				t.Fatalf("unexpected compacted searched_tools content %q (err=%v)", m.Content, err)
			}
		}
	}
	if metaCount != 1 {
		t.Fatalf("compacted history searched_tools count = %d, want 1", metaCount)
	}

	// Live prompt view keeps the metadata block intact.
	foundMeta := false
	for _, m := range c.promptView(history) {
		if m.Kind == searchedToolsKind {
			foundMeta = true
			if m.Content != `["mcp__demo__echo"]` {
				t.Fatalf("searched_tools content modified in prompt view: %q", m.Content)
			}
		}
	}
	if !foundMeta {
		t.Fatal("searched_tools metadata missing from promptView")
	}
}

func slicesCloneDefs(in []llm.ToolDef) []llm.ToolDef {
	return append([]llm.ToolDef(nil), in...)
}

func TestSearchedToolsRestoreIgnoresPreClearRawHistoryAndRestoresBaseTools(t *testing.T) {
	root := t.TempDir()
	c := deferredSearchConfig(t, root)
	baseNames := toolNameList(c.Tools)

	preClear := []llm.Message{
		{Role: "user", Kind: "task", Content: "find echo"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{budgetCall("s1", tools.ToolSearchTool, `{"query":"echo"}`)}},
		{Role: "tool", ToolCallID: "s1", Content: `[{"name":"mcp__demo__echo"}]`},
		{Role: "user", Kind: searchedToolsKind, Content: `["mcp__demo__echo"]`},
	}
	c.RestoreSearchedTools(preClear)
	if !toolOffered(c.Tools, "mcp__demo__echo") {
		t.Fatal("precondition: echo should be mounted before clear")
	}

	// Raw history slice still containing pre-clear entries plus a __clear__ marker.
	rawWithMarker := append([]llm.Message{}, preClear...)
	rawWithMarker = append(rawWithMarker, llm.Message{Role: "__clear__"})
	fresh := deferredSearchConfig(t, root)
	fresh.RestoreSearchedTools(rawWithMarker)
	if fresh.isSearchedDeferred("mcp__demo__echo") || toolOffered(fresh.Tools, "mcp__demo__echo") {
		t.Fatal("RestoreSearchedTools resurrected pre-clear searched tools past __clear__ marker")
	}
	if got := toolNameList(fresh.Tools); !equalStrings(got, toolNameList(fresh.baseTools)) {
		t.Fatalf("mounted tools after clear != baseTools: %v vs %v", got, toolNameList(fresh.baseTools))
	}

	// Live in-memory ResetSearchedTools restores exact baseTools slice content.
	if got := toolNameList(c.Tools); equalStrings(got, baseNames) {
		// preClear had tool_search so c.Tools should currently include echo
		t.Fatal("precondition: live c.Tools should include echo before ResetSearchedTools")
	}
	c.ResetSearchedTools()
	if got := toolNameList(c.Tools); !equalStrings(got, baseNames) {
		t.Fatalf("after ResetSearchedTools c.Tools = %v, want baseTools %v", got, baseNames)
	}
}
