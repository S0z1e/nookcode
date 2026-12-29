package agent

import (
	"context"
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

func TestSearchedToolsKindExcludedFromRulesSummaryAndPrune(t *testing.T) {
	c := deferredSearchConfig(t, t.TempDir())
	c.Tools = slicesCloneDefs(c.Tools)
	baseNames := toolNameList(c.Tools)
	if len(baseNames) == 0 {
		t.Fatal("expected non-empty base tools")
	}
	history := []llm.Message{
		{Role: "user", Kind: "task", Content: "find tools"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{budgetCall("ts1", tools.ToolSearchTool, `{"query":"echo"}`)}},
		{Role: "tool", ToolCallID: "ts1", Content: `[{"name":"mcp__demo__echo"}]`},
		{Role: "user", Kind: searchedToolsKind, Content: `["mcp__demo__echo"]`},
	}

	// 1. Not extracted into <user-hard-rules>.
	rules := collectUserHardRules(history)
	if strings.Contains(rules, "mcp__demo__echo") || strings.Contains(rules, `["mcp__demo__echo"]`) {
		t.Fatalf("searched_tools metadata leaked into user-hard-rules: %q", rules)
	}

	// 2. Not fed to CompactHistory / summary input.
	var capturedKinds []string
	c.ContextLimit = 64000
	c.CompactHistory = func(_ context.Context, msgs []llm.Message) (string, llm.Usage, error) {
		for _, m := range msgs {
			capturedKinds = append(capturedKinds, m.Kind)
		}
		return "summary body", llm.Usage{}, nil
	}
	gap := false
	c.CompactGapPass = &gap
	if _, _, err := c.Compact(context.Background(), history); err != nil {
		t.Fatalf("Compact failed: %v", err)
	}
	for _, k := range capturedKinds {
		if k == searchedToolsKind {
			t.Fatal("searched_tools message was passed into summary model input")
		}
	}
	prompt, _, err := buildCompactPromptWithStats(history, nil, 128<<10)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(prompt, `["mcp__demo__echo"]`) {
		t.Fatalf("searched_tools content leaked into flat summary prompt: %q", prompt)
	}

	// 3. Daily tool pruning never touches it (Role user + internal Kind).
	prunedView := c.promptView(history)
	foundMeta := false
	for _, m := range prunedView {
		if m.Kind == searchedToolsKind {
			foundMeta = true
			if m.Content != `["mcp__demo__echo"]` {
				t.Fatalf("searched_tools content modified by prompt pruning: %q", m.Content)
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
