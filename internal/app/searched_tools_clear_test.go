package app

import (
	"testing"

	"nook/internal/llm"
	"nook/internal/tools"
)

func TestClearAndNewSessionDropMountedSearchedTools(t *testing.T) {
	a, r, _ := setupWithPlan(t)
	defer a.Store.Close()
	mountOn := true
	a.Cfg.MountSearchedTools = &mountOn

	mcpDef := llm.Tool("mcp__clearchk__ping", "Ping check", `{"type":"object","properties":{"msg":{"type":"string"}}}`)
	a.Cfg.DeferredTools = append(a.Cfg.DeferredTools, mcpDef)
	baseNames := make([]string, 0, len(a.Cfg.Tools))
	for _, d := range a.Cfg.Tools {
		baseNames = append(baseNames, d.Function.Name)
	}
	mounted := func() bool {
		for _, d := range a.Cfg.Tools {
			if d.Function.Name == "mcp__clearchk__ping" {
				return true
			}
		}
		return false
	}

	searchMsgs := []llm.Message{
		{Role: "user", Kind: "task", Content: "find ping"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "t1", Type: "function", Function: llm.FunctionCall{Name: tools.ToolSearchTool, Arguments: `{"query":"ping"}`}}}},
		{Role: "tool", ToolCallID: "t1", Content: `[{"name":"mcp__clearchk__ping"}]`},
	}
	for _, m := range searchMsgs {
		if err := a.Store.Append(m); err != nil {
			t.Fatal(err)
		}
	}
	a.Cfg.RestoreSearchedTools(searchMsgs)
	if !mounted() {
		t.Fatal("precondition: mcp__clearchk__ping not mounted")
	}

	if err := r.ClearHistory(); err != nil {
		t.Fatalf("ClearHistory failed: %v", err)
	}
	if mounted() {
		t.Fatal("/clear left deferred MCP tool mounted in c.Tools")
	}
	gotNames := make([]string, 0, len(a.Cfg.Tools))
	for _, d := range a.Cfg.Tools {
		gotNames = append(gotNames, d.Function.Name)
	}
	if len(gotNames) != len(baseNames) {
		t.Fatalf("after clear len(c.Tools) = %d, want %d", len(gotNames), len(baseNames))
	}
	// Simulate -resume on cleared session store.
	loaded, err := a.Store.Load()
	if err != nil {
		t.Fatal(err)
	}
	a.Cfg.RestoreSearchedTools(loaded)
	if mounted() {
		t.Fatal("reloading cleared store remounted pre-clear MCP tool")
	}

	// Re-populate, then new_session.
	for _, m := range searchMsgs {
		if err := a.Store.Append(m); err != nil {
			t.Fatal(err)
		}
	}
	a.Cfg.RestoreSearchedTools(searchMsgs)
	if !mounted() {
		t.Fatal("precondition: tool not remounted before NewSession")
	}
	if _, err := r.NewSession(); err != nil {
		t.Fatalf("NewSession failed: %v", err)
	}
	if mounted() {
		t.Fatal("new_session left deferred MCP tool mounted in c.Tools")
	}
	if got := len(a.Cfg.Tools); got != len(baseNames) {
		t.Fatalf("after new_session len(c.Tools) = %d, want %d", got, len(baseNames))
	}
}
