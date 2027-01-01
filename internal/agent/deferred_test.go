package agent

import (
	"encoding/json"
	"strings"
	"testing"

	"nook/internal/llm"
	"nook/internal/tools"
)

func TestFilterDisabledTools(t *testing.T) {
	all := append(ToolDefs(), llm.Tool("mcp__demo__ping", "Ping demo", `{"type":"object"}`))
	filtered := FilterDisabledTools(all, []string{"memory", "mcp__demo__*"})
	for _, d := range filtered {
		if d.Function.Name == "memory" || strings.HasPrefix(d.Function.Name, "mcp__demo__") {
			t.Fatalf("expected %s to be filtered out", d.Function.Name)
		}
	}
	if len(filtered) != len(all)-2 {
		t.Fatalf("filtered count = %d, want %d", len(filtered), len(all)-2)
	}
}

func TestPartitionDeferredToolsAndDirectory(t *testing.T) {
	all := append(ToolDefs(),
		llm.Tool("mcp__host__present_files", "Present deliverable files.", `{"type":"object"}`),
		llm.Tool("mcp__ext__query", "Query external database.", `{"type":"object"}`),
	)
	eager, deferred := PartitionDeferredTools(all, []string{"mcp__host__*"})

	eagerNames := map[string]bool{}
	for _, d := range eager {
		eagerNames[d.Function.Name] = true
	}
	for _, want := range []string{"read", "write", "edit", "bash", "grep", "glob", "load_skill", "mcp__host__present_files", tools.ToolSearchTool, tools.ToolCallTool} {
		if !eagerNames[want] {
			t.Fatalf("expected %s in eager tools", want)
		}
	}
	if eagerNames["lsp"] || eagerNames["mcp__ext__query"] {
		t.Fatalf("unexpected deferred tool in eager set: %v", eagerNames)
	}

	dir := BuildDeferredDirectory(deferred)
	if !strings.Contains(dir, "- lsp:") || !strings.Contains(dir, "- mcp__ext__query:") {
		t.Fatalf("directory missing expected entries:\n%s", dir)
	}
}

func TestSearchDeferredToolsAndUnwrapProxy(t *testing.T) {
	cfg := &Config{
		DeferredTools: []llm.ToolDef{
			llm.Tool("mcp__ext__query", "Query external SQL database.", `{"type":"object","properties":{"sql":{"type":"string"}},"required":["sql"]}`),
			llm.Tool("lsp", "Query LSP for diagnostics.", `{"type":"object","properties":{"action":{"type":"string"}},"required":["action"]}`),
		},
	}

	res, _, err := cfg.searchDeferredTools(`{"query":"sql","limit":5}`)
	if err != nil {
		t.Fatalf("searchDeferredTools error: %v", err)
	}
	var entries []struct {
		Name       string          `json:"name"`
		Parameters json.RawMessage `json:"parameters"`
	}
	if err := json.Unmarshal([]byte(res.Text), &entries); err != nil {
		t.Fatalf("unmarshal search result: %v\nraw=%s", err, res.Text)
	}
	if len(entries) != 1 || entries[0].Name != "mcp__ext__query" {
		t.Fatalf("unexpected search results: %+v", entries)
	}

	name, inner, err := unwrapToolCallProxy(`{"name":"mcp__ext__query","arguments":{"sql":"SELECT 1"}}`)
	if err != nil || name != "mcp__ext__query" || inner != `{"sql":"SELECT 1"}` {
		t.Fatalf("unwrapToolCallProxy = (%q, %q, %v)", name, inner, err)
	}
	if _, _, err := unwrapToolCallProxy(`{"name":"tool_call","arguments":{}}`); err == nil {
		t.Fatalf("expected recursive tool_call to be rejected")
	}
}

func TestPartitionDeferredToolsWithCustomCore(t *testing.T) {
	all := ToolDefs()
	eager, deferred := PartitionDeferredToolsWithCore(all, []string{"read", "bash"}, nil)
	// Expect read, bash, tool_search, tool_call = 4 eager tools.
	if len(eager) != 4 {
		t.Fatalf("eager count = %d, want 4", len(eager))
	}
	if len(deferred) != len(all)-2 {
		t.Fatalf("deferred count = %d, want %d", len(deferred), len(all)-2)
	}
	if !IsToolDisabled("memory", []string{"memory"}) || IsToolDisabled("read", []string{"memory"}) {
		t.Fatalf("IsToolDisabled mismatch")
	}
}

func TestBuildDeferredDirectoryBoundsSize(t *testing.T) {
	defs := make([]llm.ToolDef, 200)
	for i := range defs {
		defs[i] = llm.Tool(
			"mcp__server__tool_"+strings.Repeat("x", 10)+string(rune('a'+(i%26))),
			"Perform a detailed remote operation with long descriptive text for testing bounds.",
			`{"type":"object"}`,
		)
	}
	dir := BuildDeferredDirectory(defs)
	if len(dir) > maxDeferredDirectoryBytes+256 {
		t.Fatalf("BuildDeferredDirectory too large: %d bytes", len(dir))
	}
	if !strings.Contains(dir, "more deferred tools") {
		t.Fatalf("expected truncation summary in deferred directory")
	}
}
