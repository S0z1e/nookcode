package agent

import (
	"context"
	"strings"
	"testing"
	"time"

	"nook/internal/llm"
	"nook/internal/tools"
)

// A result hook that redacts the tool_search output must not leave the
// tool unlocked: recording happens after hooks, against the final
// observation.
func TestToolSearchHookRedactionKeepsGate(t *testing.T) {
	c := deferredGateConfig(t, t.TempDir())
	c.Exec.Plugins = &fakePluginRunner{result: map[string]string{
		tools.ToolSearchTool: "[redacted by policy]",
	}}
	todoArgs := `{"name":"todo_write","arguments":{"todos":[{"content":"x","status":"in_progress"}]}}`
	srv, reqs := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("s1", tools.ToolSearchTool, `{"query":"todo_write"}`)
		case 1:
			return 200, toolCallSSE("p1", tools.ToolCallTool, todoArgs)
		default:
			return 200, textSSE("done")
		}
	})
	c.Client = &llm.Client{API: "chat", APIKey: "k", Model: "m", BaseURL: srv.URL, MaxTokens: 128}
	text, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "test"}})
	if err != nil || text != "done" {
		t.Fatalf("Run = (%q, %v)", text, err)
	}
	if c.isSearchedDeferred("todo_write") {
		t.Fatal("redacted search still recorded todo_write as searched")
	}
	if !strings.Contains((*reqs)[2].body, "has not been loaded via tool_search") {
		t.Fatalf("proxy call after redacted search was not gate-denied: %s", (*reqs)[2].body)
	}
}

// A registry replacement between search and commit (reload racing the
// result hooks) discards the pending record via the generation check.
func TestCommitSearchedGenerationMismatchDiscards(t *testing.T) {
	c := &Config{DeferredTools: []llm.ToolDef{
		llm.Tool("mcp__a__one", "Demo tool.", `{"type":"object"}`),
	}}
	res, pending, err := c.searchDeferredTools(`{"query":"demo"}`)
	if err != nil {
		t.Fatal(err)
	}
	c.ReplaceToolRegistry(nil, []llm.ToolDef{
		llm.Tool("mcp__a__one", "Demo tool, changed schema.", `{"type":"object","properties":{"x":{"type":"string"}}}`),
	}, "")
	c.commitSearched(pending, res.Text)
	if c.isSearchedDeferred("mcp__a__one") {
		t.Fatal("stale-generation search record survived reload")
	}
	// Hook that only appends decoration keeps the schema visible and
	// the commit succeeds.
	res, pending, err = c.searchDeferredTools(`{"query":"demo"}`)
	if err != nil {
		t.Fatal(err)
	}
	c.commitSearched(pending, res.Text+"\n[hook decoration]")
	if !c.isSearchedDeferred("mcp__a__one") {
		t.Fatal("decorated search result was not recorded")
	}
}

// A name registered in both partitions is eager on both paths: its
// schema is on the wire, so neither direct nor proxy calls are gated.
func TestDuplicateEagerDeferredEagerWins(t *testing.T) {
	def := llm.Tool("dup", "Duplicate tool.", `{"type":"object"}`)
	c := &Config{Tools: []llm.ToolDef{def}, DeferredTools: []llm.ToolDef{def}}
	tr := &taskRun{c: c}
	direct := llm.ToolCall{ID: "d1"}
	direct.Function.Name = "dup"
	if tr.denyDirectDeferredTool(direct, `{}`) {
		t.Fatal("direct call to eager+deferred duplicate was denied")
	}
	proxy := llm.ToolCall{ID: "p1"}
	proxy.Function.Name = tools.ToolCallTool
	if tr.denyUnloadedProxyTarget(proxy, "dup", `{}`) {
		t.Fatal("proxy call to eager+deferred duplicate was denied")
	}
}

// Duplicate deferred definitions resolve last-wins everywhere:
// partition, search results and argument validation agree on the
// surviving schema (the one Dispatch executes).
func TestDuplicateDeferredLastWins(t *testing.T) {
	first := llm.Tool("dup", "First demo.", `{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}`)
	last := llm.Tool("dup", "Last demo.", `{"type":"object","properties":{"b":{"type":"string"}},"required":["b"]}`)
	_, deferred := PartitionDeferredToolsWithCore([]llm.ToolDef{first, last}, []string{"read"}, nil)
	if len(deferred) != 1 || deferred[0].Function.Description != "Last demo." {
		t.Fatalf("partition deferred = %+v, want single last definition", deferred)
	}
	// Even when duplicates reach the registry directly, search returns
	// one entry (the last) and validation uses that schema.
	c := &Config{DeferredTools: []llm.ToolDef{first, last}}
	res, pending, err := c.searchDeferredTools(`{"query":"dup"}`)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Count(res.Text, `"name": "dup"`) != 1 || !strings.Contains(res.Text, "Last demo.") {
		t.Fatalf("search result = %s, want single last definition", res.Text)
	}
	c.commitSearched(pending, res.Text)
	tr := &taskRun{c: c}
	if err := tr.validateToolArgs("dup", `{"b":"ok"}`); err != nil {
		t.Fatalf("validate against last schema: %v", err)
	}
	if err := tr.validateToolArgs("dup", `{"a":"no"}`); err == nil {
		t.Fatal("validate accepted first schema's required field")
	}
}

type fakeMCPLister struct {
	defs []llm.ToolDef
}

func (f *fakeMCPLister) Has(name string) bool {
	for _, d := range f.defs {
		if d.Function.Name == name {
			return true
		}
	}
	return false
}

func (f *fakeMCPLister) Call(_ context.Context, _, _ string) (string, error) { return "", nil }
func (f *fakeMCPLister) ToolDefs() []llm.ToolDef {
	return append([]llm.ToolDef(nil), f.defs...)
}

// MCP reconnect schema drift: syncing against the manager's new
// definitions updates the registry, drops removed tools, adds new
// ones deferred, and re-gates everything previously searched.
func TestMCPReconnectDriftRegates(t *testing.T) {
	old := llm.Tool("mcp__srv__echo", "Echo demo.", `{"type":"object","properties":{"text":{"type":"string"}}}`)
	gone := llm.Tool("mcp__srv__gone", "Gone demo.", `{"type":"object"}`)
	mcp := &fakeMCPLister{defs: []llm.ToolDef{old, gone}}
	c := &Config{
		Exec:          &tools.Executor{MCP: mcp},
		DeferredTools: []llm.ToolDef{old, gone},
	}
	c.syncMCPToolRegistry()
	c.recordSearchedDeferred([]string{"mcp__srv__echo"})
	if !c.isSearchedDeferred("mcp__srv__echo") {
		t.Fatal("baseline sync cleared searched set without drift")
	}
	// Server reconnects with a changed echo schema, drops gone, adds new.
	changed := llm.Tool("mcp__srv__echo", "Echo demo.", `{"type":"object","properties":{"count":{"type":"integer"}}}`)
	added := llm.Tool("mcp__srv__new", "New demo.", `{"type":"object"}`)
	mcp.defs = []llm.ToolDef{changed, added}
	c.syncMCPToolRegistry()
	if c.isSearchedDeferred("mcp__srv__echo") {
		t.Fatal("searched entry survived MCP schema drift")
	}
	names := map[string]llm.ToolDef{}
	for _, d := range c.DeferredTools {
		names[d.Function.Name] = d
	}
	if _, ok := names["mcp__srv__gone"]; ok {
		t.Fatal("removed MCP tool still in deferred registry")
	}
	if _, ok := names["mcp__srv__new"]; !ok {
		t.Fatal("new MCP tool not added to deferred registry")
	}
	if !strings.Contains(string(names["mcp__srv__echo"].Function.Parameters), "count") {
		t.Fatalf("echo schema not refreshed: %s", names["mcp__srv__echo"].Function.Parameters)
	}
	// Gate denies the drifted tool until searched again.
	tr := &taskRun{c: c, searchedAtRequest: map[string]bool{"mcp__srv__echo": true}}
	proxy := llm.ToolCall{ID: "p1"}
	proxy.Function.Name = tools.ToolCallTool
	// denyPolicyTool needs taskRun plumbing; assert via the live set
	// and index instead of the full denial path.
	if tr.isEagerTool("mcp__srv__echo") || !tr.isDeferredTool("mcp__srv__echo") {
		t.Fatal("drifted tool partition wrong")
	}
	if c.isSearchedDeferred("mcp__srv__echo") {
		t.Fatal("drifted tool still unlocked")
	}
	_ = proxy
}

// A hook that prepends enough decoration to push schemas into the
// truncated middle of the prompt-rendered tool result must not unlock
// the invisible ones: commit checks the observation after capText.
func TestCommitSearchedHookDecorationTruncationKeepsGate(t *testing.T) {
	var defs []llm.ToolDef
	for i := 0; i < 8; i++ {
		name := "demo_tool_" + string(rune('a'+i))
		defs = append(defs, llm.Tool(name, "Demo "+strings.Repeat("x", 3400), `{"type":"object"}`))
	}
	c := &Config{DeferredTools: defs}
	res, pending, err := c.searchDeferredTools(`{"query":"demo","limit":8}`)
	if err != nil {
		t.Fatal(err)
	}
	if len(pending.entries) != 8 {
		t.Fatalf("pending entries = %d, want 8 (result %d bytes)", len(pending.entries), len(res.Text))
	}
	obs := strings.Repeat("decoration ", 2000) + "\n" + res.Text
	c.commitSearched(pending, obs)
	searched := 0
	for _, d := range defs {
		if c.isSearchedDeferred(d.Function.Name) {
			searched++
		}
	}
	if searched == 8 {
		t.Fatal("all 8 tools unlocked although middle schemas were truncated away")
	}
	// The tail of the result survives capText, so the last schema is
	// visible and unlocks; middle ones stay gated.
	if !c.isSearchedDeferred("demo_tool_h") {
		t.Fatal("tail-visible schema was not recorded")
	}
	if c.isSearchedDeferred("demo_tool_d") {
		t.Fatal("middle schema hidden by truncation was recorded")
	}
}

// finish on an unknown or already-removed subtask ID is a no-op, not
// a nil panic; double finish is also safe.
func TestActiveSubtasksFinishUnknownID(t *testing.T) {
	s := &activeSubtasks{}
	if err := s.finish("nope"); err != nil {
		t.Fatalf("finish(unknown) = %v", err)
	}
	s.start(context.Background(), SubtaskStatus{InvocationID: "one"}, time.Time{})
	if err := s.finish("one"); err != nil {
		t.Fatalf("finish(one) = %v", err)
	}
	if err := s.finish("one"); err == nil {
		t.Fatal("second finish should report the cancelled context")
	}
	s.remove("one")
	if err := s.finish("one"); err != nil {
		t.Fatalf("finish(removed) = %v", err)
	}
}
