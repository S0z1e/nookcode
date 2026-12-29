package agent

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"nook/internal/approvalmode"
	"nook/internal/llm"
	"nook/internal/tools"
)

func deferredSearchConfig(t *testing.T, root string) *Config {
	t.Helper()
	all := append(ToolDefs(), llm.Tool("mcp__demo__echo", "Echo text back from demo MCP server.", `{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}`))
	eager, deferred := PartitionDeferredToolsWithCore(all, []string{"read", "glob"}, nil)
	c := &Config{Exec: &tools.Executor{Root: root}, DeferredTools: deferred, Mode: approvalmode.Auto, MaxSteps: 10}
	c.SetBaseTools(eager)
	return c
}

func enableSearchedToolMounting(c *Config) *Config {
	on := true
	c.MountSearchedTools = &on
	return c
}

func TestUnsearchedDeferredRejectedDirectAndProxy(t *testing.T) {
	root := t.TempDir()
	c := deferredSearchConfig(t, root)
	srv, reqs := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("d1", "mcp__demo__echo", `{"text":"blind"}`)
		case 1:
			return 200, toolCallSSE("p1", tools.ToolCallTool, `{"name":"mcp__demo__echo","arguments":{"text":"proxy-blind"}}`)
		case 2:
			return 200, textSSE("done")
		default:
			return 500, "{}"
		}
	})
	defer srv.Close()
	c.Client = &llm.Client{API: "chat", APIKey: "k", Model: "m", BaseURL: srv.URL, MaxTokens: 128}

	text, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "test"}})
	if err != nil || text != "done" || len(*reqs) != 3 {
		t.Fatalf("Run = (%q, %v) requests=%d", text, err, len(*reqs))
	}
	// Both rejections should tell the model to call tool_search first, and step-1 wire
	// tools must NOT include the unsearched deferred schema.
	if !strings.Contains((*reqs)[1].body, "tool_search first") || !strings.Contains((*reqs)[2].body, "tool_search first") {
		t.Fatalf("rejections missing tool_search guidance: b1=%s b2=%s", (*reqs)[1].body, (*reqs)[2].body)
	}
	var firstPayload struct {
		Tools []llm.ToolDef `json:"tools"`
	}
	if err := json.Unmarshal([]byte((*reqs)[0].body), &firstPayload); err != nil {
		t.Fatal(err)
	}
	if toolOffered(firstPayload.Tools, "mcp__demo__echo") {
		t.Fatal("unsearched deferred schema present on initial wire tools")
	}
}

func TestToolSearchLoadsIntoWireToolsAllowsDirectCallAndSurvivesCompact(t *testing.T) {
	root := t.TempDir()
	c := enableSearchedToolMounting(deferredSearchConfig(t, root))
	// Ensure todo_write is deferred (not in core read/glob).
	srv, reqs := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("s1", tools.ToolSearchTool, `{"query":"mcp__demo__echo"}`)
		case 1:
			// Next request wire tools MUST now include mcp__demo__echo schema, and model calls it directly.
			return 200, toolCallSSE("d2", "mcp__demo__echo", `{"text":"hello"}`)
		case 2:
			return 200, textSSE("finished")
		default:
			return 500, "{}"
		}
	})
	defer srv.Close()
	c.Client = &llm.Client{API: "chat", APIKey: "k", Model: "m", BaseURL: srv.URL, MaxTokens: 128}

	text, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "search then call"}})
	if err != nil || text != "finished" || len(*reqs) != 3 {
		t.Fatalf("Run = (%q, %v) requests=%d", text, err, len(*reqs))
	}
	var secondPayload struct {
		Tools []llm.ToolDef `json:"tools"`
	}
	if err := json.Unmarshal([]byte((*reqs)[1].body), &secondPayload); err != nil {
		t.Fatal(err)
	}
	if !toolOffered(secondPayload.Tools, "mcp__demo__echo") {
		t.Fatalf("searched tool schema not merged into next wire tools request")
	}
	if !c.isSearchedDeferred("mcp__demo__echo") || !toolOffered(c.Tools, "mcp__demo__echo") {
		t.Fatal("searchedDeferred state or c.Tools missing tool")
	}
	// Tool result for direct call must NOT be the tool_search gate rejection.
	var afterCallPayload struct {
		Messages []llm.Message `json:"messages"`
	}
	if err := json.Unmarshal([]byte((*reqs)[2].body), &afterCallPayload); err != nil {
		t.Fatal(err)
	}
	for _, m := range afterCallPayload.Messages {
		if m.Role == "tool" && strings.Contains(m.Content, "has not been loaded via tool_search") {
			t.Fatalf("searched tool direct call was still rejected: %s", m.Content)
		}
	}

	// Compaction preserves wire c.Tools with the searched tool mounted (no model schema copying).
	c.CompactHistory = func(context.Context, []llm.Message) (string, llm.Usage, error) { return "summary", llm.Usage{}, nil }
	compacted, _, err := c.Compact(context.Background(), afterCallPayload.Messages)
	if err != nil {
		t.Fatalf("Compact after search failed: %v", err)
	}
	defs := (&checkpointPreparation{}).tools(c)
	if !toolOffered(defs, "mcp__demo__echo") || !toolOffered(c.Tools, tools.ToolSearchTool) || !toolOffered(c.Tools, tools.ToolCallTool) {
		t.Fatal("searched or proxy tool lost from wire tools after compaction")
	}
	_ = compacted
}

func TestSearchedToolsResumeRebuildAndResetClear(t *testing.T) {
	root := t.TempDir()
	base := enableSearchedToolMounting(deferredSearchConfig(t, root))
	searchedRes, err := base.searchDeferredTools(`{"query":"mcp__demo__echo"}`)
	if err != nil {
		t.Fatal(err)
	}
	toolResText := searchedRes.Text

	fresh := enableSearchedToolMounting(deferredSearchConfig(t, root))
	if toolOffered(fresh.Tools, "mcp__demo__echo") {
		t.Fatal("fresh config already has deferred schema on wire")
	}
	history := []llm.Message{
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "ts1", Type: "function", Function: llm.FunctionCall{Name: tools.ToolSearchTool, Arguments: `{"query":"echo"}`}}}},
		{Role: "tool", ToolCallID: "ts1", Content: toolResText},
		{Role: "tool", ToolCallID: "ts2", Content: `[{"name":"disabled_or_gone_tool"}]`},
	}
	fresh.RestoreSearchedTools(history)
	if !toolOffered(fresh.Tools, "mcp__demo__echo") || !fresh.isSearchedDeferred("mcp__demo__echo") {
		t.Fatal("resume RestoreSearchedTools did not remount searched schema")
	}
	if toolOffered(fresh.Tools, "disabled_or_gone_tool") {
		t.Fatal("unknown tool from resume history mounted")
	}
	// Duplicate restore or repeated ensure must not duplicate schema entries.
	fresh.ensureSearchedToolsMounted()
	count := 0
	for _, d := range fresh.Tools {
		if d.Function.Name == "mcp__demo__echo" {
			count++
		}
	}
	if count != 1 {
		t.Fatalf("searched tool duplicated in wire tools: count=%d", count)
	}

	// /clear path resets searchedDeferred and removes temporary schemas from wire tools.
	fresh.ResetSearchedTools()
	if fresh.isSearchedDeferred("mcp__demo__echo") || toolOffered(fresh.Tools, "mcp__demo__echo") {
		t.Fatal("ResetSearchedTools leaked searched schema after clear")
	}
	if len(fresh.Tools) != len(deferredSearchConfig(t, root).Tools) {
		t.Fatal("wire tools length did not return to base after clear")
	}
}

func TestMountSearchedToolsDefaultsOffAndOptsIn(t *testing.T) {
	root := t.TempDir()

	// Omitted (nil) defaults to disabled: full schema on tool_search, immutable wire tools.
	omitted := deferredSearchConfig(t, root)
	res, err := omitted.searchDeferredTools(`{"query":"mcp__demo__echo"}`)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(res.Text, `"parameters"`) || strings.Contains(res.Text, "mounted") {
		t.Fatalf("omitted mountSearchedTools should return full schema, got %q", res.Text)
	}
	if toolOffered(omitted.Tools, "mcp__demo__echo") || toolOffered(omitted.toolsSnapshot(), "mcp__demo__echo") {
		t.Fatal("omitted mountSearchedTools mounted searched tool into wire tools")
	}
	if !omitted.isSearchedDeferred("mcp__demo__echo") {
		t.Fatal("omitted mountSearchedTools did not record searched tool")
	}

	// Explicit false behaves the same as omitted.
	off := false
	explicitFalse := deferredSearchConfig(t, root)
	explicitFalse.MountSearchedTools = &off
	res, err = explicitFalse.searchDeferredTools(`{"query":"mcp__demo__echo"}`)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(res.Text, `"parameters"`) || toolOffered(explicitFalse.Tools, "mcp__demo__echo") {
		t.Fatalf("explicit false should not mount searched tool: result=%q tools=%v", res.Text, toolNamesOf(explicitFalse.Tools))
	}

	// Explicit true opts in: compact result and mounted schema on wire.
	explicitTrue := enableSearchedToolMounting(deferredSearchConfig(t, root))
	res, err = explicitTrue.searchDeferredTools(`{"query":"mcp__demo__echo"}`)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(res.Text, `"parameters"`) || !strings.Contains(res.Text, "mounted") {
		t.Fatalf("explicit true should return compact mounted result, got %q", res.Text)
	}
	if !toolOffered(explicitTrue.Tools, "mcp__demo__echo") {
		t.Fatalf("explicit true did not mount searched tool: %v", toolNamesOf(explicitTrue.Tools))
	}
}

func TestSearchedToolsRestoredWithMountingOffReemitSchema(t *testing.T) {
	root := t.TempDir()
	// Session was compacted while mounting was enabled.
	old := enableSearchedToolMounting(deferredSearchConfig(t, root))
	old.ContextLimit = 64000
	old.CompactHistory = func(context.Context, []llm.Message) (string, llm.Usage, error) {
		return "summary body", llm.Usage{}, nil
	}
	res, err := old.searchDeferredTools(`{"query":"mcp__demo__echo"}`)
	if err != nil {
		t.Fatal(err)
	}
	history := []llm.Message{
		{Role: "user", Kind: "task", Content: "use echo"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{budgetCall("s1", tools.ToolSearchTool, `{"query":"mcp__demo__echo"}`)}},
		{Role: "tool", ToolCallID: "s1", Content: res.Text},
	}
	compacted, _, err := old.Compact(context.Background(), history)
	if err != nil {
		t.Fatalf("Compact failed: %v", err)
	}
	for _, m := range compacted {
		if strings.Contains(m.Content, `"properties"`) {
			t.Fatalf("compacted history unexpectedly kept tool schema: %+v", m)
		}
	}

	// Resume with mounting omitted (default off): restored tool is searched but not mounted.
	fresh := deferredSearchConfig(t, root)
	fresh.RestoreSearchedTools(compacted)
	fresh.DoomLoopThreshold = 100
	fresh.MaxFailedFixAttempts = 100
	if !fresh.isSearchedDeferred("mcp__demo__echo") {
		t.Fatal("RestoreSearchedTools did not record searched tool with mounting off")
	}
	if toolOffered(fresh.Tools, "mcp__demo__echo") || toolOffered(fresh.toolsSnapshot(), "mcp__demo__echo") {
		t.Fatal("RestoreSearchedTools mounted tool despite mountSearchedTools default off")
	}

	srv, reqs := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("d1", "mcp__demo__echo", `{"text":"direct-off"}`)
		case 1:
			return 200, toolCallSSE("p1", tools.ToolCallTool, `{"name":"mcp__demo__echo","arguments":{}}`)
		case 2:
			return 200, toolCallSSE("p2", tools.ToolCallTool, `{"name":"mcp__demo__echo","arguments":{"text":"proxy-ok"}}`)
		default:
			return 200, textSSE("done")
		}
	})
	defer srv.Close()
	fresh.Client = &llm.Client{API: "chat", APIKey: "k", Model: "m", BaseURL: srv.URL, MaxTokens: 128}
	fresh.MaxSteps = 6
	nextHist := append(append([]llm.Message{}, compacted...), llm.Message{Role: "user", Kind: "task", Content: "call echo"})
	text, _, err := fresh.Run(context.Background(), nextHist)
	if err != nil || text != "done" || len(*reqs) != 4 {
		t.Fatalf("Run = (%q, %v) requests=%d", text, err, len(*reqs))
	}

	for i, r := range *reqs {
		if toolOffered(decodeChatRequest(t, r.body).Tools, "mcp__demo__echo") {
			t.Fatalf("request %d wire tools mounted searched tool with mounting off", i)
		}
	}
	req1 := decodeChatRequest(t, (*reqs)[1].body)
	d1Result := toolResultContent(t, req1, "d1")
	if !strings.Contains(d1Result, "mountSearchedTools is disabled") || !strings.Contains(d1Result, "tool_call") ||
		!strings.Contains(d1Result, `"properties":{"text":{"type":"string"}}`) || !strings.Contains(d1Result, `"required":["text"]`) {
		t.Fatalf("direct-call denial with mounting off missing schema guidance: %q", d1Result)
	}
	req2 := decodeChatRequest(t, (*reqs)[2].body)
	p1Result := toolResultContent(t, req2, "p1")
	if !strings.Contains(p1Result, "invalid") || !strings.Contains(p1Result, `"properties":{"text"`) || !strings.Contains(p1Result, `"required":["text"]`) {
		t.Fatalf("invalid proxy arguments with mounting off missing schema guidance: %q", p1Result)
	}
	req3 := decodeChatRequest(t, (*reqs)[3].body)
	p2Result := toolResultContent(t, req3, "p2")
	for _, forbidden := range []string{"has not been loaded via tool_search", "became available", "mountSearchedTools is disabled"} {
		if strings.Contains(p2Result, forbidden) {
			t.Fatalf("valid proxy call to restored tool still gated (%q): %q", forbidden, p2Result)
		}
	}
}

func TestRequestToolGateFailsClosedWithoutSnapshot(t *testing.T) {
	c := deferredSearchConfig(t, t.TempDir())
	c.recordSearchedDeferred([]string{"mcp__demo__echo"})
	tr := &taskRun{c: c}
	if tr.toolCallAllowedInRequest("read", `{}`) {
		t.Fatal("direct tool call allowed without request snapshot")
	}
	if tr.toolCallAllowedInRequest(tools.ToolCallTool, `{"name":"mcp__demo__echo","arguments":{"text":"x"}}`) {
		t.Fatal("proxy tool call allowed without request snapshot")
	}
	if tr.proxyTargetAllowedInRequest("mcp__demo__echo") {
		t.Fatal("proxy target allowed without request snapshot")
	}

	tr.requestTools = &requestToolSnapshot{
		defs:     map[string]bool{"read": true, tools.ToolCallTool: true},
		searched: map[string]bool{"mcp__demo__echo": true},
	}
	if !tr.toolCallAllowedInRequest("read", `{}`) {
		t.Fatal("snapshotted eager direct call rejected")
	}
	if !tr.proxyTargetAllowedInRequest("mcp__demo__echo") {
		t.Fatal("snapshotted searched proxy target rejected")
	}
	if !tr.toolCallAllowedInRequest(tools.ToolCallTool, `{"name":"mcp__demo__echo","arguments":{"text":"x"}}`) {
		t.Fatal("snapshotted searched proxy call rejected")
	}
	if tr.proxyTargetAllowedInRequest("unknown") {
		t.Fatal("unknown proxy target allowed")
	}
}
