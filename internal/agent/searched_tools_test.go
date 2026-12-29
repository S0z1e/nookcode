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
	c := &Config{Exec: &tools.Executor{Root: root}, Tools: eager, DeferredTools: deferred, Mode: approvalmode.Auto, MaxSteps: 10}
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
	c := deferredSearchConfig(t, root)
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
	c.CompactGapPass = newBool(false)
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
	base := deferredSearchConfig(t, root)
	searchedRes, err := base.searchDeferredTools(`{"query":"mcp__demo__echo"}`)
	if err != nil {
		t.Fatal(err)
	}
	toolResText := searchedRes.Text

	fresh := deferredSearchConfig(t, root)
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
