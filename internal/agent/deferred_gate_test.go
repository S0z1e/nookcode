package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"testing"

	"nook/internal/approvalmode"
	"nook/internal/llm"
	"nook/internal/tools"
)

// deferredGateConfig partitions tools with a minimal core so todo_write and
// the fake MCP echo tool land in the deferred registry.
func deferredGateConfig(t *testing.T, root string) *Config {
	t.Helper()
	all := append(ToolDefs(), llm.Tool("mcp__demo__echo", "Echo text back from demo MCP server.", `{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}`))
	eager, deferred := PartitionDeferredToolsWithCore(all, []string{"read", "glob"}, nil)
	return &Config{Exec: &tools.Executor{Root: root}, Tools: eager, DeferredTools: deferred, Mode: approvalmode.Auto, MaxSteps: 10}
}

func twoToolCallSSE(id1, name1, args1, id2, name2, args2 string) string {
	quote := func(s string) string { b, _ := json.Marshal(s); return string(b) }
	var sb strings.Builder
	fmt.Fprintf(&sb, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":%s,\"function\":{\"name\":%s,\"arguments\":%s}},{\"index\":1,\"id\":%s,\"function\":{\"name\":%s,\"arguments\":%s}}]}}]}\n\n",
		quote(id1), quote(name1), quote(args1), quote(id2), quote(name2), quote(args2))
	sb.WriteString("data: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}\n\n")
	sb.WriteString("data: [DONE]\n\n")
	return sb.String()
}

func TestUnsearchedDeferredRejectedDirectAndProxy(t *testing.T) {
	c := deferredGateConfig(t, t.TempDir())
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
	c.Client = &llm.Client{API: "chat", APIKey: "k", Model: "m", BaseURL: srv.URL, MaxTokens: 128}

	text, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "test"}})
	if err != nil || text != "done" || len(*reqs) != 3 {
		t.Fatalf("Run = (%q, %v) requests=%d", text, err, len(*reqs))
	}
	if !strings.Contains((*reqs)[1].body, "has not been loaded via tool_search") ||
		!strings.Contains((*reqs)[2].body, "has not been loaded via tool_search") {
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

func TestToolSearchUnlocksProxyInNextRequestOnly(t *testing.T) {
	c := deferredGateConfig(t, t.TempDir())
	todoArgs := `{"name":"todo_write","arguments":{"todos":[{"content":"ship gate","status":"in_progress"}]}}`
	srv, reqs := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			// Same response: search + proxy call. The proxy call must still
			// be rejected; the model had not seen the schema when writing it.
			return 200, twoToolCallSSE("s1", tools.ToolSearchTool, `{"query":"todo_write"}`, "p1", tools.ToolCallTool, todoArgs)
		case 1:
			return 200, toolCallSSE("p2", tools.ToolCallTool, todoArgs)
		case 2:
			return 200, textSSE("finished")
		default:
			return 500, "{}"
		}
	})
	c.Client = &llm.Client{API: "chat", APIKey: "k", Model: "m", BaseURL: srv.URL, MaxTokens: 128}

	text, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "search then call"}})
	if err != nil || text != "finished" || len(*reqs) != 3 {
		t.Fatalf("Run = (%q, %v) requests=%d", text, err, len(*reqs))
	}
	// Request 2 carries both the search schema and the same-batch rejection.
	if !strings.Contains((*reqs)[1].body, "has not been loaded via tool_search") {
		t.Fatalf("same-batch tool_call was not rejected: %s", (*reqs)[1].body)
	}
	// Request 3 carries the successful todo_write result, not a rejection,
	// and the wire tools never grew (no mounting).
	if strings.Count((*reqs)[2].body, "has not been loaded via tool_search") != 1 {
		t.Fatalf("searched proxy call in next request was rejected: %s", (*reqs)[2].body)
	}
	var secondPayload struct {
		Tools []llm.ToolDef `json:"tools"`
	}
	if err := json.Unmarshal([]byte((*reqs)[1].body), &secondPayload); err != nil {
		t.Fatal(err)
	}
	if toolOffered(secondPayload.Tools, "todo_write") {
		t.Fatal("searched tool was mounted onto wire tools; gate-only salvage must not mount")
	}
	if !c.searchedDeferredSnapshot()["todo_write"] {
		t.Fatal("todo_write not recorded as searched")
	}
}

func TestSearchedDeferredLimitReloadClearAndReset(t *testing.T) {
	c := &Config{DeferredTools: []llm.ToolDef{
		llm.Tool("mcp__a__one", "First demo tool.", `{"type":"object"}`),
		llm.Tool("mcp__a__two", "Second demo tool.", `{"type":"object"}`),
	}}
	if res, pending, err := c.searchDeferredTools(`{"query":"demo","limit":1}`); err != nil {
		t.Fatal(err)
	} else {
		c.commitSearched(pending, res.Text)
	}
	snap := c.searchedDeferredSnapshot()
	if len(snap) != 1 {
		t.Fatalf("searched set = %v, want exactly the one returned schema", snap)
	}
	// Registry replacement (ReloadPlugins) clears the whole set, even
	// for a same-name tool that stays deferred: its schema may have
	// changed, so it must be searched again before tool_call unlocks it.
	searchedName := ""
	for name := range snap {
		searchedName = name
	}
	c.ReplaceToolRegistry(nil, []llm.ToolDef{
		llm.Tool(searchedName, "Demo tool with a changed schema.", `{"type":"object","properties":{"other":{"type":"string"}}}`),
	}, "")
	if len(c.searchedDeferredSnapshot()) != 0 {
		t.Fatal("registry replacement kept searched entry for same-name tool with changed schema")
	}
	if c.isSearchedDeferred(searchedName) {
		t.Fatal("changed-schema tool still unlocked after reload")
	}
	// Reset clears the set.
	c.recordSearchedDeferred([]string{"mcp__a__one"})
	c.ResetSessionState()
	if len(c.searchedDeferredSnapshot()) != 0 {
		t.Fatal("ResetSessionState kept searched set")
	}
}

// A mid-turn reload that swaps a tool from eager to deferred at equal
// slice counts must rebuild the index: the count-keyed cache used to
// keep believing the tool was eager and let direct calls bypass the
// gate.
func TestToolIndexRebuildsOnEqualCountPartitionSwap(t *testing.T) {
	eager := []llm.ToolDef{llm.Tool("alpha", "Alpha.", `{"type":"object"}`)}
	deferred := []llm.ToolDef{llm.Tool("beta", "Beta.", `{"type":"object"}`)}
	c := &Config{Tools: eager, DeferredTools: deferred}
	tr := &taskRun{c: c}
	if !tr.isEagerTool("alpha") || tr.isEagerTool("beta") || !tr.isDeferredTool("beta") {
		t.Fatal("initial partition indexed wrong")
	}
	// Swap partitions; both counts stay 1.
	c.ReplaceToolRegistry(deferred, eager, "")
	if tr.isEagerTool("alpha") || !tr.isDeferredTool("alpha") {
		t.Fatal("index kept alpha eager after equal-count partition swap")
	}
	if !tr.isEagerTool("beta") || tr.isDeferredTool("beta") {
		t.Fatal("index kept beta deferred after equal-count partition swap")
	}
	// Same partition, changed schema: validation must use the new schema.
	c.ReplaceToolRegistry(nil, []llm.ToolDef{
		llm.Tool("alpha", "Alpha.", `{"type":"object","properties":{"n":{"type":"number"}},"required":["n"]}`),
	}, "")
	if err := tr.validateToolArgs("alpha", `{"n":"not-a-number"}`); err == nil {
		t.Fatal("validateToolArgs used stale schema after registry replacement")
	}
}

// Reload racing a running turn's searches and gate checks must be
// race-clean and never leave a searched entry for a replaced registry
// visible to the gate's live check once the reload has completed.
func TestToolRegistryReloadConcurrentWithSearchAndGate(t *testing.T) {
	mk := func(desc string) []llm.ToolDef {
		return []llm.ToolDef{llm.Tool("mcp__demo__echo", desc, `{"type":"object","properties":{"text":{"type":"string"}}}`)}
	}
	c := &Config{DeferredTools: mk("Echo demo.")}
	tr := &taskRun{c: c, searchedAtRequest: map[string]bool{}}
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(n int) {
			defer wg.Done()
			for j := 0; j < 50; j++ {
				switch n % 4 {
				case 0:
					c.ReplaceToolRegistry(nil, mk("Echo demo, reloaded."), "")
				case 1:
					res, pending, _ := c.searchDeferredTools(`{"query":"echo","limit":1}`)
					c.commitSearched(pending, res.Text)
				case 2:
					_ = tr.isDeferredTool("mcp__demo__echo")
					_ = c.isSearchedDeferred("mcp__demo__echo")
					_ = c.searchedDeferredSnapshot()
				case 3:
					_ = c.eagerTools()
					_ = c.deferredTools()
					_ = c.systemPrompt()
				}
			}
		}(i)
	}
	wg.Wait()
	c.ReplaceToolRegistry(nil, mk("Echo demo, final."), "")
	if c.isSearchedDeferred("mcp__demo__echo") {
		t.Fatal("searched entry survived final registry replacement")
	}
}

// A broad search matching many large schemas must not return a result
// that prompt rendering truncates in the middle: schemas the model
// never saw must stay gated until searched specifically.
func TestToolSearchResultSizeCapOnlyRecordsVisibleSchemas(t *testing.T) {
	var defs []llm.ToolDef
	for i := 0; i < 20; i++ {
		defs = append(defs, llm.Tool(fmt.Sprintf("tool_%02d", i),
			"demo "+strings.Repeat("x", 4000), `{"type":"object"}`))
	}
	c := &Config{DeferredTools: defs}
	res, pending, err := c.searchDeferredTools(`{"query":"demo","limit":20}`)
	c.commitSearched(pending, res.Text)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Text) > toolResultMaxChars {
		t.Fatalf("search result %d chars exceeds tool-result cap %d", len(res.Text), toolResultMaxChars)
	}
	if !strings.Contains(res.Text, "more matching deferred tools omitted") {
		t.Fatalf("search result lacks omitted-count note: %.200s", res.Text)
	}
	snap := c.searchedDeferredSnapshot()
	if len(snap) == 0 || len(snap) >= 20 {
		t.Fatalf("searched set size = %d, want some but not all 20", len(snap))
	}
	omitted := ""
	for _, d := range defs {
		name := d.Function.Name
		if snap[name] {
			if !strings.Contains(res.Text, `"`+name+`"`) {
				t.Fatalf("searched tool %s not visible in result", name)
			}
		} else if omitted == "" {
			omitted = name
		}
	}
	if omitted == "" {
		t.Fatal("no omitted tool found")
	}
	// The omitted tool stays gated: neither the request snapshot nor
	// the live searched set contains it, so denyUnloadedProxyTarget
	// rejects it (covered end-to-end by the gate tests above).
	if snap[omitted] || c.isSearchedDeferred(omitted) {
		t.Fatalf("omitted tool %s was recorded as searched", omitted)
	}
	// A specific search loads it.
	if res, pending, err := c.searchDeferredTools(fmt.Sprintf(`{"query":%q}`, omitted)); err != nil {
		t.Fatal(err)
	} else {
		c.commitSearched(pending, res.Text)
	}
	if !c.isSearchedDeferred(omitted) {
		t.Fatalf("specific search did not record %s", omitted)
	}
}
