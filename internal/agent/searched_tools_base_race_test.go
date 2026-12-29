package agent

import (
	"context"
	"encoding/json"
	"slices"
	"sync"
	"testing"

	"nook/internal/llm"
	"nook/internal/tools"
)

func TestCollectSearchedToolNamesSharedAcrossRestoreAndCompact(t *testing.T) {
	c := enableSearchedToolMounting(deferredSearchConfig(t, t.TempDir()))
	c.DeferredTools = append(c.DeferredTools,
		llm.Tool("mcp__demo__stat", "Stat demo.", `{"type":"object"}`),
		llm.Tool("mcp__demo__alpha", "Alpha demo.", `{"type":"object"}`),
	)
	history := []llm.Message{
		{Role: "assistant", ToolCalls: []llm.ToolCall{budgetCall("pre1", tools.ToolSearchTool, `{"query":"stat"}`)}},
		{Role: "tool", ToolCallID: "pre1", Content: `[{"name":"mcp__demo__stat"}]`},
		{Role: "__clear__"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{
			budgetCall("s1", tools.ToolSearchTool, `{"query":"echo"}`),
			budgetCall("s2", tools.ToolSearchTool, `{"query":"stat"}`),
			budgetCall("s3", tools.ToolSearchTool, `{"query":"fail"}`),
			budgetCall("s4", "read", `{"path":"x"}`),
		}},
		// Out-of-order results, duplicate names, an error result, and a non-search tool.
		{Role: "tool", ToolCallID: "s2", Content: `[{"name":"mcp__demo__stat"},{"name":"mcp__demo__alpha"}]`},
		{Role: "tool", ToolCallID: "s1", Content: `[{"name":"mcp__demo__echo"},{"name":"mcp__demo__echo"}]`},
		{Role: "tool", ToolCallID: "s3", ToolError: true, Content: `[{"name":"mcp__demo__stat"}]`},
		{Role: "tool", ToolCallID: "s4", Content: `[{"name":"mcp__demo__ghost_in_non_search"}]`},
		// Recorded metadata block also merges.
		{Role: "user", Kind: searchedToolsKind, Content: `["mcp__demo__echo","mcp__demo__alpha"]`},
		// Observation fallback when ToolCallID mapping is absent.
		{Role: "tool", ToolCallID: "orphan-search", Observation: &llm.ToolObservation{Tool: tools.ToolSearchTool}, Content: `[{"name":"mcp__demo__alpha"}]`},
	}

	got := collectSearchedToolNames(history)
	want := []string{"mcp__demo__alpha", "mcp__demo__echo", "mcp__demo__stat"} // pre-clear and failed/non-search entries excluded, sorted & deduped
	if !slices.Equal(got, want) {
		t.Fatalf("collectSearchedToolNames = %v, want %v", got, want)
	}

	// Path 1: compactSearchedToolsMessage on a fresh config (empty live set) must
	// encode the exact same set produced by collectSearchedToolNames.
	freshCompact := deferredSearchConfig(t, t.TempDir())
	freshCompact.DeferredTools = slices.Clone(c.DeferredTools)
	stMsg, ok := freshCompact.compactSearchedToolsMessage(history)
	if !ok {
		t.Fatal("compactSearchedToolsMessage returned false for searched history")
	}
	var fromCompact []string
	if err := json.Unmarshal([]byte(stMsg.Content), &fromCompact); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(fromCompact, got) {
		t.Fatalf("compactSearchedToolsMessage names = %v, want shared helper %v", fromCompact, got)
	}

	// Path 2: RestoreSearchedTools must mount the same names (filtered by current
	// DeferredTools availability).
	freshRestore := enableSearchedToolMounting(deferredSearchConfig(t, t.TempDir()))
	freshRestore.DeferredTools = slices.Clone(c.DeferredTools)
	freshRestore.RestoreSearchedTools(history)
	freshRestore.toolsMu.RLock()
	var restored []string
	for name := range freshRestore.searchedDeferred {
		restored = append(restored, name)
	}
	freshRestore.toolsMu.RUnlock()
	slices.Sort(restored)
	if !slices.Equal(restored, want) {
		t.Fatalf("RestoreSearchedTools restored = %v, want %v", restored, want)
	}
	if !toolOffered(freshRestore.toolsSnapshot(), "mcp__demo__echo") || !toolOffered(freshRestore.toolsSnapshot(), "mcp__demo__stat") {
		t.Fatal("RestoreSearchedTools did not mount shared names")
	}

	// Filtering by availability only affects Restore, while union of live set in
	// compactSearchedToolsMessage also works when live searches happened.
	c.recordSearchedDeferred([]string{"mcp__demo__alpha"})
	msg2, ok := c.compactSearchedToolsMessage(history)
	if !ok {
		t.Fatal("compactSearchedToolsMessage false on live searched tools")
	}
	var merged []string
	if err := json.Unmarshal([]byte(msg2.Content), &merged); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(merged, want) {
		t.Fatalf("compactSearchedToolsMessage union = %v, want %v", merged, want)
	}
}

func TestSetBaseToolsUnionsSearchedDeferredAndKeepsTeamTools(t *testing.T) {
	c := enableSearchedToolMounting(deferredSearchConfig(t, t.TempDir()))
	c.recordSearchedDeferred([]string{"mcp__demo__echo"})
	if !toolOffered(c.toolsSnapshot(), "mcp__demo__echo") {
		t.Fatal("precondition: echo not mounted")
	}

	// Build a replacement base list simulating plugin reload: drop a base tool,
	// add a new eager plugin tool, keep team tools.
	c.toolsMu.RLock()
	oldBase := slices.Clone(c.baseTools)
	c.toolsMu.RUnlock()
	var newBase []llm.ToolDef
	for _, d := range oldBase {
		if d.Function.Name != "read" {
			newBase = append(newBase, d)
		}
	}
	newBase = append(newBase, llm.Tool("plugin_y_eager", "New plugin eager tool", `{"type":"object"}`))
	newBase = append(newBase, tools.TeamToolDefs()...)

	c.SetBaseTools(newBase)
	snap := c.toolsSnapshot()
	if toolOffered(snap, "read") {
		t.Fatal("removed base tool read still present after SetBaseTools")
	}
	if !toolOffered(snap, "plugin_y_eager") {
		t.Fatal("new base tool plugin_y_eager missing after SetBaseTools")
	}
	if !toolOffered(snap, "mcp__demo__echo") {
		t.Fatal("searched deferred tool dropped by SetBaseTools")
	}
	for _, td := range tools.TeamToolDefs() {
		if !toolOffered(snap, td.Function.Name) {
			t.Fatalf("team tool %q missing after SetBaseTools", td.Function.Name)
		}
	}
	// Exact expected order: deduped newBase names followed by searched deferred in DeferredTools order.
	var wantNames []string
	seen := map[string]bool{}
	for _, d := range newBase {
		if !seen[d.Function.Name] {
			seen[d.Function.Name] = true
			wantNames = append(wantNames, d.Function.Name)
		}
	}
	for _, d := range c.DeferredTools {
		if c.isSearchedDeferred(d.Function.Name) && !seen[d.Function.Name] {
			seen[d.Function.Name] = true
			wantNames = append(wantNames, d.Function.Name)
		}
	}
	if got := toolNameList(snap); !slices.Equal(got, wantNames) {
		t.Fatalf("mounted order mismatch:\ngot  %v\nwant %v", got, wantNames)
	}
}

func TestEnsureSearchedToolsMountedBeforeBuildingCurrentRequestDefs(t *testing.T) {
	c := enableSearchedToolMounting(deferredSearchConfig(t, t.TempDir()))
	srv, reqs := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		return 200, textSSE("done")
	})
	defer srv.Close()
	c.Client = &llm.Client{API: "chat", APIKey: "k", Model: "m", BaseURL: srv.URL, MaxTokens: 128}
	if _, err := c.searchDeferredTools(`{"query":"mcp__demo__echo"}`); err != nil {
		t.Fatal(err)
	}
	// Simulate c.Tools temporarily missing an already-recorded searched tool so
	// ensureSearchedToolsMounted must repair it before defs are built.
	c.toolsMu.Lock()
	c.Tools = slices.Clone(c.baseTools)
	c.toolsMu.Unlock()
	if toolOffered(c.toolsSnapshot(), "mcp__demo__echo") {
		t.Fatal("precondition: c.Tools should have been perturbed")
	}

	history := []llm.Message{{Role: "user", Kind: "task", Content: "call echo"}}
	var total llm.Usage
	res, _, _, _, err := c.streamTurnStep(context.Background(), history, c.promptView(history), nil, &total)
	if err != nil || res.assistant.Content != "done" {
		t.Fatalf("streamTurnStep = (%q, %v)", res.assistant.Content, err)
	}
	if len(*reqs) != 1 {
		t.Fatalf("requests = %d, want 1", len(*reqs))
	}
	var payload struct {
		Tools []llm.ToolDef `json:"tools"`
	}
	if err := json.Unmarshal([]byte((*reqs)[0].body), &payload); err != nil {
		t.Fatal(err)
	}
	if !toolOffered(payload.Tools, "mcp__demo__echo") {
		t.Fatal("repaired searched tool missing from the very current request's wire tools")
	}
}

func TestSearchedToolsConcurrentMountAndDefsSnapshot(t *testing.T) {
	c := enableSearchedToolMounting(deferredSearchConfig(t, t.TempDir()))
	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		return 200, textSSE("ok")
	})
	defer srv.Close()
	c.Client = &llm.Client{API: "chat", APIKey: "k", Model: "m", BaseURL: srv.URL, MaxTokens: 128}

	base := c.toolsSnapshot()
	deferredNames := make([]string, 0, len(c.DeferredTools))
	for _, d := range c.DeferredTools {
		deferredNames = append(deferredNames, d.Function.Name)
	}
	if len(deferredNames) < 2 {
		t.Fatal("expected deferred tools available")
	}

	start := make(chan struct{})
	var wg sync.WaitGroup
	// Concurrent writers: recordSearchedDeferred + SetBaseTools.
	for w := 0; w < 4; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			<-start
			for i := 0; i < 40; i++ {
				name := deferredNames[(w+i)%len(deferredNames)]
				c.recordSearchedDeferred([]string{name})
				c.isSearchedDeferred(name)
				if i%10 == 0 {
					c.SetBaseTools(base)
				}
			}
		}(w)
	}
	// Concurrent request-defs snapshot readers + per-reader taskRun tool index.
	for r := 0; r < 4; r++ {
		wg.Add(1)
		go func(r int) {
			defer wg.Done()
			<-start
			tr := &taskRun{c: c}
			for i := 0; i < 50; i++ {
				defs := c.mountedToolsSnapshot()
				seen := map[string]bool{}
				for _, d := range defs {
					if seen[d.Function.Name] {
						t.Errorf("duplicate tool %q in mountedToolsSnapshot", d.Function.Name)
					}
					seen[d.Function.Name] = true
				}
				if _, err := json.Marshal(defs); err != nil {
					t.Errorf("marshal defs: %v", err)
				}
				_ = c.toolsSnapshot()
				_ = tr.isEagerTool("read")
			}
		}(r)
	}
	close(start)

	// Also run real request construction via streamTurnStep on this goroutine while
	// background recordSearchedDeferred mounts run concurrently.
	history := []llm.Message{{Role: "user", Kind: "task", Content: "hello"}}
	var total llm.Usage
	for i := 0; i < 10; i++ {
		if _, _, _, _, err := c.streamTurnStep(context.Background(), history, nil, nil, &total); err != nil {
			t.Fatalf("streamTurnStep failed during concurrent mounts: %v", err)
		}
	}
	wg.Wait()

	snap := c.toolsSnapshot()
	if len(snap) < len(base) {
		t.Fatalf("c.Tools shrank below baseTools: %d < %d", len(snap), len(base))
	}
	for i, d := range base {
		if snap[i].Function.Name != d.Function.Name {
			t.Fatalf("baseTools prefix order changed at %d: %s vs %s", i, snap[i].Function.Name, d.Function.Name)
		}
	}
}
