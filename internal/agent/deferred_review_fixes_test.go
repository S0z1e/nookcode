package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"testing"

	"nook/internal/llm"
	"nook/internal/tools"
)

type testToolCall struct {
	id, name, args string
}

func multiToolCallSSE(calls ...testToolCall) string {
	quote := func(s string) string { b, _ := json.Marshal(s); return string(b) }
	var sb strings.Builder
	for i, c := range calls {
		fmt.Fprintf(&sb, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":%s,\"function\":{\"name\":%s,\"arguments\":%s}}]}}]}\n\n",
			i, quote(c.id), quote(c.name), quote(c.args))
	}
	sb.WriteString("data: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}\n\n")
	sb.WriteString("data: [DONE]\n\n")
	return sb.String()
}

type decodedChatRequest struct {
	Tools    []llm.ToolDef `json:"tools"`
	Messages []llm.Message `json:"messages"`
}

func decodeChatRequest(t *testing.T, body string) decodedChatRequest {
	t.Helper()
	var req decodedChatRequest
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatalf("decode request: %v", err)
	}
	return req
}

func toolResultContent(t *testing.T, req decodedChatRequest, callID string) string {
	t.Helper()
	for i := len(req.Messages) - 1; i >= 0; i-- {
		m := req.Messages[i]
		if m.Role == "tool" && m.ToolCallID == callID {
			return m.Content
		}
	}
	t.Fatalf("no tool result for call id %q", callID)
	return ""
}

func assertSlimSearchResult(t *testing.T, content string, wantMounted bool) {
	t.Helper()
	var entries []struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters"`
		Note        string          `json:"note"`
	}
	if err := json.Unmarshal([]byte(content), &entries); err != nil {
		t.Fatalf("decode tool_search result %q: %v", content, err)
	}
	if len(entries) != 1 || entries[0].Name != "mcp__demo__echo" || entries[0].Description == "" {
		t.Fatalf("unexpected tool_search result: %+v", entries)
	}
	if wantMounted {
		if len(entries[0].Parameters) != 0 {
			t.Fatalf("mounted tool_search result repeats parameters: %s", content)
		}
		if !strings.Contains(entries[0].Note, "mounted") {
			t.Fatalf("mounted tool_search result missing mounting note: %s", content)
		}
		return
	}
	if len(entries[0].Parameters) == 0 {
		t.Fatalf("unmounted tool_search result missing parameters: %s", content)
	}
	if !strings.Contains(entries[0].Note, "tool_call") {
		t.Fatalf("unmounted tool_search result missing tool_call note: %s", content)
	}
}

func TestDeferredSameResponseGateSnapshot(t *testing.T) {
	for _, mount := range []bool{true, false} {
		name := "mount"
		if !mount {
			name = "no-mount"
		}
		t.Run(name, func(t *testing.T) {
			root := t.TempDir()
			c := deferredSearchConfig(t, root)
			c.DoomLoopThreshold = 100
			c.MaxFailedFixAttempts = 100
			if mount {
				enabled := true
				c.MountSearchedTools = &enabled
			}
			srv, reqs := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
				if mount {
					switch i {
					case 0:
						return 200, multiToolCallSSE(
							testToolCall{"s1", tools.ToolSearchTool, `{"query":"mcp__demo__echo"}`},
							testToolCall{"d1", "mcp__demo__echo", `{"text":"same-response"}`},
							testToolCall{"q1", tools.ToolCallTool, `{"name":"mcp__demo__echo","arguments":{"text":"same-response-proxy"}}`},
						)
					case 1:
						return 200, toolCallSSE("d2", "mcp__demo__echo", `{"text":"next-request"}`)
					case 2:
						return 200, textSSE("finished")
					default:
						return 500, "{}"
					}
				}
				switch i {
				case 0:
					return 200, multiToolCallSSE(
						testToolCall{"s1", tools.ToolSearchTool, `{"query":"mcp__demo__echo"}`},
						testToolCall{"d1", "mcp__demo__echo", `{"text":"same-response"}`},
						testToolCall{"q1", tools.ToolCallTool, `{"name":"mcp__demo__echo","arguments":{"text":"same-response-proxy"}}`},
					)
				case 1:
					return 200, toolCallSSE("d2", "mcp__demo__echo", `{"text":"next-direct"}`)
				case 2:
					return 200, toolCallSSE("p1", tools.ToolCallTool, `{"name":"mcp__demo__echo","arguments":{"text":"next-proxy"}}`)
				case 3:
					return 200, textSSE("finished")
				default:
					return 500, "{}"
				}
			})
			defer srv.Close()
			c.Client = &llm.Client{API: "chat", APIKey: "k", Model: "m", BaseURL: srv.URL, MaxTokens: 128}

			text, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "same batch search then call"}})
			if err != nil || text != "finished" {
				t.Fatalf("Run = (%q, %v)", text, err)
			}
			wantReqs := 3
			if !mount {
				wantReqs = 4
			}
			if len(*reqs) != wantReqs {
				t.Fatalf("requests = %d, want %d", len(*reqs), wantReqs)
			}

			req0 := decodeChatRequest(t, (*reqs)[0].body)
			if toolOffered(req0.Tools, "mcp__demo__echo") {
				t.Fatal("searched tool present on request 0 wire tools")
			}
			req1 := decodeChatRequest(t, (*reqs)[1].body)
			if got := toolOffered(req1.Tools, "mcp__demo__echo"); got != mount {
				t.Fatalf("request 1 has searched tool = %v, want %v", got, mount)
			}
			assertSlimSearchResult(t, toolResultContent(t, req1, "s1"), mount)
			d1Result := toolResultContent(t, req1, "d1")
			if !strings.Contains(d1Result, "became available after this request started") || !strings.Contains(d1Result, "next request") {
				t.Fatalf("same-response direct call was not rejected with next-request guidance: %q", d1Result)
			}
			q1Result := toolResultContent(t, req1, "q1")
			if !strings.Contains(q1Result, "became available after this request started") || !strings.Contains(q1Result, "next request") {
				t.Fatalf("same-response proxy call was not rejected with next-request guidance: %q", q1Result)
			}

			if mount {
				req2 := decodeChatRequest(t, (*reqs)[2].body)
				d2Result := toolResultContent(t, req2, "d2")
				for _, forbidden := range []string{"not loaded via tool_search", "became available", "mountSearchedTools"} {
					if strings.Contains(d2Result, forbidden) {
						t.Fatalf("next-request direct call still gated (%q): %q", forbidden, d2Result)
					}
				}
				return
			}

			req2 := decodeChatRequest(t, (*reqs)[2].body)
			if toolOffered(req2.Tools, "mcp__demo__echo") {
				t.Fatal("mountSearchedTools=false changed wire tools after tool_search")
			}
			d2Result := toolResultContent(t, req2, "d2")
			if !strings.Contains(d2Result, "mountSearchedTools is disabled") || !strings.Contains(d2Result, "tool_call") {
				t.Fatalf("direct call with mounting disabled missing proxy guidance: %q", d2Result)
			}
			if !strings.Contains(d2Result, `"properties":{"text"`) || !strings.Contains(d2Result, `"required":["text"]`) {
				t.Fatalf("direct call with mounting disabled missing schema guidance: %q", d2Result)
			}
			req3 := decodeChatRequest(t, (*reqs)[3].body)
			if toolOffered(req3.Tools, "mcp__demo__echo") {
				t.Fatal("mountSearchedTools=false mounted searched tool on later request")
			}
			p1Result := toolResultContent(t, req3, "p1")
			for _, forbidden := range []string{"not loaded via tool_search", "became available", "mountSearchedTools is disabled"} {
				if strings.Contains(p1Result, forbidden) {
					t.Fatalf("proxy call to searched tool still gated (%q): %q", forbidden, p1Result)
				}
			}
		})
	}
}

func TestSubtaskToolsetUsesBaseToolsOnlyForMainParity(t *testing.T) {
	all := append(ToolDefs(), llm.Tool("mcp__demo__echo", "Echo text back from demo MCP server.", `{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}`))
	base, deferred := PartitionDeferredToolsWithCore(all, nil, nil)
	for _, name := range []string{"lsp", "apply_patch", "memory"} {
		if !toolOffered(deferred, name) {
			t.Fatalf("test precondition: %q is not deferred", name)
		}
		if toolOffered(base, name) {
			t.Fatalf("test precondition: %q should not be a base tool", name)
		}
	}
	c := &Config{DeferredTools: deferred}
	c.SetBaseTools(base)
	for _, name := range []string{"lsp", "apply_patch", "memory"} {
		if toolOffered(c.Tools, name) {
			t.Fatalf("fresh parent wire tools already include deferred %q", name)
		}
	}

	reviewer, _, _ := subtaskToolsAndPrompt(delegateProfileReviewer, false, c.subtaskOfferedTools())
	for _, name := range []string{"read", "grep", "glob"} {
		if !toolOffered(reviewer, name) {
			t.Fatalf("reviewer missing %q before any parent search: %v", name, toolNameList(reviewer))
		}
	}
	for _, name := range []string{"lsp", "apply_patch", "memory", "mcp__demo__echo"} {
		if toolOffered(reviewer, name) {
			t.Fatalf("reviewer gained deferred tool %q beyond base tools: %v", name, toolNameList(reviewer))
		}
	}
	coder, _, _ := subtaskToolsAndPrompt(delegateProfileCoder, true, c.subtaskOfferedTools())
	for _, name := range []string{"read", "write", "edit", "bash", "grep", "glob"} {
		if !toolOffered(coder, name) {
			t.Fatalf("coder missing %q before any parent search: %v", name, toolNameList(coder))
		}
	}
	for _, name := range []string{"lsp", "apply_patch", "memory", "mcp__demo__echo"} {
		if toolOffered(coder, name) {
			t.Fatalf("coder gained deferred tool %q beyond base tools: %v", name, toolNameList(coder))
		}
	}
	beforeReviewer, beforeCoder := toolNameList(reviewer), toolNameList(coder)

	// Parent searches the deferred tools: mounted parent state changes, child tools do not.
	enabled := true
	c.MountSearchedTools = &enabled
	c.recordSearchedDeferred([]string{"lsp", "apply_patch", "memory"})
	if !toolOffered(c.Tools, "lsp") || !toolOffered(c.Tools, "apply_patch") || !toolOffered(c.Tools, "memory") {
		t.Fatal("test precondition: parent search did not mount deferred tools")
	}
	afterReviewer, _, _ := subtaskToolsAndPrompt(delegateProfileReviewer, false, c.subtaskOfferedTools())
	afterCoder, _, _ := subtaskToolsAndPrompt(delegateProfileCoder, true, c.subtaskOfferedTools())
	if !equalStrings(beforeReviewer, toolNameList(afterReviewer)) || !equalStrings(beforeCoder, toolNameList(afterCoder)) {
		t.Fatalf("parent search history changed child tool sets: reviewer %v -> %v, coder %v -> %v",
			beforeReviewer, toolNameList(afterReviewer), beforeCoder, toolNameList(afterCoder))
	}
	for _, name := range []string{"lsp", "apply_patch", "memory"} {
		if toolOffered(afterReviewer, name) || toolOffered(afterCoder, name) {
			t.Fatalf("child gained parent-searched deferred tool %q", name)
		}
	}
}

func TestEnsureToolIndexRefreshesWhenToolsRenamedAtSameLength(t *testing.T) {
	c := &Config{DeferredTools: []llm.ToolDef{llm.Tool("deferred_alpha", "alpha", `{"type":"object"}`)}}
	c.SetBaseTools([]llm.ToolDef{llm.Tool("base_alpha", "alpha", `{"type":"object"}`)})
	tr := &taskRun{c: c}
	tr.ensureToolIndex()
	if !tr.isEagerTool("base_alpha") || tr.isEagerTool("base_beta") {
		t.Fatal("initial eager index mismatch")
	}
	if _, ok := tr.deferredSchemas["deferred_alpha"]; !ok {
		t.Fatal("initial deferred index missing deferred_alpha")
	}

	// Same slice length, different tool name: length-only cache invalidation would stay stale.
	c.SetBaseTools([]llm.ToolDef{llm.Tool("base_beta", "beta", `{"type":"object"}`)})
	tr.ensureToolIndex()
	if tr.isEagerTool("base_alpha") || !tr.isEagerTool("base_beta") {
		t.Fatal("eager index stayed stale after same-length tool rename")
	}
	c.SetDeferredTools([]llm.ToolDef{llm.Tool("deferred_beta", "beta", `{"type":"object"}`)})
	tr.ensureToolIndex()
	if _, ok := tr.deferredSchemas["deferred_alpha"]; ok {
		t.Fatal("deferred index stayed stale after same-length tool rename")
	}
	if _, ok := tr.deferredSchemas["deferred_beta"]; !ok {
		t.Fatal("deferred index missing deferred_beta after rename")
	}
}

func TestConcurrentToolSetSnapshotsRace(t *testing.T) {
	baseA := []llm.ToolDef{llm.Tool("read", "read", `{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}`)}
	baseB := []llm.ToolDef{llm.Tool("grep", "grep", `{"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string"}},"required":["pattern"]}`)}
	deferredA := []llm.ToolDef{llm.Tool("lsp", "lsp", `{"type":"object"}`)}
	deferredB := []llm.ToolDef{llm.Tool("lsp", "lsp", `{"type":"object"}`), llm.Tool("memory", "memory", `{"type":"object"}`)}
	c := &Config{DeferredTools: deferredA}
	c.SetBaseTools(baseA)
	tr := &taskRun{c: c}

	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 100; i++ {
			if i%2 == 0 {
				c.SetBaseTools(baseA)
				c.SetDeferredTools(deferredA)
			} else {
				c.SetBaseTools(baseB)
				c.SetDeferredTools(deferredB)
			}
			c.recordSearchedDeferred([]string{"lsp"})
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 100; i++ {
			_ = c.toolsSnapshot()
			_ = c.deferredToolsSnapshot()
			_ = c.subtaskOfferedTools()
			_ = c.mountedToolsSnapshot()
			_ = c.validateArgs("lsp", `{}`)
			_ = tr.toolCallAllowedInRequest("read", `{}`)
			tr.ensureToolIndex()
			_ = tr.isEagerTool("read")
			_ = c.isSearchedDeferred("lsp")
		}
	}()
	wg.Wait()
}
