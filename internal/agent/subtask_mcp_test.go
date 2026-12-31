package agent

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"

	"nook/internal/approvalmode"
	"nook/internal/llm"
	"nook/internal/subagents"
	"nook/internal/tools"
)

type fakeMCP struct {
	mu    sync.Mutex
	calls []string
	run   func(context.Context) (string, error)
}

func (f *fakeMCP) ServerTools(server string) []llm.ToolDef {
	if server != "db" && server != "mail" {
		return nil
	}
	return []llm.ToolDef{llm.Tool("mcp__"+server+"__query", "[mcp:"+server+"] query", `{"type":"object","properties":{}}`)}
}

func (f *fakeMCP) Has(name string) bool { return strings.HasPrefix(name, "mcp__") }

func (f *fakeMCP) Call(ctx context.Context, name, _ string) (string, error) {
	f.mu.Lock()
	f.calls = append(f.calls, name)
	f.mu.Unlock()
	return f.run(ctx)
}

func mcpConfig(t *testing.T, mcp *fakeMCP, servers []string, base string) *Config {
	t.Helper()
	c := subtaskConfig(t)
	c.Exec.MCP = mcp
	c.Tools = append(append(ToolDefs(), mcp.ServerTools("db")...), mcp.ServerTools("mail")...)
	c.SubagentTypes = []subagents.Type{{Name: "dba", Description: "db", Profile: "explore", Prompt: "DBA", Tools: []string{"read"}, MCPServers: servers}}
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: base, MaxTokens: 128}
	return c
}

const delegateDBA = `{"task":"query","context":"","agent":"dba"}`

func TestCustomAgentUsesOnlyListedMCPServers(t *testing.T) {
	mcp := &fakeMCP{run: func(context.Context) (string, error) {
		return "ROWS" + strings.Repeat("x", 2*maxMCPRelayBytes), nil
	}}
	srv, calls := scriptedServer(t, func(i int, _ scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("d1", tools.DelegateTool, delegateDBA)
		case 1:
			return 200, toolCallSSE("q1", "mcp__db__query", `{}`)
		case 2:
			return 200, toolCallSSE("q2", "mcp__mail__query", `{}`)
		case 3:
			return 200, textSSE("[done] queried")
		default:
			return 200, textSSE("parent done")
		}
	})
	defer srv.Close()
	c := mcpConfig(t, mcp, []string{"db", "offline"}, srv.URL)
	c.Mode = approvalmode.AskForApproval
	var asked, notices []string
	c.Ask = func(r ApprovalRequest) (bool, error) {
		asked = append(asked, r.ToolName)
		return true, nil
	}
	c.OnEvent = func(e Event) {
		if e.Kind == EventNotice {
			notices = append(notices, e.Text)
		}
	}
	if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "go"}}); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(childRequestTools(t, (*calls)[1].body), ","); got != "read,message_parent,mcp__db__query" {
		t.Fatalf("child tools = %s", got)
	}
	if got := strings.Join(mcp.calls, ","); got != "mcp__db__query" {
		t.Fatalf("parent ran %s", got)
	}
	if got := strings.Join(asked, ","); got != "mcp__db__query" {
		t.Fatalf("approvals = %s", got)
	}
	if !strings.Contains((*calls)[2].body, "ROWS") {
		t.Fatal("child did not get the MCP result")
	}
	if !strings.Contains(strings.Join(notices, "\n"), "offline") || !strings.Contains((*calls)[1].body, "offline") {
		t.Fatalf("unavailable server not reported: %v", notices)
	}
}

func TestSupervisorRefusesUngrantedMCPToolAndCapsOutput(t *testing.T) {
	mcp := &fakeMCP{run: func(context.Context) (string, error) {
		return strings.Repeat("界", maxMCPRelayBytes), errors.New("server offline")
	}}
	c := &Config{Exec: &tools.Executor{MCP: mcp}}
	h := investigationHost{parent: c, mcpAllowed: map[string]bool{"mcp__db__query": true}}
	r := <-h.callMCP(context.Background(), &mcpCall{Name: "mcp__mail__query", Args: "{}"})
	if r.Error == "" || len(mcp.calls) != 0 {
		t.Fatalf("ungranted call: reply=%+v calls=%v", r, mcp.calls)
	}
	r = <-h.callMCP(context.Background(), &mcpCall{Name: "mcp__db__query", Args: "{}"})
	if r.Error != "server offline" || len(r.Text) > maxMCPRelayBytes+64 || !strings.HasSuffix(r.Text, "[MCP output truncated]") {
		t.Fatalf("error=%q len=%d", r.Error, len(r.Text))
	}
}

func TestCancellingTurnCancelsChildMCPCall(t *testing.T) {
	started, cancelled := make(chan struct{}), make(chan struct{})
	mcp := &fakeMCP{run: func(ctx context.Context) (string, error) {
		close(started)
		<-ctx.Done()
		close(cancelled)
		return "", ctx.Err()
	}}
	srv, _ := scriptedServer(t, func(i int, _ scriptedRequest) (int, string) {
		if i == 0 {
			return 200, toolCallSSE("d1", tools.DelegateTool, delegateDBA)
		}
		return 200, toolCallSSE("q1", "mcp__db__query", `{}`)
	})
	defer srv.Close()
	c := mcpConfig(t, mcp, []string{"db"}, srv.URL)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() {
		<-started
		cancel()
	}()
	if _, _, err := c.Run(ctx, []llm.Message{{Role: "user", Content: "go"}}); err == nil {
		t.Fatal("expected the cancelled turn to fail")
	}
	<-cancelled
}

func childRequestTools(t *testing.T, body string) []string {
	t.Helper()
	var names []string
	for _, d := range decodeSubtaskRequest(t, body).Tools {
		names = append(names, d.Function.Name)
	}
	return names
}
