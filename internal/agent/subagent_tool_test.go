package agent

import (
	"context"
	"encoding/json"
	"strings"
	"sync"
	"testing"
	"time"

	"nook/internal/approvalmode"
	"nook/internal/llm"
	"nook/internal/tools"
)

func TestManageSubagents(t *testing.T) {
	c := &Config{}
	c.activeSubtasks.start(context.Background(), SubtaskStatus{InvocationID: "bg1", Background: true}, time.Time{})
	c.activeSubtasks.start(context.Background(), SubtaskStatus{InvocationID: "bg2", Background: true}, time.Time{})
	c.activeSubtasks.start(context.Background(), SubtaskStatus{InvocationID: "fg"}, time.Time{})

	res, err := c.manageSubagents(`{"action":"list"}`)
	if err != nil || !strings.Contains(res.Text, "bg1") || !strings.Contains(res.Text, "bg2") || strings.Contains(res.Text, `"fg"`) {
		t.Fatalf("list = %s err=%v", res.Text, err)
	}
	if _, err := c.manageSubagents(`{"action":"send","id":"bg1","message":"look at tests"}`); err != nil {
		t.Fatal(err)
	}
	if got := <-c.activeSubtasks.steerChannel("bg1"); got.User || !strings.Contains(got.Text, "look at tests") {
		t.Fatalf("queued = %+v, want an agent message", got)
	}
	for _, args := range []string{
		`{"action":"send","id":"fg","message":"x"}`,
		`{"action":"send","id":"nope","message":"x"}`,
		`{"action":"send","id":"bg1"}`,
		`{"action":"kill","id":"fg"}`,
		`{"action":"kill"}`,
		`{"action":"pause"}`,
	} {
		if _, err := c.manageSubagents(args); err == nil {
			t.Errorf("%s: expected an error", args)
		}
	}
	if res, err = c.manageSubagents(`{"action":"kill","id":"bg1"}`); err != nil || !strings.Contains(res.Text, "bg1") {
		t.Fatalf("kill = %s err=%v", res.Text, err)
	}
	if _, err := c.manageSubagents(`{"action":"send","id":"bg1","message":"x"}`); err == nil {
		t.Fatal("sent to a cancelled subtask")
	}
	if res, err = c.manageSubagents(`{"action":"kill","id":"all"}`); err != nil || !strings.Contains(res.Text, "bg2") || strings.Contains(res.Text, "fg") {
		t.Fatalf("kill all = %s err=%v", res.Text, err)
	}
}

func TestSubagentToolPolicy(t *testing.T) {
	if (&Config{}).ApprovalRequired(approvalmode.AskForApproval, ApprovalRequest{ToolName: tools.SubagentTool, Arguments: `{"action":"kill","id":"all"}`}) {
		t.Fatal("managing own subtasks must not prompt")
	}
	if !ToolAllowedInMode(ToolModePlan, tools.SubagentTool) {
		t.Fatal("plan mode must allow managing subtasks")
	}
	for name, defs := range map[string][]llm.ToolDef{
		"explore": investigationTools(ToolDefs()), "reviewer": reviewerTools(ToolDefs()), "coder": writableSubtaskTools(ToolDefs()),
	} {
		if toolOffered(defs, tools.SubagentTool) {
			t.Fatalf("%s child was offered the subagent tool", name)
		}
	}
}

// With deferred tools the call arrives through the tool_call proxy.
func TestSubagentToolThroughProxyKillsBackgroundChild(t *testing.T) {
	c := subtaskConfig(t)
	c.Tools, c.DeferredTools = PartitionDeferredTools(ToolDefs(), nil)
	if !toolOffered(c.DeferredTools, tools.SubagentTool) {
		t.Fatal("subagent should be a deferred tool")
	}
	release := make(chan struct{})
	defer close(release)
	var mu sync.Mutex
	leadSteps := 0
	var listed string
	srv, _ := scriptedServer(t, func(_ int, req scriptedRequest) (int, string) {
		if strings.Contains(req.body, "You started fresh") {
			select {
			case <-release:
			case <-req.ctx.Done():
			}
			return 200, textSSE("[done] late")
		}
		mu.Lock()
		defer mu.Unlock()
		leadSteps++
		proxy := func(name string, args map[string]any) string {
			b, _ := json.Marshal(map[string]any{"name": name, "arguments": args})
			return toolCallSSE(name+"-call", tools.ToolCallTool, string(b))
		}
		switch leadSteps {
		case 1:
			return 200, proxy(tools.DelegateTool, map[string]any{"task": "wait", "context": "", "background": true})
		case 2:
			return 200, proxy(tools.SubagentTool, map[string]any{"action": "kill", "id": "all"})
		default:
			listed = req.body
			return 200, textSSE("stopped")
		}
	})
	defer srv.Close()
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128}
	if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "go"}}); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(listed, "cancelled") {
		t.Fatalf("lead did not see the cancelled receipt: %s", listed)
	}
}
