package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/subagents"
	"nook/internal/tools"
)

const leadMail = "[message from team member backend"

const delegateModels = `{"id":"reasoner","maxTokens":100,"input":["text"]},{"id":"reader-small","maxTokens":40,"input":["text"]},{"id":"reader-large","maxTokens":60,"input":["text"]}`

// A user-defined type on another model uses MCP in the background, messages the
// lead, and receives the lead's follow-up before it finishes.
func TestCustomAgentModelMCPBackgroundAndMessagesTogether(t *testing.T) {
	mcp := &fakeMCP{run: func(context.Context) (string, error) { return "users table", nil }}
	followUp := make(chan struct{})
	var once sync.Once
	var mu sync.Mutex
	childSteps, leadSteps := 0, 0
	var childModels []string
	var lastChildBody, childID string

	var c *Config
	srv, _ := scriptedServer(t, func(_ int, req scriptedRequest) (int, string) {
		if strings.Contains(req.body, "You started fresh") {
			mu.Lock()
			childSteps++
			n := childSteps
			childModels = append(childModels, req.model)
			lastChildBody = req.body
			mu.Unlock()
			switch n {
			case 1:
				return 200, toolCallSSE("q", "mcp__db__query", `{}`)
			case 2:
				return 200, toolCallSSE("s", tools.TeamSendTool, `{"to":"lead","body":"found the users table"}`)
			case 3:
				select {
				case <-followUp:
				case <-req.ctx.Done():
				}
				return 200, textSSE("[done] first answer")
			default:
				return 200, textSSE("[done] covered indexes")
			}
		}
		mu.Lock()
		defer mu.Unlock()
		leadSteps++
		switch {
		case leadSteps == 1:
			return 200, toolCallSSE("d", tools.DelegateTool, `{"task":"inspect the schema","context":"","agent":"dba","model":"reader-small","background":true,"member":"backend"}`)
		case strings.Contains(req.body, leadMail) && !strings.Contains(req.body, `"steered`) && childID == "":
			childID = c.Subtasks()[0].InvocationID
			args, _ := json.Marshal(map[string]any{"action": "steer", "id": childID, "message": "also check indexes"})
			return 200, toolCallSSE("m", tools.SubtaskTool, string(args))
		default:
			if childID != "" {
				once.Do(func() { close(followUp) })
			}
			return 200, textSSE("waiting")
		}
	})
	defer srv.Close()

	c = prepareParent(t, srv.URL)
	installInvestigationConfig(t, c.Exec.Root, globalConfig(providerJSON(srv.URL, "", delegateModels), ""), "")
	dir := filepath.Join(c.Exec.Root, ".agents", "agents")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	body := "---\ndescription: database checks\nprofile: explore\ntools: read\nmodel: reader-large\nmcpServers: db\n---\nDBA-PROMPT\n"
	if err := os.WriteFile(filepath.Join(dir, "dba.md"), []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	defs, errs := subagents.DiscoverForTrust(c.Exec.Root, true)
	if len(errs) != 0 {
		t.Fatal(errs)
	}
	c.SubagentTypes = defs
	c.Exec.MCP = mcp
	c.Tools = append(append(ToolDefs(), tools.TeamToolDefs()...), mcp.ServerTools("db")...)

	if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "go"}}); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(childModels) != 4 || childModels[0] != "reader-small" {
		t.Fatalf("child models = %v", childModels)
	}
	if !strings.Contains(lastChildBody, "DBA-PROMPT") || !strings.Contains(lastChildBody, "users table") || !strings.Contains(lastChildBody, "also check indexes") {
		t.Fatalf("last child request = %s", lastChildBody)
	}
	history, err := c.Session.Load()
	if err != nil {
		t.Fatal(err)
	}
	var receipt string
	for _, m := range history {
		if m.Role == "user" && m.Kind == session.SubtaskResultKind {
			receipt = m.Content
		}
	}
	if !strings.Contains(receipt, `"status":"completed"`) || !strings.Contains(receipt, "covered indexes") || strings.Contains(receipt, "not delivered") {
		t.Fatalf("receipt = %s", receipt)
	}
}
