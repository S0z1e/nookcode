package agent

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"strings"

	"nook/internal/llm"
	"nook/internal/subagents"
	"nook/internal/textutil"
)

// maxMCPRelayBytes bounds one MCP result sent to a child.
const maxMCPRelayBytes = 256 * 1024

// mcpCall is a child's request to run one MCP tool. MCP servers live in the
// parent process only.
type mcpCall struct {
	Name, Args string
}

type serverToolLister interface {
	ServerTools(server string) []llm.ToolDef
}

// parentTools is everything the parent can call, deferred tools included.
// One toolLists snapshot, so a concurrent reload cannot splice the eager
// list of one registry generation onto the deferred list of another.
func (c *Config) parentTools() []llm.ToolDef {
	eager, deferred := c.toolLists()
	return append(slices.Clone(eager), deferred...)
}

// agentMCPTools returns the tools of the servers the type names that the parent
// can call, and the servers that offer none.
func (c *Config) agentMCPTools(servers []string) (defs []llm.ToolDef, missing []string) {
	var lister serverToolLister
	if c.Exec != nil {
		lister, _ = c.Exec.MCP.(serverToolLister)
	}
	offered := c.parentTools()
	for _, server := range servers {
		n := len(defs)
		if lister != nil {
			for _, t := range lister.ServerTools(server) {
				if toolOffered(offered, t.Function.Name) {
					defs = append(defs, t)
				}
			}
		}
		if len(defs) == n {
			missing = append(missing, server)
		}
	}
	return defs, missing
}

// grantAgentMCP gives a child the MCP tools its agent type names.
func (c *Config) grantAgentMCP(s *investigationSpec, t *subagents.Type) {
	var missing []string
	s.MCPTools, missing = c.agentMCPTools(t.MCPServers)
	if len(missing) == 0 {
		return
	}
	note := "MCP server(s) with no available tools in this run: " + strings.Join(missing, ", ") + "."
	s.AgentPrompt = strings.TrimSpace(s.AgentPrompt + "\n\n" + note)
	c.emit(Event{Kind: EventNotice, NoticeLevel: "warning", Text: "Agent " + t.Name + ": " + note})
}

// callMCP runs a child's MCP call off the supervisor loop, so cancellation,
// follow-ups and events keep flowing. Only tools the supervisor granted to this
// child are run; the child's own list is not trusted.
func (h *investigationHost) callMCP(ctx context.Context, call *mcpCall) <-chan investigationReply {
	done := make(chan investigationReply, 1)
	if call == nil || !h.mcpAllowed[call.Name] || h.parent.Exec == nil || h.parent.Exec.MCP == nil {
		done <- investigationReply{Error: "this subtask was not granted that MCP tool"}
		return done
	}
	runner := h.parent.Exec.MCP
	name, args := call.Name, call.Args
	go func() {
		out, err := runner.Call(ctx, name, args)
		var r investigationReply
		r.Text = strings.ToValidUTF8(out, "\uFFFD")
		if len(r.Text) > maxMCPRelayBytes {
			r.Text = textutil.Prefix(r.Text, maxMCPRelayBytes) + "\n[MCP output truncated]"
		}
		if err != nil {
			r.Error = textutil.Prefix(strings.ToValidUTF8(err.Error(), "\uFFFD"), 4096)
		}
		done <- r
	}()
	return done
}

// mcpRelay is the child's MCPRunner: it forwards calls to the supervisor.
type mcpRelay struct {
	peer  *investigationPeer
	names map[string]bool
}

func (m mcpRelay) Has(name string) bool { return m.names[name] }

func (m mcpRelay) Call(ctx context.Context, name, argsJSON string) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if !json.Valid([]byte(argsJSON)) {
		return "", errors.New("MCP arguments are not valid JSON")
	}
	reply := m.peer.call(investigationRequest{Kind: "mcp_call", MCP: &mcpCall{Name: name, Args: argsJSON}})
	return reply.Text, reply.err()
}

func toolNames(defs []llm.ToolDef) map[string]bool {
	names := make(map[string]bool, len(defs))
	for _, d := range defs {
		names[d.Function.Name] = true
	}
	return names
}
