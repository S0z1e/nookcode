package agent

import (
	"encoding/json"
	"errors"
	"fmt"

	"nook/internal/tools"
)

// manageSubagents serves the model's subagent tool. It reaches only background
// children: the turn is blocked while a foreground child runs.
func (c *Config) manageSubagents(argsJSON string) (tools.ToolResult, error) {
	var args struct {
		Action  string `json:"action"`
		ID      string `json:"id"`
		Message string `json:"message"`
	}
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
		return tools.ToolResult{}, err
	}
	var running []SubtaskStatus
	for _, child := range c.Subtasks() {
		if child.Background {
			running = append(running, child)
		}
	}
	known := func(id string) bool {
		for _, child := range running {
			if child.InvocationID == id {
				return true
			}
		}
		return false
	}
	unknown := fmt.Errorf("no running background subtask %q; use action list", args.ID)
	var payload any
	switch args.Action {
	case "list":
		payload = map[string]any{"subtasks": append([]SubtaskStatus{}, running...)}
	case "kill":
		if args.ID != "all" && !known(args.ID) {
			return tools.ToolResult{}, unknown
		}
		cancelled := []string{}
		for _, child := range running {
			if (args.ID == "all" || args.ID == child.InvocationID) && c.CancelSubtask(child.InvocationID) {
				cancelled = append(cancelled, child.InvocationID)
			}
		}
		payload = map[string]any{"cancelled": cancelled}
	case "send":
		if !known(args.ID) {
			return tools.ToolResult{}, unknown
		}
		if args.Message == "" {
			return tools.ToolResult{}, errors.New("send requires a message")
		}
		if !c.steerFromAgent(args.ID, "[message from the lead]: "+args.Message) {
			return tools.ToolResult{}, fmt.Errorf("subtask %q cannot take a message now: it is finishing or too many are waiting", args.ID)
		}
		payload = map[string]any{"queued": args.ID}
	default:
		return tools.ToolResult{}, fmt.Errorf("unknown subagent action %q", args.Action)
	}
	data, err := json.MarshalIndent(payload, "", "  ")
	if err != nil {
		return tools.ToolResult{}, err
	}
	return tools.ToolResult{Text: string(data)}, nil
}
