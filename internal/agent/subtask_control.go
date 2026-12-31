package agent

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"nook/internal/tools"
)

// subtaskSteerPrefix marks a parent message delivered into a running child.
const subtaskSteerPrefix = "[message from parent]: "

// subtaskControl handles the subtask tool. It acts only on this Config's own
// live children, so a model cannot reach another session's subtasks.
func (c *Config) subtaskControl(argsJSON string) (tools.ToolResult, error) {
	var args struct {
		Action  string `json:"action"`
		ID      string `json:"id"`
		Message string `json:"message"`
	}
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
		return tools.ToolResult{}, err
	}
	id := strings.TrimSpace(args.ID)
	switch args.Action {
	case "list":
		data, err := json.Marshal(map[string]any{"subtasks": c.Subtasks()})
		if err != nil {
			return tools.ToolResult{}, err
		}
		return tools.ToolResult{Text: string(data)}, nil
	case "steer":
		if id == "" || strings.TrimSpace(args.Message) == "" {
			return tools.ToolResult{}, errors.New("steer requires id and message")
		}
		if !c.hasLiveSubtask(id) {
			return tools.ToolResult{}, fmt.Errorf("no running subtask %q; use action list for current ids", id)
		}
		if !c.steerFromAgent(id, subtaskSteerPrefix+args.Message) {
			return tools.ToolResult{}, fmt.Errorf("subtask %q is finishing or its message queue is full; wait for its receipt", id)
		}
		return tools.ToolResult{Text: fmt.Sprintf(`{"steered":true,"id":%q}`, id)}, nil
	case "cancel":
		if id == "" {
			return tools.ToolResult{}, errors.New("cancel requires id")
		}
		if !c.hasLiveSubtask(id) {
			return tools.ToolResult{}, fmt.Errorf("no running subtask %q; use action list for current ids", id)
		}
		if !c.CancelSubtask(id) {
			return tools.ToolResult{}, fmt.Errorf("subtask %q is already finishing; wait for its receipt", id)
		}
		return tools.ToolResult{Text: fmt.Sprintf(`{"cancelled":true,"id":%q}`, id)}, nil
	default:
		return tools.ToolResult{}, fmt.Errorf("unknown subtask action %q (want list, steer or cancel)", args.Action)
	}
}

func (c *Config) hasLiveSubtask(id string) bool {
	for _, st := range c.Subtasks() {
		if st.InvocationID == id {
			return true
		}
	}
	return false
}
