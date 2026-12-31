package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"nook/internal/approvalmode"
	"nook/internal/input"
	"nook/internal/tools"
)

var defaultPromptInput = input.New(os.Stdin)

// ApprovalRequest carries the exact invocation the user is approving. Renderers
// may paginate it, but must not recover arguments from a truncated preview.
type ApprovalRequest struct {
	// Context bounds the prompt; implementations must stop waiting when it ends.
	Context      context.Context `json:"-"`
	ToolCallID   string
	TargetPath   string
	InvocationID string
	SubtaskID    string
	StepID       string
	ToolName     string
	Arguments    string
	Protected    bool
}

func (r ApprovalRequest) Prompt() string {
	prompt := fmt.Sprintf("Run %s %s?", r.ToolName, r.Arguments)
	if r.ToolName == tools.GitStatusTool {
		prompt += "\nRead Git status on the host, including linked worktree metadata if needed."
	}
	if r.TargetPath != "" {
		prompt += "\nResolved file target: " + r.TargetPath
	}
	return prompt
}

func (c *Config) ask(ctx context.Context, req ApprovalRequest) (bool, error) {
	if err := ctx.Err(); err != nil {
		return false, err
	}
	req.Context = ctx
	if c.Ask != nil {
		return c.Ask(req)
	}
	release, err := defaultPromptInput.BeginPrompt(ctx)
	if err != nil {
		return false, err
	}
	defer release()
	fmt.Printf("%s [y/N] ", req.Prompt())
	line, err := defaultPromptInput.Read(ctx)
	if err != nil {
		return false, err
	}
	ans := strings.ToLower(strings.TrimSpace(line))
	return ans == "y" || ans == "yes", nil
}

// ApprovalRequired applies the tool policy to an invocation under the given mode.
func (c *Config) ApprovalRequired(mode string, req ApprovalRequest) bool {
	if mode == approvalmode.FullAccess {
		return false
	}
	if req.Protected {
		return true
	}
	name := req.ToolName
	if name == tools.GitStatusTool && c.Exec != nil && c.Exec.Sandbox {
		return true // linked metadata may be outside the shell sandbox
	}
	if name == "write" || name == "edit" {
		var target struct {
			Path string `json:"path"`
		}
		if json.Unmarshal([]byte(req.Arguments), &target) == nil && c.Exec != nil && tools.IsProtectedWorkspacePath(c.Exec.Root, target.Path) {
			return true
		}
	}
	if name == tools.ApplyPatchTool && c.Exec != nil {
		var args tools.ApplyPatchArgs
		if json.Unmarshal([]byte(req.Arguments), &args) == nil {
			for _, p := range tools.PatchTargetPaths(args.Patch) {
				if tools.IsProtectedWorkspacePath(c.Exec.Root, p) {
					return true
				}
			}
		}
	}
	if mode == approvalmode.Auto {
		return false
	}
	// Network and plugin tools can send data or cause side effects.
	switch name {
	case "read", "grep", "glob", "load_skill", "ask_user", tools.GuidanceTool, tools.LSPTool, tools.MemoryTool, tools.ToolSearchTool:
		return false
	case tools.TeamSendTool, tools.TeamMailboxTool, tools.TeamStatusTool:
		// Local session mailbox and status only; no workspace, network, or plugin effects.
		return false
	case tools.SubtaskTool, tools.MessageParentTool:
		// Lists, messages or stops this session's own children, or messages
		// the parent; no workspace, network or plugin effects.
		return false
	case tools.DelegateTool:
		var args struct {
			Writable bool `json:"writable"`
		}
		if json.Unmarshal([]byte(req.Arguments), &args) == nil && args.Writable {
			return true
		}
		return false
	}
	return true
}
