package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"unicode"

	"nook/internal/approvalmode"
	"nook/internal/input"
	"nook/internal/textutil"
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

// Prompt renders the invocation for display only; Arguments themselves are
// unchanged. Model-supplied text is sanitized so bidi/control characters
// cannot visually spoof what is being approved (e.g. a global memory save
// rendered as project scope), and long arguments are truncated with an
// explicit marker rather than silently hiding the tail.
func (r ApprovalRequest) Prompt() string {
	var prompt string
	if summary, ok := r.memoryPromptSummary(); ok {
		prompt = summary
	} else {
		prompt = fmt.Sprintf("Run %s %s?", sanitizeApprovalDisplay(r.ToolName), truncateApprovalDisplay(sanitizeApprovalDisplay(r.Arguments), 2000))
	}
	if r.ToolName == tools.GitStatusTool {
		prompt += "\nRead Git status on the host, including linked worktree metadata if needed."
	}
	if r.TargetPath != "" {
		prompt += "\nResolved file target: " + sanitizeApprovalDisplay(r.TargetPath)
	}
	return prompt
}

// memoryPromptSummary renders memory save/delete as a structured summary
// instead of raw JSON: a 16KiB content payload as one line invites
// approval fatigue, and the scope/key are the security-relevant fields.
func (r ApprovalRequest) memoryPromptSummary() (string, bool) {
	if r.ToolName != tools.MemoryTool {
		return "", false
	}
	var args struct {
		Action  string   `json:"action"`
		Scope   string   `json:"scope"`
		Key     string   `json:"key"`
		Content string   `json:"content"`
		Tags    []string `json:"tags"`
	}
	if json.Unmarshal([]byte(r.Arguments), &args) != nil {
		return "", false
	}
	if args.Action != "save" && args.Action != "delete" {
		return "", false
	}
	scope := strings.TrimSpace(args.Scope)
	if scope == "" {
		scope = "project"
	}
	var b strings.Builder
	fmt.Fprintf(&b, "Run memory %s? scope=%s key=%q", args.Action, sanitizeApprovalDisplay(scope), sanitizeApprovalDisplay(args.Key))
	if len(args.Tags) > 0 {
		tags := make([]string, 0, len(args.Tags))
		for _, tag := range args.Tags {
			tags = append(tags, sanitizeApprovalDisplay(tag))
		}
		fmt.Fprintf(&b, " tags=[%s]", strings.Join(tags, ", "))
	}
	if args.Action == "save" {
		preview := strings.Join(strings.Fields(sanitizeApprovalDisplay(args.Content)), " ")
		fmt.Fprintf(&b, " content (%d bytes): %q", len(args.Content), truncateApprovalDisplay(preview, 240))
	}
	return b.String(), true
}

// sanitizeApprovalDisplay collapses control, format (bidi/zero-width) and
// variation-selector characters to spaces so rendered prompts cannot be
// visually spoofed or forge extra prompt lines.
func sanitizeApprovalDisplay(s string) string {
	return strings.Map(func(r rune) rune {
		switch {
		case unicode.IsControl(r) || unicode.Is(unicode.Cf, r):
			return ' '
		case r >= '\uFE00' && r <= '\uFE0F', r >= '\U000E0100' && r <= '\U000E01EF':
			return ' '
		}
		return r
	}, strings.ToValidUTF8(s, "\uFFFD"))
}

// truncateApprovalDisplay caps display length, always marking truncation
// with shown/total byte counts so the unseen tail is never silent.
func truncateApprovalDisplay(s string, limit int) string {
	if len(s) <= limit {
		return s
	}
	shown := textutil.Prefix(s, limit)
	return fmt.Sprintf("%s … [truncated: showing first %d of %d bytes]", shown, len(shown), len(s))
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
	case "read", "grep", "glob", "load_skill", "ask_user", tools.GuidanceTool, tools.LSPTool, tools.ToolSearchTool:
		return false
	case tools.MemoryTool:
		// Recall is read-only, but save/delete persist across sessions
		// (including global scope), so they ask like write/edit. An
		// unknown or malformed action fails closed.
		var args struct {
			Action string `json:"action"`
		}
		if json.Unmarshal([]byte(req.Arguments), &args) != nil {
			return true
		}
		switch args.Action {
		case "get", "list", "search":
			return false
		default:
			return true
		}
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
