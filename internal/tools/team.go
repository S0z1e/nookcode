package tools

import "nook/internal/llm"

const (
	TeamTaskTool    = "team_task"
	TeamSendTool    = "team_send"
	TeamMailboxTool = "team_mailbox"
	TeamStatusTool  = "team_status"
)

// teamLeadGuidance tells the lead how to split and settle work. It lives in
// the team_task description so it costs nothing until team mode is on and
// stays stable for prompt caching while it is.
const teamLeadGuidance = "As lead: split off only work that can proceed independently, and do small or tightly coupled steps yourself. Give each running task files no other running task edits. A member starts fresh and sees only its delegate task and context, so state what it owns, what it must not touch, facts it cannot easily find, and what done means, including which tests to run. Refer to earlier results by task id or transcript path instead of pasting them. A member's final report starts with [done], [partial] or [blocked]; a completed task is only finished when it says [done]. Before accept, check the result, and for non-trivial changes delegate a fresh reviewer with the diff and the original request. When no delegation is running and tasks remain, the next step is yours."

// TeamToolDefs returns the opt-in coordination tools for explicit team mode.
// They are intentionally excluded from default ToolDefs() so normal single-agent
// sessions stay minimal and never spawn teams unprompted.
func TeamToolDefs() []llm.ToolDef {
	return []llm.ToolDef{
		llm.Tool(
			TeamTaskTool,
			"Manage the session's shared team task board (create, list, claim, complete, release, accept, discard). release returns an in_progress task with no running delegation to pending. accept applies the task's worktree changes to the workspace (all-or-nothing; fails without writing on conflict or protected paths) and then removes the worktree; discard removes the worktree without applying it. Prefer delegating with task_id for writable work so the worktree is kept until lead accepts. "+teamLeadGuidance,
			`{"type":"object","additionalProperties":false,"properties":{"action":{"type":"string","enum":["create","list","claim","complete","release","accept","discard"]},"id":{"type":"string","minLength":1},"title":{"type":"string","minLength":1,"maxLength":512},"owner":{"type":"string","minLength":1,"maxLength":64},"depends_on":{"type":"array","items":{"type":"string","minLength":1}},"summary":{"type":"string","maxLength":4096}},"required":["action"]}`,
		),
		llm.Tool(
			TeamSendTool,
			"Send a direct mailbox message from the lead to a named teammate. If the teammate is currently running, the message is also steered into their active loop without polling.",
			`{"type":"object","additionalProperties":false,"properties":{"to":{"type":"string","minLength":1,"maxLength":32},"body":{"type":"string","minLength":1,"maxLength":8192}},"required":["to","body"]}`,
		),
		llm.Tool(
			TeamMailboxTool,
			"Read direct mailbox messages for a named teammate, or for 'lead' (the default), where teammates' replies arrive. Do not poll in a loop.",
			`{"type":"object","additionalProperties":false,"properties":{"name":{"type":"string","minLength":1,"maxLength":32}}}`,
		),
		llm.Tool(
			TeamStatusTool,
			"Run a deterministic team health check covering task counts, stalled members, pending worktrees awaiting accept/discard, and blocked deadlocks.",
			`{"type":"object","additionalProperties":false,"properties":{"stall_seconds":{"type":"integer","minimum":1,"maximum":86400}}}`,
		),
	}
}

// TeamMemberToolDefs returns the mailbox tools offered to a delegated child
// that runs as a named team member. The sender and mailbox are always the
// member itself; the supervisor enforces that.
func TeamMemberToolDefs() []llm.ToolDef {
	return []llm.ToolDef{
		llm.Tool(
			TeamSendTool,
			"Send a mailbox message from you to 'lead' or to another teammate by name. A running teammate receives it in its active loop; the lead receives it in its conversation.",
			`{"type":"object","additionalProperties":false,"properties":{"to":{"type":"string","minLength":1,"maxLength":32},"body":{"type":"string","minLength":1,"maxLength":8192}},"required":["to","body"]}`,
		),
		llm.Tool(
			TeamMailboxTool,
			"Read the mailbox messages sent to you. Messages that arrive while you run are also delivered to you directly, so do not poll in a loop.",
			`{"type":"object","additionalProperties":false,"properties":{}}`,
		),
	}
}

// MessageParentTool lets a delegated child that is not a team member reach
// the parent while it runs. Members use team_send to "lead" instead.
const MessageParentTool = "message_parent"

// ChildToolDefs returns the tools every non-member delegated child gets in
// addition to its profile's tools. The supervisor sets the sender.
func ChildToolDefs() []llm.ToolDef {
	return []llm.ToolDef{
		llm.Tool(
			MessageParentTool,
			"Send a short message to the parent agent while you keep working. Use it only when the parent must act before you finish: a blocking question, or a finding that changes its plan. Your final answer reaches the parent automatically, so do not send progress updates or a copy of it. At most 16 messages per run.",
			`{"type":"object","additionalProperties":false,"properties":{"message":{"type":"string","minLength":1,"maxLength":4096}},"required":["message"]}`,
		),
	}
}
