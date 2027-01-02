package tools

import (
	"encoding/json"
	"slices"

	"nook/internal/llm"
	"nook/internal/toolargs"
)

const (
	DelegateTool              = "delegate"
	SubtaskTool               = "subtask"
	LSPTool                   = "lsp"
	MemoryTool                = "memory"
	ToolSearchTool            = "tool_search"
	ToolCallTool              = "tool_call"
	bashShellCompletionPolicy = "Output capture stops shortly after the shell exits and remaining child processes in the command's process group are stopped."
)

var (
	proxyDefs   []llm.ToolDef
	builtinDefs []llm.ToolDef
	defsByName  map[string]json.RawMessage
)

func init() {
	proxyDefs = []llm.ToolDef{
		llm.Tool(ToolSearchTool, "Search deferred tools by name or keyword to retrieve their full JSON parameter schemas before calling them via tool_call.", `{"type":"object","additionalProperties":false,"properties":{"query":{"type":"string","minLength":1},"limit":{"type":"integer","minimum":1,"maximum":20}},"required":["query"]}`),
		llm.Tool(ToolCallTool, "Invoke a deferred tool by exact name with its JSON arguments object. You must call tool_search first and wait for its schema in a later request; unsearched deferred tools are rejected.", `{"type":"object","additionalProperties":false,"properties":{"name":{"type":"string","minLength":1},"arguments":{"type":"object"}},"required":["name","arguments"]}`),
	}
	builtinDefs = []llm.ToolDef{
		llm.Tool(DelegateTool, "Delegate a bounded workspace subtask with its own transcript and return a concise summary. Use for broad exploration that would bloat the main context or independent subtasks; skip for small known lookups or quick edits (batch read/grep/glob/lsp in one turn instead). Read-only by default (profile: explore|reviewer); pass writable=true (profile: coder) to run in an isolated temp git worktree (keep_worktree=true preserves it), background=true to run async (max 2 outstanding by default), resume=<transcript path or subtask-id> to take over a prior subtask's history, continue=<transcript path or subtask-id> to send a finished child a follow-up (it keeps its history and prompt cache, and with writable=true the worktree it kept with keep_worktree=true), task_id=<team task id> to attach a team task (keeps writable worktree until team_task accept/discard cleans it up), member=<name> to register a named teammate for team_send, agent=<name> to use a listed agent type, or model=<id> to run on another model configured for the provider. Use the subtask tool to list, steer or cancel background children. The child starts fresh and sees only task and context: state the goal, the files in and out of scope, facts it cannot easily find, and what done means, including verification commands. To continue an earlier subtask's work, pass resume instead of starting over (or continue to send a finished child a follow-up). A background result is delivered when it finishes; do not poll for it. Treat a report as claims: check its status line and verify the key claims before acting on them or telling the user.", `{"type":"object","additionalProperties":false,"properties":{"task":{"type":"string","pattern":"\\S","maxLength":2048},"context":{"type":"string","maxLength":8192},"profile":{"type":"string","enum":["explore","reviewer","coder"]},"background":{"type":"boolean"},"writable":{"type":"boolean"},"keep_worktree":{"type":"boolean"},"resume":{"type":"string","minLength":1,"maxLength":512},"continue":{"type":"string","minLength":1,"maxLength":512},"task_id":{"type":"string","minLength":1,"maxLength":64},"member":{"type":"string","minLength":1,"maxLength":32},"agent":{"type":"string","minLength":1,"maxLength":64},"model":{"type":"string","minLength":1,"maxLength":128}},"required":["task","context"]}`),
		llm.Tool(SubtaskTool, "Manage this session's running delegated children: list (ids, status, background, last activity), steer (queue a message the child receives between its steps; use it to redirect or add information) or cancel (stop it; its receipt arrives as cancelled). A foreground child blocks you until it ends, so steer and cancel apply to background children.", `{"type":"object","additionalProperties":false,"properties":{"action":{"type":"string","enum":["list","steer","cancel"]},"id":{"type":"string","minLength":1,"maxLength":128},"message":{"type":"string","minLength":1,"maxLength":8192}},"required":["action"]}`),
		llm.Tool("read", "Read a file window (1-based offset/limit; default at most 2000 lines and 30 KiB rendered) or list a directory (default 100, max 500). A footer names the visible lines and next offset when more follow: a partial read is not the whole file, page with offset to continue. Images (png/jpg/gif/webp) are returned visually. Line edits may only target lines a read window actually showed; page with offset to show more. Partial reads >8 MiB and files with binary content outside the window do not establish a line-edit version.", `{"type":"object","additionalProperties":false,"properties":{"path":{"type":"string"},"offset":{"type":"integer","minimum":0},"limit":{"type":"integer","minimum":0}},"required":["path"]}`),
		llm.Tool(GuidanceTool, "Read next bytes from a harness-listed project guidance source using its target, path, sha256, and offset (default limit 8192).", `{"type":"object","additionalProperties":false,"properties":{"target":{"type":"string","minLength":1},"path":{"type":"string","minLength":1},"sha256":{"type":"string","pattern":"^[a-f0-9]{64}$"},"offset":{"type":"integer","minimum":0},"limit":{"type":"integer","minimum":4,"maximum":8192}},"required":["target","path","sha256","offset"]}`),
		llm.Tool(GitStatusTool, "Read current branch and short working tree status for this trusted workspace.", `{"type":"object","additionalProperties":false,"properties":{}}`),
		llm.Tool("write", "Create a file (fails if exists unless overwrite:true; prefer edit for small changes).", `{"type":"object","additionalProperties":false,"properties":{"path":{"type":"string"},"content":{"type":"string"},"overwrite":{"type":"boolean"}},"required":["path","content"]}`),
		llm.Tool("edit", "Replace text in an existing file via exact oldText (unique match) or 1-based inclusive startLine/endLine (requires the target lines to have been shown by read, or authored by write).", `{"type":"object","additionalProperties":false,"properties":{"path":{"type":"string"},"oldText":{"type":"string","minLength":1},"newText":{"type":"string"},"startLine":{"type":"integer","minimum":1},"endLine":{"type":"integer","minimum":1}},"required":["path","newText"],"oneOf":[{"required":["oldText"],"not":{"anyOf":[{"required":["startLine"]},{"required":["endLine"]}]}},{"required":["startLine"],"not":{"required":["oldText"]}}]}`),
		llm.Tool(ApplyPatchTool, "Atomically apply a multi-file patch ('*** Begin Patch' ... '*** Add/Update/Delete File: <path>' ... '*** End Patch'). Zero files change on any hunk failure.", `{"type":"object","additionalProperties":false,"properties":{"patch":{"type":"string","minLength":1}},"required":["patch"]}`),
		llm.Tool("bash", "Run a shell command in workspace root (fresh shell; pass cwd for subdirs), or killJobId to stop a background job. Timeout: default 120s, max 600s. Pass background:true for long-running servers/watchers. Full output is saved at the header path; inspect it with read or grep instead of re-running noisy commands, and prefer quiet flags (-q, --no-progress). "+bashShellCompletionPolicy, `{"type":"object","additionalProperties":false,"properties":{"command":{"type":"string"},"timeout":{"type":"integer","minimum":0},"background":{"type":"boolean"},"cwd":{"type":"string"},"killJobId":{"type":"string","minLength":1}},"oneOf":[{"required":["command"],"not":{"required":["killJobId"]}},{"required":["killJobId"],"not":{"required":["command"]}}]}`),
		llm.Tool("grep", "Search file contents with regex. Prefer over bash grep/rg.", `{"type":"object","additionalProperties":false,"properties":{"pattern":{"type":"string"},"path":{"type":"string"},"include":{"type":"string"},"exclude":{"type":"string"},"context":{"type":"integer","minimum":0},"maxMatches":{"type":"integer","minimum":0}},"required":["pattern"]}`),
		llm.Tool("glob", "List files matching a glob pattern (e.g. **/*.go). Prefer over bash find/ls.", `{"type":"object","additionalProperties":false,"properties":{"pattern":{"type":"string"},"path":{"type":"string"},"limit":{"type":"integer","minimum":0}},"required":["pattern"]}`),
		llm.Tool(LSPTool, "Query LSP for diagnostics, definition, references, hover, document_symbols, or workspace_symbols (1-based line/character).", `{"type":"object","additionalProperties":false,"properties":{"action":{"type":"string","enum":["diagnostics","definition","references","hover","document_symbols","workspace_symbols"]},"path":{"type":"string","minLength":1},"line":{"type":"integer","minimum":1},"character":{"type":"integer","minimum":1},"query":{"type":"string"}},"required":["action","path"]}`),
		llm.Tool(MemoryTool, "Persist/recall cross-session notes under ~/.nook/memory/ (scope: project|global|all).", `{"type":"object","additionalProperties":false,"properties":{"action":{"type":"string","enum":["save","get","search","list","delete"]},"scope":{"type":"string","enum":["project","global","all"]},"key":{"type":"string","minLength":1,"maxLength":128},"content":{"type":"string","minLength":1,"maxLength":16384},"query":{"type":"string"},"tags":{"type":"array","maxItems":32,"items":{"type":"string","maxLength":64}}},"required":["action"]}`),
		llm.Tool(TodoWriteTool, "Create or replace the session task checklist (pending|in_progress|completed|cancelled).", `{"type":"object","additionalProperties":false,"properties":{"todos":{"type":"array","items":{"type":"object","additionalProperties":false,"properties":{"id":{"type":"string"},"content":{"type":"string","minLength":1},"status":{"type":"string","enum":["pending","in_progress","completed","cancelled"]}},"required":["content","status"]}}},"required":["todos"]}`),
		llm.Tool("load_skill", "Load full text of a listed skill by name, or pass reference to read one file from its references/.", `{"type":"object","additionalProperties":false,"properties":{"name":{"type":"string"},"reference":{"type":"string"}},"required":["name"]}`),
		llm.Tool("webfetch", "Fetch a URL as Markdown or plain text (up to 30k chars; use offset to page, timeout default 30s/max 120s). Prefer over curl.", `{"type":"object","additionalProperties":false,"properties":{"url":{"type":"string"},"format":{"type":"string","enum":["markdown","text"]},"offset":{"type":"integer","minimum":0},"timeout":{"type":"integer","minimum":0}},"required":["url"]}`),
		llm.Tool(WebSearchTool, "Search the web (Brave/Tavily/SearXNG) and return top titles, URLs, and snippets.", `{"type":"object","additionalProperties":false,"properties":{"query":{"type":"string","minLength":1},"maxResults":{"type":"integer","minimum":1,"maximum":10}},"required":["query"]}`),
		llm.Tool("ask_user", "Ask the user 1-4 structured questions (2-4 options each, plus Other) when a decision needs their input.", `{"type":"object","additionalProperties":false,"properties":{"questions":{"type":"array","minItems":1,"maxItems":4,"items":{"type":"object","properties":{"question":{"type":"string"},"header":{"type":"string"},"multiSelect":{"type":"boolean"},"options":{"type":"array","minItems":2,"maxItems":4,"items":{"type":"object","properties":{"label":{"type":"string"},"description":{"type":"string"}},"required":["label"]}}},"required":["question","options"]}}},"required":["questions"]}`),
	}
	defsByName = make(map[string]json.RawMessage, len(builtinDefs))
	for _, def := range builtinDefs {
		defsByName[def.Function.Name] = def.Function.Parameters
		_ = toolargs.Schema(def.Function.Parameters)
	}
	for _, def := range proxyDefs {
		_ = toolargs.Schema(def.Function.Parameters)
	}
}

// ProxyDefs returns the two static proxy tools used when deferred tool loading is enabled.
func ProxyDefs() []llm.ToolDef {
	return slices.Clone(proxyDefs)
}

// Defs returns the built-in tool definitions.
func Defs() []llm.ToolDef {
	return slices.Clone(builtinDefs)
}
