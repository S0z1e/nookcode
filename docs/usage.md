# Run

- Set a provider's `apiKey` to a literal key or a `$NAME` / `${NAME}`
  environment reference. Global or explicit config may omit it to use
  `OPENAI_API_KEY`; project providers must declare the reference explicitly.
- `OPENAI_BASE_URL` may be given with or without a trailing `/v1`;
  the client normalises it.
- Four API shapes: `-api chat` (`POST /v1/chat/completions`,
  messages, `tool_calls[]`); `-api responses` (`POST /v1/responses`,
  instructions + input items, `function_call` /
  `function_call_output`, `store: false` — stateless, JSONL is the
  store; not every provider/model supports it, and a rejection is
  returned verbatim); `-api anthropic` (`POST /v1/messages`, system
  string + messages with `tool_use` / `tool_result` blocks); and `-api gemini`
  (`google-generative-ai`, `POST /v1beta/models/<model>:streamGenerateContent?alt=sse`,
  `x-goog-api-key` auth header, `systemInstruction` + `contents` with
  `functionCall` / `functionResponse` parts, `inlineData` images, and
  `thought` parts for reasoning). Auth for Anthropic is
  picked by host: `api.anthropic.com` gets `x-api-key` only; every
  other host gets Bearer only — sending both breaks a host that
  expects `x-api-key` instead. History is translated at call time, so
  sessions stay in the shared format and replay across modes;
  consecutive same-role messages merge into one (Anthropic and Gemini require
  strict role alternation), an empty tool result replays as
  `(no output)`, and Anthropic thinking blocks (including opaque signatures) are
  persisted and replayed in their original order. `max_tokens` defaults to 16384,
  or `ANTHROPIC_MAX_TOKENS`.
- Stream integrity: a chat stream that ends without `[DONE]`, a
  Responses stream without `response.completed`, an Anthropic
  stream without `message_stop`, or a Gemini stream without `finishReason`,
  is an error, not a silently
  truncated reply. A Responses `response.completed` that lists only
  some of the calls the stream carried no longer drops the rest: the
  missing ones are merged from the accumulated fragments. Chat
  streams request `stream_options: {"include_usage": true}` — without
  it a spec-compliant provider sends no usage object at all and the
  turn reports 0 tokens.
- Turn status: a model ending its response does not establish that the task
  is complete. A stop hook that keeps vetoing after three feedback rounds stops
  with an explicit incomplete error, preserved for resume. `-p` returns a
  nonzero exit status when the turn fails, including a cap or blocked task.
- Required verification is opt-in in global, explicit or trusted project config:

  ```json
  {"verification":{"required":[{"name":"tests","command":"go test ./...","cwd":"."}],"exclude":["build","node_modules"]}}
  ```

  The model runs these exact commands with the normal Bash tool after its final
  edits, in the foreground and subject to approval, denylist, timeout, sandbox
  and environment rules. A matching check's cwd is made canonical and recorded
  in the final arguments before approval, so an alias changing during snapshot
  capture cannot redirect the approved command. These commands are never
  launched automatically.
  Each result records its invocation, canonical cwd, exit code, start/end times
  and workspace content version in the transcript. A later failed attempt replaces
  an earlier pass; edits after a pass invalidate it. Checks that modify included
  files must run again against the final version. All required checks passing at
  the current version permits `outcome: completed`; missing, failed or stale
  evidence gets up to three feedback rounds, then `verification_failed` and a
  nonzero `-p` exit. Unchanged questions, reads and check-only turns make no
  completion claim or require verification retries.
  Versions cover workspace files, directories and permissions, excluding `.git`
  and explicitly listed relative output paths. Exclude only generated inputs
  that do not need certification. Limits are 50,000 entries, 16 MiB per file and
  128 MiB total content; unsupported files (including symlinks), concurrent
  capture changes or missing directory identity fail closed. External files,
  services, environment changes and the semantic quality of tests are outside
  this proof. An omitted policy inherits global settings; `{"verification":{"required":[]}}`
  disables them when supplied by an authorized config. Untrusted project config
  cannot replace global verification requirements.
- Select an approval mode with `-mode` or JSON `mode`. In the CLI and TUI,
  `/permissions` shows the active mode and `/permissions <mode>` changes
  it for the current process between turns.
  - `ask-for-approval` (default) asks before write, edit, Bash, webfetch,
    plugin and memory `save`/`delete` calls. In `-p` print mode, those
    calls are refused.
  - `approve-for-me` reviews each gated call using the active model in a
    separate request without tools. The request includes the original task,
    the user's answers in the current turn, and the complete effective
    invocation, including Bash's resolved working directory. Reviewer tokens count
    toward usage. This mode also works in `-p` print mode.
  - `full-access` skips approval for all tool calls. Tool-level restrictions
    and any configured Bash sandbox still apply.
  - Existing `suggest` and `auto` settings are accepted. `suggest` has
    the same policy as `ask-for-approval`. `auto` skips routine prompts and
    still asks for protected writes and host Git status under `--sandbox`.
- Ask the agent to delegate a focused subtask, for example, “Delegate finding where the CLI saves sessions, then explain the result.” The `delegate` tool takes `task` and `context` strings (which may be empty), plus optional `profile` (`explore`, `reviewer`, or `coder`), `agent` (a named agent type, below), `model` (another configured model, below), `writable`, `keep_worktree`, `background`, `resume` (a prior subtask transcript path or ID to take over; a subtask that is still running cannot be resumed; the new task is followed by a note that the earlier run has ended, that its plans are not the new assignment, and that files may have changed since), `continue` (a finished child's transcript path or ID to send it a follow-up, described below; not combined with `resume` or `task_id`), `task_id` (team mode only; claims a shared team task: a pending task must have its dependencies completed or accepted, one task runs in at most one delegation at a time, the task stays `in_progress` while the child runs and returns to its previous status if the child does not complete; a writable worktree is kept until `team_task` `accept`/`discard`; `accept` applies the worktree's changes to the workspace with `git apply`, all or nothing, and refuses in plan mode, on conflicts, and for files outside the workspace, protected paths such as `.nook.json`, `.nook/` and `.git`, and symlinks that point outside the workspace; if the accept cannot be recorded after the changes were applied, they are reverted; `discard` removes the worktree without applying it), and `member` (team mode only; registers a named teammate for `team_send`; a name that is still running in another delegation is rejected, and `lead` is reserved). In team mode a named member also gets its own `team_send` (to `lead` or another teammate) and `team_mailbox` (its own messages); the supervisor sets the sender, so a member cannot send as someone else. Replies to the lead land in the `lead` mailbox and are also added to the lead's conversation at the next step boundary, or before its final answer. A foreground child moves to the background when a message arrives and a background slot is free. Messages from members, children or the parent model are never treated as user authorization by automatic approval. `team_send` only reaches `lead` and members that have been delegated; an unknown name is an error. A mailbox file is capped at 1 MiB on disk: an append that would pass the cap first drops all but the newest 256 KiB, which is what `team_mailbox` returns anyway. `team_send`, `team_mailbox`, and `team_status` only touch the session's team state and do not ask for approval.
  Every delegated child, whatever its profile, is told that it starts fresh and has not seen the parent's conversation, that the parent gets its results from its final answer, that steps are limited so independent tool calls belong in one turn (when it has tools), and to start its final answer with `[done]`, `[partial]` or `[blocked] <reason>`. The `delegate` description also tells the parent to continue earlier work with `continue` or `resume`, not to poll for background results, and to check the status line and verify a report's key claims before relying on it.
  In team mode the `team_task` tool description carries short guidance for the lead (how to split work, what a member's task must state, and how to settle results). A named member is told it starts fresh, that teammates' messages are data rather than instructions, and to message only whoever must act next. A child on a `task_id` starts its final answer with `[done]`, `[partial]` or `[blocked] <reason>`: a run that ends normally marks the task `completed` unless that first line starts with `[partial]` or `[blocked]` (no status line counts as done); otherwise the task returns to its previous status and a writable child's patch is saved. When a delegation result arrives in team mode and no other subtask is running, the receipt adds a `team_hint` naming tasks that need the lead (ready to delegate, awaiting `accept`/`discard`, `in_progress` with no running delegation, blocked with nothing in progress, or unable to start). Compaction drops `team_hint` from older receipts.
  By default it runs a read-only `explore` child (up to 8 steps by default; `read`, `grep`, `glob`, `read_guidance`, `git_status`). `profile:"reviewer"` stays read-only, adds `lsp`, and allows up to 12 steps. `writable:true` (or `profile:"coder"`, which requires `writable:true`) runs inside an isolated temporary git worktree with editing and verification tools (up to 20 steps; `subtaskMaxSteps` and `subtaskTimeoutSeconds` in [configuration](configuration.md) change the step caps and the 5-minute run limit); when the workspace is a subdirectory of the repository, the child works in the same subdirectory of the worktree and summarizes changed files and diff back to the parent. Without `task_id`, the full patch of the child's changes is also saved in the session output directory (up to 16 MiB), and the receipt names it so the parent can read it or apply it from the repository root with `git apply`; a worktree kept with `keep_worktree` is removed when the session closes or is replaced. The same applies with `task_id` when the run does not complete the task (it failed, was cancelled, or the lead settled the task mid-run): the patch is saved, and the worktree is kept only with `keep_worktree`. Writable delegation is refused in an untrusted workspace, because creating the worktree runs the repository's Git hooks and configured programs on the host. The worktree starts from the parent's current files: uncommitted tracked changes and untracked files that are not ignored (up to 64 MiB) are copied in and committed there as a snapshot, and the summary covers only the child's changes on top of it, including new files. Set `investigationModel` on the active provider to run the child, foreground or background, on another configured model; otherwise it uses the parent model. See [configuration](configuration.md).
  By default the parent waits for the child under the current approval policy (reduced by a smaller parent step limit, plus one tool-free final attempt if its allowance permits).
  The parent receives the invocation ID, status, transcript path and up to 4096 UTF-8 bytes of result text. Cancelling the turn also cancels its child. RPC clients can cancel just the child.
  Compaction retains at most one `result` field across delegated receipts in the parent context, up to 4096 UTF-8 bytes in total. When compaction omits an older answer, the receipt keeps its transcript path and sets `truncated` to `true`.
  The child saves the terminal receipt after result hooks run. Reopening the parent restores that receipt once, even if the process stopped just before recording the delivery. A child with only a draft answer is marked `interrupted` with its transcript path. Recovery uses the previously recorded usage.
  To read the saved receipt, run `jq 'select(.role == "__subtask_finalized__") | .content | fromjson' "$transcript"` on the child transcript. Its path survives a parent session rename. For older sessions, find the `subtask_result` record with the matching `invocation_id` in the parent JSONL or its pre-compaction archive.
- The `subagent` tool lets the model manage its running background children: `list`, `kill` (one `id`, or `all`), and `send` (a follow-up `message` to one `id`). It does not prompt for approval. A foreground child cannot be managed by the model, because the turn waits for it. A message sent this way is not treated as user authorization.
- To delegate in the background, add `"background":true` to the same tool call.
  For example, `{"task":"Find the CLI entry point","context":"","background":true}`
  returns a running receipt with an `invocation_id` and a transcript path. The
  parent can continue using tools while up to two background investigations
  are outstanding. A third launch returns a tool error without creating a child.
  The foreground slot remains available.
- The `subtask` tool manages this session's running children without approval:
  `{"action":"list"}` returns their invocation IDs, status, background flag
  and last activity; `{"action":"steer","id":"<invocation_id>","message":"..."}`
  queues a message (prefixed `[message from parent]:`) that the child reads
  between steps; `{"action":"cancel","id":"<invocation_id>"}` stops one child,
  whose receipt then arrives as `cancelled`. A foreground child blocks the
  parent until it ends, so steering and cancelling apply to background children.
- Every delegated child gets `message_parent` (team members use `team_send` to
  `lead`, which now does the same). A message reaches the parent model at its
  next step boundary, or wakes it while it waits for background children, as a
  `subtask_message` entry marked as data from the child. The supervisor sets
  the sender. Each child may send 16 messages per run, and at most 64 can wait
  undelivered. A team member's message to `lead` is still kept in the mailbox.
- `continue` sends a follow-up to a finished child. The new run carries that
  child's history and prompt-cache key, and the task is followed by a note that
  it is a follow-up. With `writable:true`, a worktree that child kept with
  `keep_worktree:true` is reused with its edits in place, and the change summary
  and saved patch cover both runs. Pass `keep_worktree:true` again to keep it for
  another follow-up; otherwise it is removed after this run. Without a kept
  worktree, a writable follow-up starts from the parent's current files. Continue
  from the newest transcript in the chain.
- When a child's answer exceeds the 4096-byte `result`, its full text (up to
  1 MiB) is saved as `<subtask id>-report.md` in the session output directory and
  the receipt names it in `report_file`; the parent's `read` can open it.
  Children are told to lead with their conclusions.
- `model` on a `delegate` call runs that child on another model configured for
  the active provider, with the same checks as `investigationModel` (see
  [configuration](configuration.md)); an unknown or ineligible ID fails the
  child with `model_unavailable` before any provider request.
- Agent types are named child setups. Each is a markdown file in
  `.agents/agents/<name>.md` (trusted workspaces only) or
  `~/.config/nook/agents/<name>.md`; a project type wins over a global one with
  the same name. The frontmatter can set `name` (lowercase, digits, `-`, `_`;
  default the file name), `description`, `profile` (`explore` by default,
  `reviewer` or `coder`), `tools` (a subset of that profile's tools, as
  `[read, grep]`; omit for the whole set), `maxSteps` (`1`–`500`), `model`
  (`inherit` or a model configured on the active provider) and `mcpServers`.
  Web tools and `load_skill` are not available to subagents.
  `mcpServers` names configured MCP servers whose tools the child may call, as
  `[issues, db]`. The parent process runs each call, only for tools on those
  servers and under the same approval policy; a server with no available tools
  is reported and the child runs without it. MCP tools are not limited by the
  read-only profiles or the worktree.
  `disallowedTools` and `permissionMode` are rejected rather than ignored.
  `.agents/agents/` is a protected path, like `.agents/plugins`.
  The body (up to 16 KiB) is added to the child's instructions. Types are listed
  in the system prompt at startup, sorted by name, and are used with
  `{"task":"...","context":"","agent":"go-reviewer"}`. A `coder` type still needs
  `writable:true`, so it keeps the writable approval rule; an explicit `profile`
  must match the type's. Invalid files are skipped with a startup warning.

  ```markdown
  ---
  name: go-reviewer
  description: Reviews Go changes for error handling and races
  profile: reviewer
  tools: [read, grep, lsp]
  maxSteps: 30
  ---
  Check every returned error and every goroutine's shutdown path.
  ```
- With a configured HTTP transport, up to two background provider calls and
  one foreground child call may be outstanding. If a transport ignores
  cancellation, its call continues to occupy that slot across turns until
  it returns. A child that cannot obtain a transport slot within 250 ms
  fails before dispatch with "configured provider transport calls are still
  running". Parent requests can continue.
- The parent receives completed findings at model-step boundaries, in completion
  order. If the model proposes a final answer with investigations outstanding,
  the harness waits for the next finding and gives the model another step.
  Aborting the turn, reaching a step limit, or shutting down cancels
  remaining children and settles them in their original session. A queued
  session switch runs after that turn settles.
- Child token usage is added to the turn's reported usage. The run limit counts
  active time only: waiting for an approval or continuation answer does not.
- Reading: `read` returns one window of a file (1-based `offset`/`limit`;
  by default at most 2000 lines and 30 KiB rendered, line numbers
  included, so a result always fits the prompt cap). When more lines
  follow, a footer names the visible line range and the next `offset`
  to pass; a partial read is not the whole file. An explicit large
  `limit` raises the line count but not the byte cap. A single line
  longer than the window is clipped and the footer says to inspect the
  rest with `grep` or `bash`. Directory reads page the same way
  (default 100 entries, max 500, within the same 30 KiB rendered
  budget; when the budget cuts a page, a footer names the shown
  entry range and the next `offset` to pass).
- Editing: `edit` takes either `oldText` (must match exactly once —
  a failed match names the closest lines, so the call can be fixed
  instead of re-reading the file) or `startLine`/`endLine` (1-based,
  inclusive; `endLine` defaults to `startLine`) to replace those
  lines with `newText`. A `read` or successful full `write` establishes a known
  version for line edits in the current session, but a line edit may only
  target lines a read window actually showed, or lines the
  model authored; paging with `offset` accumulates shown coverage. Binary
  content outside a clean read window is reported in the result and
  establishes no version. Successful edits update the version
  without an extra read only if the original file still matched that version,
  shifting shown coverage across line-count changes.
  An `oldText` edit can match unread or externally changed content, but does
  not establish a known version in that case: read the target lines before
  a line edit. Stale line edits fail before writing. `write` takes
  `overwrite:true` to replace an existing file wholesale (default:
  it fails if the file exists — use `edit` then); prefer `edit` for
  a small change. Run builds and tests bare,
  never piped through `head`/`tail`, so the exit code is visible.
- Skills: put `SKILL.md` files under `.agents/skills/<name>/` in the
  project, or `~/.config/nook/skills/`. Only name +
  description are loaded at startup; the full text loads on demand
  when the user types `/skill:<name>` or the model calls the
  `load_skill` tool when a task matches a skill. A skill's
  `references/` files are never loaded up front: `load_skill` lists
  them in a footer, and the model loads one with
  `load_skill {name, reference}` (paths are jailed to that skill's
  `references/`).
- Project guidance: in a trusted workspace, applicable `AGENTS.md` and
  `CLAUDE.md` files are read from the allowed ancestors up to home, the
  workspace root, and directories containing the file being edited. Nearer
  directories refine earlier instructions; `CLAUDE.md` follows `AGENTS.md`
  in the same directory. The model sees each source's path, SHA-256 and
  up to 8 KiB of text (also subject to an overall preview limit). It can
  request the rest with `read_guidance`. If the applicable instructions
  change before a write or edit, the harness asks the model to reconsider
  the operation before executing it. If branch or working tree status is
  needed, `git_status` reads it on demand in trusted workspaces. It requires
  approval in `ask-for-approval`, `suggest` and `approve-for-me`, and in
  legacy `auto` with the Bash sandbox enabled. A linked worktree may keep
  its Git metadata outside that sandbox.
  The result covers the selected working tree, without running Git filters,
  inspecting submodule working trees or reporting upstream tracking status.
  The working tree scan requires Git 2.32 or later. With older or unrecognized
  versions the tool reports only the branch or detached commit.
- Sessions live in `~/.nook/sessions/<id>.jsonl`. A session has
  one transcript writer across processes; opening, renaming or deleting another
  process's active session fails immediately. Closing or crashing releases the
  lease, including after rollback and rename. Lock files in the `.writers/`
  subdirectory remain in place; do not remove them while harness processes run.
  Writable transcripts must be regular files with one hard link.
  `harness --view-session <id>` reads the replayed history as JSONL without
  provider credentials or a writer lease, including while a writer is active.
  A view is a snapshot of completed records at read time.
  New transcripts start with a versioned metadata record containing the canonical
  workspace, directory creation identity, optional Git metadata directory identity,
  and creation time. This record is excluded from model history and preserved by
  clear, compaction, rollback and rename. Resume and `/resume` require the same
  workspace and repository; replacing a directory or changing repositories also
  requires a new binding. A session another process is writing returns
   `session is already open for writing` (`ErrSessionBusy`) and is left alone:
   ordinary `--resume` and `/resume` do not take that lock. `harness --resume <id> --steal`
   and `/steal <id>` ask for confirmation, then take the lock and reopen the session
   as one handoff. A live owner is signalled only when its host, heartbeat and process
   identity all match and the heartbeat is stale. On Unix the stalled owner is continued,
   then sent SIGTERM; if it still holds the lock and its heartbeat is still stale it is
   sent SIGKILL. A heartbeat refreshed during that wait stops the steal. The steal can
   still fail when that process does not release the lock. A Linux record written before
   boot IDs, containing only start ticks, is unproven while that PID exists and is not
   signalled, whether or not the ticks still match. On Windows, if access is denied
   while checking identity or terminating a verified owner, the same request waits
   up to two seconds to acquire the kernel writer lock. If it succeeds, it resumes
   the existing session. If the lock stays busy, the error names the denied operation.
   Sign in as the account running the session and use `/quit` in its harness terminal
   (or have its RPC client send `{"type":"quit"}`). If the writer is unresponsive,
   open Task Manager from that account at the writer's elevation. Identify the
   harness instance by its workspace and command line before ending it.
   Then run `harness --resume <id>` from the
   original workspace with the same session home. Leave the lock file in place.
   A PID that no longer exists is a dead owner and may be recovered without a signal.
   RPC `resume_session` refuses the same way; `steal_session` is the confirmed handoff.
   Symlink aliases of the same directory are accepted.
  To adopt an older transcript without metadata or move one deliberately, run
  `harness --root <project> --resume <id> --rebind-session`. This preserves history
  and creation time when available; it does not grant workspace trust. Unsupported
  schema versions are rejected even with this flag. On filesystems without a
  directory creation identity, each reopen requires explicit rebind; new sessions
  and the read-only viewer remain available. Repository metadata is discovered
  from `.git` directories/files without running Git or loading its configuration.
- REPL commands: `/usage` shows session token totals, `/clear` drops
  the conversation context (a marker is written to the session file;
  `--resume` starts from the clear point, older messages stay in the
  file). `/plugins` lists the discovered plugins with their tools
  and state. `/sessions` lists the sessions (newest first, with message
  count and the first user message as a preview; the current one is
  marked `*`); `/resume <id>` switches to one and reports the busy error when
  another process holds it. `/steal <id>` asks for confirmation before a writer
  handoff and may terminate a verified stalled owner. `/rename <old> <new>`
  renames one (transcript, audit sidecar and pre-compact archives
  follow). `/model` lists the configured models; `/model <provider>/<model>`
  (or a bare model id) switches model mid-session — the client is
  rebuilt from that model's config (api, baseUrl, maxTokens,
  contextWindow, image input) and history replays through the new
  API on the next turn. The switch lasts for the session only; it
  does not rewrite the config file.
- Compaction: `/compact [message]` replaces narration with a 7-section summary
  from the session's model alongside program-preserved source facts and the
  latest task, then answers `message` if given (not when compaction fails). The
  original transcript is saved to `<session>-pre-compact-<time>.jsonl`.
  Compaction also triggers inside the tool loop, before the next model call,
  when measured usage plus new content reaches 70% of the window
  (`-context-limit`, default: the model's `contextWindow`, else 128000).
  `NOOK_AUTO_COMPACT_OVERRIDE` moves that trigger: a token count (`800000`,
  `800K`, `0.5M`) or a share of the window (`80%`). Invalid values and values
  above the window are ignored, and room for the model's output is still
  reserved. `/usage` shows the effective trigger.
- Compaction stages: the tool loop first prunes old tool outputs (below), then
  builds a mechanical ledger without a model call, then asks for a summary. The
  ledger lists one line per older step (tool, arguments, result excerpt) inside
  an untrusted-data wrapper, carries any earlier summary forward, and is capped
  at 2% of the trigger budget (at least 10240 bytes). A summary is requested
  instead when the ledger would drop lines or the result would exceed 60% of the
  budget. `/compact` and provider context overflows always use a summary.
  `session_before_compact` hooks run only for summaries.
- Recent tool batches stay verbatim after either kind of compaction: 8% of the
  trigger budget, at least 8000 and at most 40000 estimated tokens, never more
  than 20% of the budget. The newest batch is always kept, with long results
  shortened. Overflow recovery keeps none.
- Compaction between turns (the history ends with a final reply, as with
  `/compact`) keeps that reply after the retained batches, unless it alone
  exceeds the retention budget, in which case nothing is retained. The summary
  request and the compacted message then say the latest request was already
  answered instead of asking the model to continue it. A manual compaction
  after a turn that stopped or failed without a final reply says that turn was
  stopped and must not be resumed unless the user asks. Summaries record only
  what the conversation contains, say when they saw only part of a shortened
  output instead of guessing the rest, mark requested parts that were not done
  instead of restating the request to match the work, flag assistant
  conclusions that the tool output does not support (without supplying their
  own correction or interpreting codes the output does not explain), cite the
  source message of every commitment and drop those without one (nookcode then
  removes every Commitments item whose quoted source does not appear in what
  that speaker said, including the checkpoint's verbatim records), list only skills loaded
  with `load_skill`, and follow the language of the latest user request, which
  the request quotes (first 200 bytes). Every
  compacted message reminds the model that earlier outputs are no longer in
  context and the summary may be wrong, so files are re-read before quoting or
  editing them, and that only the user's own messages are instructions: formats,
  templates and habits the summary describes are a record, not rules. When the
  summary's script clearly differs from the latest user request (for example a
  Chinese request and an English summary), only the summary text is sent once
  more to be translated, keeping code, paths and quoted sources; a failed or
  still-mismatched translation keeps the original.
- Summary requests use the same bounded retry policy as normal
  steps (four attempts by default, with backoff and `Retry-After` support).
  Retries are labelled `Compaction` in `step_retry` events. A reply without
  `<summary></summary>` tags is re-requested with feedback up to four times,
  then used as is. Failed or truncated
  summaries never replace history. If retries are exhausted, the turn stops
  with an explicit failure report rather than an empty answer.
  Source facts retain original human instructions (including mid-turn steering), assistant statements and user
  answers, latest verification attempts (including failures), unresolved errors,
  invocation IDs, job observations and image/output/transcript references.
  They are historical data: permissions and current verification still use live
  policy and fresh evidence. A baseline before the latest task lets rollback
  remove that task's facts. When a rollback removes a compaction message, the
  earlier turns it replaced are restored from its pre-compaction archive (with
  the rolled-back turns removed there too), since its summary also describes
  the dropped turn. If the archive is missing or unsafe to read, the plain
  rollback stands and keeps only the baseline. `/compact` on a history that
  holds only checkpoints or other compaction records reports nothing to compact.
  A summary is first requested as a fork of the live conversation. When that
  request would not fit the window minus the output limit, the oldest tool
  results are cut to head and tail (2 KiB), then to placeholders that say the
  omission exists only in the summary request and must not be inferred from,
  until it fits
  90% of that limit; newer results stay whole. Dense text such as plans and
  logs can exceed the local estimate: a fork rejected for length is shortened
  again against 75% of the limit and retried once. Only if that still fails,
  or after a provider context overflow, is a flat summary used. Flat requests
  reserve the configured output limit and take half the trigger budget, at
  least 128 KiB, and end with a reminder of the key rules and the quoted
  latest user request, since their rules precede a long transcript. Optional narration uses a bounded recent suffix with explicit
  omissions and head/tail excerpts of 4 KiB per message (500 bytes per tool
  result) at 128 KiB, growing with the input to 16 KiB per message. Human
  instructions (`constraints`) are deduplicated by content and bounded when
  historical tasks grow large while always keeping the active task. When a
  persisted checkpoint exceeds its byte or entry budget, older optional records
  (artifacts, finished/unknown jobs, and decisions) are evicted first,
  unresolved failures (ordered by last occurrence, with interrupted unknown
  retries compacted before confirmed failures) are compacted into a single
  aggregate entry carrying counts, member fingerprints, and the latest excerpt
  instead of being silently dropped, and older non-active constraints are
  evicted only as a fallback. Summary input requests also evict older optional
  records and compact older failures into the aggregate entry to fit the flat
  summary cap, but never evict `constraints`. Every eviction or failure
  compaction records counts by class in the checkpoint, writes a
  `checkpoint_eviction` entry to the session audit log (failing compaction if
  the audit write fails), and emits a notice. Mandatory facts (active task,
  pending calls, latest verification evidence, running jobs, and unresolved
  failure coverage) are preserved; if they—or preserved constraints in summary
  input—still exceed the byte, entry, or context limits, compaction fails
  without replacing history.
- Context checkpoints: normal requests use one fixed cap per tool
  result (`8 KiB` by default for `bash` via `bashOutputInlineMaxBytes`,
  `32 KiB` for other tools) and never prune by age. At the compaction
  boundary, the harness first tries replacing older successful tool
  outputs with a compact placeholder (preserving the tool name and
  `bash-output` log path when available) and stubbing large
  `write`/`edit`/`apply_patch` argument bodies of older calls
  (keeping the path, target paths, and original byte count, with a marker
  telling the model to re-read the file or use `git diff`; a failed call's
  bodies are stubbed only once a later successful write/edit/patch touched
  the same path, or when they are huge), keeping failed observations,
  small unresolved failed calls' arguments, and the latest tool batch. If
  that is still not enough, it also
  prunes older failed tool outputs that were later resolved by a
  confirmed success for the same invocation. It commits that view only
  if it brings estimated/projected input below 60% of the trigger
  budget; otherwise it moves to the ledger.
  All paths archive the full transcript and persist the replacement atomically,
  so resume retains the checkpoint. This trades larger input between checkpoints
  for fewer prefix rewrites; it does not guarantee lower token cost or cache hits.
- Turn context: mode and `before_agent_start` plugin state are appended after
  each task as a persisted snapshot. Historical snapshots remain unchanged;
  the newest snapshot describes current state, including when no plugin adds
  content. Explicit `context` hooks can still rewrite the request transiently.
- Step budget: each turn defaults to `agent.DefaultMaxSteps` (`50` model
  steps per turn) across CLI, TUI, and RPC. Set `maxSteps` in config
  (global or trusted project) or pass `-max-steps N` at startup to override
  it:
  - Omitting `-max-steps` (or setting `app.Params.MaxSteps` to `0` in Go)
    uses the configured limit. A trusted project file that omits `maxSteps`
    or sets it to `null` inherits the global value, including `0` for
    unlimited. If neither file sets a value, the limit is `50`. A directly
    constructed `agent.Config` with `MaxSteps` set to `0` selects `50`.
  - Positive (`N > 0`): sets a hard limit of `N` model steps per turn.
  - Zero (`-max-steps 0` or `"maxSteps": 0` in config): explicitly disables
    the step cap (unlimited steps; `< 0` in Go `app.Params` / `agent.Config`).
    Auto-compaction at 70%
    of the window, the doom-loop guard (5 consecutive identical calls; in `-p`
    print mode, the first trip warns and resets the streak so the model has
    one chance to change approach or summarize before a second trip ends the
    turn with `repeated_tool_call_denied`, whereas `--deny-instead-of-prompt`
    outside `-p` ends the turn on the first trip), the blocked-task guard
    (three failed attempts without proven progress), the stop-hook veto cap
    (8), and background job lifetimes (`DefaultBackgroundMaxLifetime`) still
    apply.
  - The flag rejects negative values. A negative `maxSteps` in the merged
    configuration also fails validation before the flag override applies.
  The effective limit is surfaced in the CLI banner (`max-steps=50` or
  `unlimited`), the TUI startup header (`max steps 50` or `unlimited`), and
  RPC `ready` / `get_state` (`max_steps: 50`, `N`, or `0` for unlimited).
  When a cap hits, pending background jobs are drained up to the drain
  bound, and the model gets one final tool-less call (60s) to summarise what
  was done and what remains, then settles with `max_turns`
  (`outcome: "incomplete"`).
  A turn that ends `blocked` gets the same grace treatment:
  one tool-less call (60s) whose prompt names the blocked reason
  and the last errors, so the settled text is a short summary of
  what was verified, what failed and what is left — a blocked turn
  used to settle with an empty text and no report at all. Grace requests use
  the same context checkpoint guard. A failed final attempt adds no assistant
  message, but any completed checkpoint and reported usage are retained.
- Repeat failures are counted by the effective tool name and canonical arguments,
  within one turn, including asynchronous Bash results. The second failure warns;
  after three, the same invocation needs proven changed state to run again.
  At most two changed-state probes are admitted per invocation and eight per turn.
  Returning to a known failed or previously admitted version cannot open a probe.
  Invalid input, policy denial, environment, transient and verification failures
  are distinguished; edits do not repair an unchanged input or policy rejection.
  Denials carry `repeated_tool_failure_denied`, separately from a user refusing the
  doom-loop continuation prompt (`repeated_tool_call_denied`).
- When a tool batch leaves three failed attempts without proven state or result
  progress, the turn settles `blocked`, with one tool-free grace report. Successful reads, unchanged writes
  and unrelated commands returning success do not reset this count. A successful
  rerun of a previously failing invocation, or a proven workspace change after
  a successful foreground mutating tool, does. Failed commands' own generated output files
  are included in their post-failure baseline and do not look like a later repair.
  Completed job failures are accounted before accepting state progress.
  Background results use the original effective invocation, even when collected
  by a later turn. Counts reset for each turn; successful probes do not refund
  that turn's probe allowance. Model request retries remain independent.
- State evidence uses the bounded workspace capture described under verification,
  including its `verification.exclude` settings. Unknown, unstable, unsupported
  or oversized captures cannot prove a repair. Capture is only attempted during
  failure handling or repair checks, at most 64 times per turn and five seconds
  per capture; normal successful turns need no snapshots for the failure guard.
  If evidence is unavailable or the probe allowance is exhausted, report the
  blocker and start a new turn after choosing a different approach or fixing
  the capture scope.
- Timeouts: a model entry may set `timeoutSeconds` (total per-request
  cap, default 600) and `idleTimeoutSeconds` (silence cap while
  streaming, default 60). A stream that produces no SSE line for the
  idle period — no text, no thinking delta, not even a heartbeat —
  is treated as stalled: the partial reply is discarded
  (`step_discard`), the call is retried (`step_retry`, same
  4-attempt budget as other transient failures), and the replay is
  identical. The same idle deadline applies before the first byte:
  a server that sends no response headers within the idle period
  is a stall too. A slow-but-alive stream is never disturbed: any
  line resets the idle timer. The total timeout stays a
  non-retryable backstop.
- Background jobs: a bash call running longer than 120s goes to the
  background (job bg-N) and the loop keeps working; finished jobs
  report in at the next step, in completion order, as user messages
  — never only when the turn ends. Pass `background:true` for a
  command that will not exit on its own (dev server, watcher): it
  returns at once with a job id, and its output is delivered the
  same way. An explicit `background:true` job runs up to the configured max
  lifetime (default 2 hours / 7200s via `backgroundMaxLifetimeSeconds`,
  `OPENAI_BACKGROUND_MAX_LIFETIME_SECONDS`, or `-bg-max-lifetime`; `0`
  disables the cap) unless a per-call `timeout` is given. The bash timeout is 120s by default, 600s max
  (per-call `timeout`, `bashTimeoutSeconds`, or
  `OPENAI_BASH_TIMEOUT_SECONDS`); a timeout kills the whole
  process group, so a command's grandchildren die with it. Every
  bash call is a fresh shell starting in the workspace root — `cd`
  does not persist between calls, so a bare `npm run build` in a
  nested project fails with "Missing script: build". Pass `cwd` to
  run in a subdirectory (relative paths resolve against the root),
  or prefix the command with `cd <dir> && `; an invalid cwd is a
  tool error. Every bash result header names the directory the call
  ran in (`cwd: ...`), so a wrong-directory run is visible at once.
  Every bash call writes its full stdout+stderr to a per-call file under
  the session's `bash-output/` directory; by default the inline result
  is scrubbed of ANSI escapes and `\r` progress updates, collapses runs
  of 3+ identical lines, caps at 8 KiB (`bashOutputInlineMaxBytes`), and
  shows only the first 10 and last 30 lines (`bashOutputHeadLines` /
  `bashOutputTailLines`) plus optional error excerpts on failed
  truncated runs and the file path. Use `read` or single-file `grep` on
  the log file to see the middle, or the partial output of a job that is
  still running. A
  job that never finishes never blocks the turn from ending: after
  a 30s drain the turn ends with the job still running, the turn
  message gives the output file path so you can read its partial
  output, and the result is delivered at the next turn when the
  job finishes. A background job outlives its turn: it keeps
  running after the turn settles until it exits on its
  own, times out, or is stopped, so a dev server started in one turn is still serving in the
  next. Quitting (`/quit`, `/exit`, RPC `quit`) stops running and adopted jobs and saves their results; an explicit RPC `abort` cancels the active session's background jobs.
  After a crash, the harness adopts verifiable live jobs and enforces their
  remaining deadlines. On macOS, Linux, and Windows, it cleans up verified
  descendants when the adopted leader exits.
  On Linux, a job that finishes during downtime or after adoption reports its
  numeric exit code if recovery can verify its signed completion record. Legacy
  jobs, jobs killed by a signal, and jobs with missing or invalid records report
  `exit status unavailable`. See the [background job guide](background-bash.md).
  If a leader has already exited with cleanup pending or verified descendants
  still running, recovery revalidates the group and finishes cleanup before
  marking the job `done`. A transient cleanup failure leaves the job `running`
  and stoppable. If the PID was reused or no verified group survives, recovery
  marks the job `unknown` when it lacks valid completion evidence. Recovery
  never replays commands.
  Startup and `/jobs` also surface orphaned running jobs (including pending-cleanup groups whose leader exited) from other sessions in the same workspace, and `/jobs stop <id>` explicitly terminates an active/adopted job. Output files
  cap at 64 MiB: past that the run is killed and the call fails, so
  a spewing command cannot fill the disk.
- Events: the agent loop emits an event stream (`text_delta`,
  `step_usage`, `tool_start`, `tool_end`, `done`, `error`); the CLI
  and the `--rpc` JSONL server both consume it. The loop never imports
  UI code.
- Interactive REPL commands include `/help`, `/status`, `/attach`, `/image`,
  `/model`, `/permissions`, `/sessions [search <query>]`, `/resume`, `/rename`,
  `/trash [list|restore <id>|purge <id>|purge-expired]` (manages deleted
  sessions archived under `~/.nook/trash/sessions/` with a 30-day TTL),
  `/skill:<name>`, `/plugins`, `/usage`, `/jobs`, `/todo`, `/team [on|off|status]`
  (opt-in team mode: `team_task`, `team_send`, `team_mailbox`, `team_status`;
  also available via `-team` at startup, zero context overhead when off),
  `/prune-artifacts`,
  `/export [path]` (exports current session transcript to Markdown inside the
  workspace), `/clear`, `/compact`, `/undo` (reverts file edits from the last
  turn), `/rollback [N]` (drops the last N transcript turns with an archive
  backup), and `/quit`. Pressing `Ctrl+C` during an active turn cancels only
  that turn and returns to the prompt; pressing `Ctrl+C` while idle exits
  cleanly.
- Headless & diagnostic CLI flags:
  - `nookcode -p "<task>"` runs one task and exits; piped stdin is automatically
    appended as context (`git diff | nookcode -p "review this"`), and
    `nookcode -p -` reads the entire task from stdin.
  - `nookcode -p "<task>" -output-format json` emits pure structured JSON
    (`session`, `model`, `api`, `text`, `terminal_reason`, `usage`, `error`)
    on stdout for scripting and CI pipelines.
  - `nookcode -doctor` validates configuration, provider credentials, workspace
    trust, OS sandbox availability, and local tool/LSP binaries.
  - `nookcode -version` prints the build version and commit SHA.
  - `nookcode --rpc` runs the JSONL stdio server for GUIs (see [docs/rpc.md](rpc.md)).
