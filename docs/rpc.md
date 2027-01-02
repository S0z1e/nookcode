# RPC mode (JSONL over stdio, for a GUI)

`nookcode --rpc` is the machine frontend: one JSON object per line on
stdin (requests) and stdout (responses and events), LF terminated,
split on LF only, so a GUI
written against this protocol needs only small changes. stdout
carries protocol data only; diagnostics go to stderr. `-p` conflicts
with `--rpc`.

```bash
nookcode --rpc -root /path/to/project -mode ask-for-approval
```

The first line on stdout is a `ready` event:
`{"type":"ready","protocol":1,"session":"<id>","model":"...","api":"chat","mode":"suggest","root":"...","max_steps":50,"resumed":false,"messages":0,"replay_log":"ok"}` (`max_steps` is the effective per-turn step limit: `50` by default, positive override `N`, or `0` when unlimited). `replay_log` is `ok`, `capped`, or `failed`.

All responses and events carry a strictly increasing `sequence` for the
connection. Events carry `connection_id` and, when applicable, `session`,
`turn_id`, `step_id`, and `request_id`. Tool events retain `invocation_id`
for their start/result pair. When a background result arrives in a later
turn, `origin_turn_id`, `origin_request_id`, and `origin_step_id` identify
the originating call if it was launched on this connection.

Read stdout continuously. A blocked write fails after five seconds.
A failed write, or a write timeout, closes stdout and stdin for this process and
detaches the client. Detach does not cancel the active turn: the turn
keeps running and persists, and the new process reads it back. Pending
approvals, continuations, and questions do **not** survive a detach, even
within `NOOK_RPC_DETACH_GRACE_SECONDS`: `detach()` fails them immediately
with `approval cancelled: rpc client detached` so a blocked turn settles and
releases the session lock instead of remaining wedged until `approvalTimeout`
(because stdin is closed and a new `harness --rpc` process cannot answer an
older connection's in-memory dialogs). Set `NOOK_RPC_DETACH_CANCEL=1`
to cancel the turn instead. That wait is a separate five-second grace
(override it with `NOOK_RPC_DETACH_GRACE_SECONDS`; `0` cancels at
once). The write timeout and the grace add only when cancellation is
enabled. While the client stays connected, a slow reader does not detach
and does not cancel the turn.

### Reconnect flow

1. **Save session and connection identity at startup.** Record `session` and
   `connection_id` from the initial `ready` event (or discover earlier
   connections later with `list_connections`).
2. **Start a new `harness --rpc` process after a disconnect or restart.** The
   old process still holds the session writer lock until its detached turn
   finishes (or until `NOOK_RPC_DETACH_GRACE_SECONDS` expires when
   `NOOK_RPC_DETACH_CANCEL=1`).
3. **Read first or take over the session:**
   - **Read without owning the session:** call `list_connections` with
     `{"session":"<id>"}` (if you did not save `connection_id`) and `replay`
     with `{"connection_id":"<old_id>","resume_session":"<id>","after_sequence":0}`.
     This reads the durable replay log without acquiring the session writer lock.
   - **Take ownership of the session:** wait for the old owner to exit and
     call `resume_session` (or start with `-resume <id>` once it exits), or
     call `steal_session` when an inactive/stale owner must be terminated first.
4. **Page `replay` forward.** Keep calling `replay` with `after_sequence` set to
   `next_after_sequence` while `has_more` is `true`. If a response returns the
   `"cannot fit"` error, read `data.next_after_sequence` (which equals the
   oversized event's `data.sequence`) and pass it as `after_sequence` to skip
   that entry and continue. When `stream_tail_may_be_missing` is true, treat
   streamed text and thinking from unfinished turns as potentially partial.
   Call `history` with `{"session":"<id>"}` and use the committed assistant
   message for display when it exists. Replayed `approval_request`, `continuation_request`,
   and `question_request` events from earlier connections are historical only
   (`pending_approvals` is `[]`); if work stopped on a detached dialog, send a
   new `prompt` after resuming or stealing the session.

`text_delta` and `thinking_delta` coalesce
once the ordinary budget is half full. Once a coalesced delta no longer
fits that budget, it is dropped instead of queued. `output_gap`
(`count` is the omitted bytes) is sent before the next lifecycle or
response frame of that turn, so it precedes `tool_end` and
`agent_settled`. A response can be sent before a still-pending `output_gap`
when the reserve cannot hold both; the gap then precedes the next lifecycle
event. A dropped delta is not assigned a sequence and is not
written to the durable log. Critical lifecycle events
(`turn_started`, `tool_start`, `tool_end`, `approval_request`,
`continuation_request`, `question_request`, `agent_settled`, and
`output_gap`) reserve 64 frames and 8 MiB of the 16 MiB total. `step_discard`
uses that reserve too, so a burst of deltas cannot hide the instruction to
drop a partial reply. A frame inside `Write` still counts toward the 16 MiB
until the write finishes. The
reserve is admission capacity only: accepted frames still leave in
`sequence` order, so a lifecycle event never overtakes an earlier frame.
The ordinary budget is the other 960 frames and 8 MiB. Frames that still do not fit wait in a hold of at most another 16 MiB. Ordinary events already stored for replay may be dropped from that hold. A response, `output_gap`, or critical lifecycle frame is not dropped; if it does not fit, the connection fails. If one of those frames is still held when the process exits, the exit reports `rpc output drain timed out` instead of success. Responses, including a replay
page and a replay error, use the same reserve, so a full delta queue
cannot swallow the reply. Set `NOOK_RPC_OUTPUT_POLICY=disconnect` to fail the
connection when a frame would exceed those bounds instead of dropping
deltas. A replay page is sent only when the encoded page fits the
remaining output budget; otherwise the request returns a `replay deferred` error
and the connection stays up so the client can retry the same `after_sequence`.
If the first unread event plus the response envelope exceeds the 8 MiB frame
limit, `replay` returns a `"replay page cannot fit the output frame limit"`
error whose `data` includes `sequence` and `next_after_sequence` so the
client can advance past it. One output frame is limited to 8 MiB, and an
input frame over 4 MiB is an error.

Replay is persisted alongside the session transcript
(`~/.nook/sessions/rpc-replay/<session>.jsonl`), keyed by
`connection_id`, `session`, and `sequence`.

A harness process restart on the same running host can recover complete
records already written to the file, including writes still in the OS cache.
After a host crash or power loss, the file content durability boundary is
the last successful sync on that log, assuming the filesystem and storage
honor sync and the replay file and its directory entries survive. A sync
covers the retained records written before it. Critical lifecycle events and
replay boundary, omission, and cap markers request a sync when appended.
Ordinary `text_delta` and `thinking_delta` appends leave syncing to a later
write. Replay has no flush interval or delta-count or delta-byte threshold,
so clients should allow for loss of the entire unsynced tail. Storage failure
can also make previously synced data unreadable. Stdout reports frame delivery.

Every file-backed replay page sets `stream_tail_may_be_missing: true`, even
when the file contains all emitted deltas. The reader cannot tell which
appends are absent after a crash. `has_more: false` means paging reached the
end of the available snapshot. `truncated` reports known retention or
omission gaps. Compare the last observed delta sequence for the same session
and connection against the file-backed `latest_sequence`. If the observed
sequence is higher, that delta is outside the available snapshot. The
transcript can supply committed assistant text where available. Recovery of
the original delta stream and any uncommitted text or thinking is best effort.

The in-memory window and the replay window read back from the file each keep
2,048 events or 16 MiB. The file itself stays within 64 MiB by dropping the
oldest connections first (a `replay_rotated` marker names the connection and the
sequence evicted through, so only that connection reports the gap). The latest
connection stays replayable after a restart, including when it is the only
connection and has to keep a recent window of its own events. A single event
that cannot fit
even after that rotation is not stored; `replay_log` becomes `capped` until a
later event fits. `ready`, `get_state`, and each replay page report
`replay_log` as `ok`, `capped`, or `failed` for the log that page reads. A failed write is retried by
reopening the log; a retry does not append a line that is already the file tail.
A line that does not parse is not attributed to any
connection, so it does not mark another connection `truncated`. An unknown
`connection_id` is an error. `new_session`, `resume_session`, and `steal_session`
write a `replay_boundary` marker in the old file and the new file.
`rename_session` moves the same file, so the history stays one log and does not
get a second boundary. `prune_artifacts` also removes replay files that are older than
seven days and no longer belong to a live session, and drops the oldest
unreferenced files when the directory exceeds 128 MiB. Pruning stops if it
cannot tell which transcripts still exist. One
event larger than the per-event cap is skipped by itself
(`skipped_sequences`); earlier events stay. `text_delta` and
`thinking_delta` coalesce under backpressure, and a slow client drops them with an `output_gap` before the connection fails. When the replay window is full,
non-critical events are dropped before `turn_started`, `tool_start`,
`tool_end`, `approval_request`, `continuation_request`, `question_request`,
and `agent_settled`. If the window is
already full of those lifecycle events, the oldest one is dropped so the
newest one is kept. `continuation_request` and `question_request` are fsynced,
the same as `approval_request`. `output_open` reports whether this process can still
write stdout. It stays true on a healthy process that is only reading an
older connection's log.

Requests (each `{"id":"<req>","type":"..."}`; `id` is optional and
echoed in the response):
- `prompt` `{"message":"..."}` → `{"disposition":"started"|"queued","turn_id":"<turn>"}`.
  The response only means accepted; the turn ends with
  `agent_settled`. A second prompt while a turn runs is queued (cap
  64; beyond that an error). A known slash line (`/usage`, `/jobs`,
  `/clear`, `/compact`, `/skill:<name>`, `/sessions`, `/resume <id>`,
  `/steal <id>`, `/rename <old> <new>`, `/plugins`, `/attach [path]`, `/quit`) behaves as the
  matching control request, exactly like the REPL; any other line,
  including an unknown `/foo`, is a task for the model.
- `approval_response` `{"approval_id":"appr-<connection_id>-1","approved":true}` →
  `{"ok":true}`. The approval id comes from the `approval_request`
  event; `id` (the request's own correlation id) is separate. Approval
  ids are unique to the process's `connection_id` (an optional
  `connection_id` field is also checked against the current connection
  when supplied); requests replayed from other connections cannot be
  answered.
- `continuation_response` `{"continuation_id":"cont-<connection_id>-1","decision":"once"|"session"|"deny","updated_args":"{...}"}` →
  `{"ok":true}`. Answers the doom-loop guard's `continuation_request`
  (see below): the model asked for the exact same tool call five
  times in a row. `decision` is `"once"` (run it this once, then the
  streak restarts), `"session"` (never ask again for this exact call
  in this session) or `"deny"` (end the turn). `updated_args` is
  optional: the GUI may let the user edit the repeated call's
  arguments, as a JSON string. This channel is deliberately separate
  from `approval_response`: the question is about the shape of the
  conversation, not whether a tool may act, so no approval rule
  applies to it. Continuation ids are unique to the process's
  `connection_id` (an optional `connection_id` field is also checked
  when supplied); requests replayed from other connections cannot be
  answered. In `-p` print mode (`Headless`), there is nobody to ask: the
  first trip emits a denied tool-error warning and resets the streak, and
  the second trip ends the turn with `repeated_tool_call_denied`. Outside
  `-p` (such as RPC, REPL, or TUI with `--deny-instead-of-prompt`, or when no
  continuation callback is available), the first trip ends the turn
  immediately. When an RPC continuation prompt times out, the turn ends with
  `continuation_timed_out`.
- `subtasks` returns `{"subtasks":[...]}` for the current session. Each live row
  contains `invocation_id`, `tool_call_id`, `transcript`, `background` and
  `status` (`running`, `cancelling` or `settling`).
- With `"background":true`, a `delegate` call emits `subtask_started` and a
  `tool_end` launch acknowledgement with status `background`. Its later
  `subtask_done` event includes the same invocation and tool-call IDs,
  `status`, `output_file` and the terminal receipt in `output` (the receipt may include `report_file`, and in team
  mode `team_hint`; see [usage](usage.md)). A running child's `message_parent`
  call emits a `notice` event and adds a `subtask_message` user entry to the
  parent transcript. The parent
  transcript contains one tool reply for the launch and a turn-internal user
  message of kind `subtask_result` for the finding. On resume, each previously
  committed finding is restored once. An unfinished invocation gets its own
  `interrupted` receipt. Child `step_usage`, `llm_request`, `approval_request`
  and `continuation_request` events carry the delegation's `subtask_id` and
  the child's own `step_id`. On an approval request, `invocation_id`
  identifies the child tool call that needs approval.
- `steer_subtask` takes `invocation_id` and `message` and queues a follow-up from the user for a running child. `{"steered":true}` means the child receives it at a step or tool boundary, including just before it would finish; if the child ends first (cancel, error or step cap), its receipt lists the message as not delivered. `false` means the child is unknown or finishing, or 16 messages or 256 KiB are still waiting.
- `cancel_subtask` takes the `invocation_id` from a `subtask_started` event. The event's `output_file` points to the child transcript. A `{"cancelled":true}` response means cancellation was requested for that child. A stale ID returns `false`. In foreground mode, the parent continues after its `delegate` tool result, whose JSON includes `invocation_id`, `status`, `transcript` and any result text. Live history shows `pending` until a result is committed. On reopen, a finalized child restores its `completed`, `cancelled` or `failed` receipt. An unfinished child restores `interrupted` and its transcript reference.
  A failed child can report `child_deadline`, `child_exit`, `model_unavailable` or `error` in `reason`. The parent can continue after each of these outcomes.
  A child that needs manual approval in print mode or under deny-without-prompt returns `cancelled` with reason `approval_unavailable`. If the RPC connection drops while the child needs a dialog, the reason is `approval_detached`. The protected call is skipped. A live parent can continue with tools its own policy permits. An explicit abort, shutdown or the configured detach cancellation still stops the whole turn.
  The child runs in a separate process. On cancellation the parent gives it 250 ms to finish cooperatively, then terminates its process group (Job Object on Windows). A forced stop returns `status: "cancelled"` and `reason: "forced_stop"`. An unexpected worker exit returns `status: "failed"` and `reason: "child_exit"`. Both results carry the original transcript path. If a dispatched provider request lost its usage report, the parent keeps its pending usage marker for recovery.
- `abort` → `{"aborted":true|false}`. Cancels the running turn and all its delegated children, cancels
  running background jobs belonging to the active session, and
  fails any approval, continuation, or question waiting on a dialog,
  so a turn blocked on approval can still be stopped.
- `question_response` `{"question_id":"quest-<connection_id>-1","answers":[{"question":0,"selected":["Postgres"],"custom":""}]}` →
  `{"ok":true}`. Answers the model's `question_request` (see below):
  one answer per question, `selected` is the chosen option labels
  (several for a multi-select question), `custom` is free text when
  the user answered in their own words instead of picking an option.
  Question ids are unique to the process's `connection_id` (an optional
  `connection_id` field is also checked when supplied); requests
  replayed from other connections cannot be answered.
  Answering fails a turn blocked on a question the same way `abort`
  does when the turn is aborted.
- `clear_queue` → `{"cleared":N}`. Drops queued prompts, keeps
  control items. Send it before `abort`:
  `abort` alone lets queued prompts continue after the turn ends.
- `steer_prompt` `{"turn_id":"<queued>","active_turn_id":"<running>"}` →
  `{"turn_id":"<queued>","active_turn_id":"<running>"}`. Use the ID from
  the queued `prompt` response and the ID from the active `turn_started`
  event. The request schedules the queued text as a user message in the
  running turn. An in-flight model request or tool can finish. At the
  next boundary, the agent skips any remaining calls from the previous
  model response and sends the updated conversation to the model. A
  `prompt_steered` event confirms the message was saved and removed from
  the queue. If the turn ends before the message can be applied, for
  example when its model request budget is exhausted, the prompt stays
  queued for normal execution. Pending attachments
  are consumed by the next standalone prompt. A missing or stale turn
  ID returns an error.
- `steer_prompt` also accepts `{"message":"...","active_turn_id":"<running>"}`
  with an optional active turn ID. The response contains the new `turn_id`
  and a `disposition` of `steered` or `queued`. It precedes any event for
  that prompt. If the requested turn is no longer accepting steering,
  the prompt is queued for standalone execution.
- `get_state` → session/model/api/mode/root, `tool_mode`
  (`"default"` or `"plan"`), `streaming`, `queued`, `messages`,
  `turns`, `total_tokens`, `context_window` and `max_tokens` (the
  effective window and output cap for the current model — the values
  Setup resolved, so a GUI can meter context against the limit the
  compact trigger uses), `max_steps` (the effective per-turn step limit:
  `50` by default, positive override `N`, or `0` when unlimited),
  `undo_turns` (number of turns currently available for `undo`),
  `effort` (the reasoning effort requests use: the `set_effort` override,
  else the model's configured `effort`), `session_effort` (the override,
  `""` when unset), `model_default_effort` (the current model's configured
  `effort`, `""` when unset), and `replay_log` (`ok`, `capped`, or `failed`).
- `list_connections` `{"session":"<id>","after_connection":"<conn_id>"}` → `{"session":"<id>","replay_log":"ok"|"capped"|"failed","has_more":false,"next_after_connection":"...","connections":[{"connection_id":"<id>","current":bool,"oldest_sequence":N,"latest_sequence":N,"truncated":bool}]}`. Lists connection IDs recorded in the session's durable replay log (in log order) plus the active connection (`current: true`), without taking the session writer lock. Omit `session` for the current session; an unknown session id is an error. Results page automatically to fit the 8 MiB frame limit: when `has_more` is `true`, pass `next_after_connection` as `after_connection` on the next request.
- `replay` `{"after_sequence":N,"connection_id":"<id>","resume_session":"<session>"}`
  returns buffered events after that sequence in order, with `connection_id`,
  `session`, `oldest_sequence`, `latest_sequence`, `output_open`, `replay_log`,
  `skipped_sequences`, and `pending_approvals`. File-backed pages also include
  `stream_tail_may_be_missing: true`; pages from the live in-memory window
  omit this field. Omit `connection_id` to use the
  live connection. Set `connection_id` (and `resume_session` when the process
  was restarted onto another session) to read that connection's durable log,
  including after stdout has failed and after a process restart; an unknown
  `connection_id` returns an error. When `has_more`
  is true, pass `next_after_sequence` as `after_sequence` for the next page.
  When it is false, `next_after_sequence` advances through the snapshot.
  If the first unread event plus the response envelope exceeds the 8 MiB output
  frame limit, the server returns an `"error"` frame with
  `data: {"connection_id":"...","session":"...","sequence":N,"next_after_sequence":N,"has_more":bool,"latest_sequence":N}`
  naming the offending `sequence` and giving `next_after_sequence` to pass as
  `after_sequence` to skip it.
  `truncated` signals that some requested events are no longer retained, including
  a single oversized event listed in `skipped_sequences` or a `replay_capped`
  gap crossed by the page. When `skipped_sequences` is too large to fit on a
  single frame, it is paged alongside events in sequence order. `output_open` reports
  this process's stdout. It is false after that stream fails. Reading another
  connection's log does not by itself mean this process's stdout is closed.
  Any `approval_request`, `continuation_request`, or `question_request`
  replayed from another connection is historical only and cannot be
  answered (`pending_approvals` is always `[]`).
- `usage` returns lifetime `session` and `current_run` usage (provider-reported
  counts), `auto_compact_tokens` (the prompt size threshold that triggers
  compaction), `context_tokens` (the prompt token count compared against
  `auto_compact_tokens`: measured `LastPromptTokens` plus estimated delta when
  available, otherwise the local byte/image estimate),
  `context_tokens_estimated` (true when `context_tokens` has no measured
  prompt-token baseline yet, e.g. before the first LLM response or after
  compaction/reset), and `turns`.
- `jobs` → background bash jobs (`id`, `status` [`running`, `done`, or `unknown`], `elapsed` seconds, `command`, plus `cwd`, `output_file`, `pid`, `pgid`, `adopted`, `recovery_note`, `exit_code` when known, and `error` when present).
- `todos` → `{"todos":[{"id":"1","content":"...","status":"pending"|"in_progress"|"completed"|"cancelled"}]}`. Read-only snapshot of the current session's `todo_write` checklist (also routed from `/todo` and `/todos`; cleared on `clear` and session switches).
- `team_status` → `{"team_mode":true|false,"health":{...}}`. Deterministic (zero-LLM) snapshot of team task counts, registered members, stalled members, orphaned members (recorded as running with no live run; the check marks them `stopped`), unattended tasks (`in_progress` with no running delegation; use `team_task` `release`), pending worktrees awaiting `accept`/`discard`, unreachable tasks (`unreachable_tasks`: pending tasks that depend, directly or transitively, on a discarded or missing task and can never start), and blocked deadlocks (also routed from `/team` and `/team status`).
- `stop_job` `{"job_id":"bg-1"}` → explicitly terminates a running/adopted job (also available via `/jobs stop <id>` or `/jobs kill <id>`); refuses `unknown` jobs without signalling. Returns `{"job_id":"bg-1","text":"...","exit_code":...,"output_file":"..."}`.
- `new_session` → `{"session":"<new id>"}`. Starts a fresh session
  and zeroes the runner totals. Session ids are second-resolution
  timestamps; two created in the same second get a `-1`, `-2`…
  suffix, so a new session never reopens the old file.
- `clear` / `compact` → `{"ok":true}` (same as the REPL commands).
  `compact` with a non-empty `message` (or a `prompt` of `/compact <message>`)
  runs as a turn instead: it gets a prompt acceptance response, emits
  `compacted`, answers the message, and ends with `agent_settled`.
- `undo` → `{"restored":["/abs/path/..."]}`. Reverts file edits made during the most recent turn that modified files (same as `/undo` in the REPL; up to 20 turns, capped at 8 MiB/file and 64 MiB total, symlink-safe, cleared on session switch). Returns an error when nothing is recorded to undo.
- `rollback` `{"count":N}` → `{"rolled_back":N,"dropped":M,"messages":K,"archive":"..."}`. Drops the last N turns (default 1) from the session — Codex's `thread/rollback`, the GUI's undo. A turn is one user task plus its replies; the pre-rollback transcript is archived first (like compaction), then the session file is rewritten to the kept prefix. A rollback that removes a compaction message restores the turns it replaced from the pre-compaction archive (named by the message's `compaction.archive` suffix), so `messages` can grow; the audit record then carries `restored=`. Rolling back more turns than exist drops everything; rolling back an empty session is an error. Session usage totals are not rewound.
- `skill` `{"name":"..."}` → `{"loaded":true,"bytes":N}`.
- `attach_image` `{"path":"..."}` → `{"attached":true,"path":"...","media_type":"...","bytes":N,"width":W,"height":H}`. Queues the image for the next turn, like `/image` in the REPL (same caps, same model-input check).
- `attach_file` `{"path":"server.log"}` → `{"attached":true,"path":"server.log","media_type":"text/plain","bytes":N}`. Snapshots a [UTF-8 text file](attachments.md) for the next turn. Relative paths resolve against the workspace. Up to ten files totaling 64 KiB can be queued per turn, subject to the model's input budget.
- `list_pending_files` → `{"files":[{"path":"server.log","media_type":"text/plain","bytes":N}]}`. Lists queued text attachments in order, like `/attach` without a path.
- `attach_document` `{"path":"report.pdf"}` → `{"attached":true,"path":"...","name":"report.pdf","media_type":"application/pdf","kind":"pdf","bytes":N,"extraction":"text","extracted_bytes":N,"truncated":false}`. Extracts and queues a document for the next task turn (like `attach_file`). Supported extensions (case-insensitive): `.pdf`, `.docx`, `.xlsx`, `.pptx`, `.txt`, `.md`, `.csv`; any other extension fails with `attach_document does not support .<ext>`. Relative paths resolve against the workspace. Limits: at most 8 pending documents per message, 24 MiB per file (`document <name> exceeds 24MiB`), 256 KiB rendered prompt text per document (header, fence, and truncation marker included), and 512 KiB rendered prompt text across all queued documents in one message. Text beyond a budget is truncated with `\n[truncated]` and `truncated:true`; once the per-message text budget is exhausted, the document becomes `extraction:"binary"` with `extracted_bytes:0`. Extraction: `.txt`/`.md`/`.csv` are read as UTF-8 text (NUL bytes or invalid UTF-8 degrade to binary), `.docx`/`.xlsx`/`.pptx` from OOXML parts, and `.pdf` via `pdftotext` (must be on `PATH`, first 200 pages, 30s timeout, on Unix a 1 GiB address-space / 20s CPU rlimit, and on Windows a best-effort 1 GiB job-object memory limit, so a hostile PDF degrades to binary instead of exhausting host memory). Extraction failures degrade to `extraction:"binary"` rather than failing the RPC (`attached:true` is returned and the model receives a neutral notice that the content is not included; extracted text is fenced as untrusted reference data); unsupported type, missing/unreadable path, oversize file, and over-count requests return RPC `error`. Before queueing, the candidate next message (queued images/files plus all candidate documents) is checked against the model's context budget; if it exceeds that budget, the RPC fails with `documents exceed the model's input budget; attach fewer or smaller documents or select a larger context window` and leaves previously queued documents untouched. Document prompt text is folded into text content on chat requests and added as text blocks on Anthropic/Gemini/Responses, counted in prompt token estimates, and included in compaction summaries; queued documents are cleared once sent or on new/resumed sessions. `attach_document` runs on the serialized control path (preserving attach/prompt/clear ordering), so a slow extraction (up to the 30s PDF timeout per document) delays queued prompts and controls behind it; `abort` bypasses the queue.
- `list_pending_documents` → `{"documents":[{"path":"...","name":"report.pdf","media_type":"application/pdf","kind":"pdf","bytes":N,"extraction":"text","extracted_bytes":N,"truncated":false}]}` (in queue order, without extracted text). Lists queued documents like `list_pending_files`.
- `clear_pending_attachments` → `{"cleared_images":N,"cleared_files":N,"cleared_documents":N}`. Drops every queued attachment without touching the session; the escape hatch when pending attachments no longer fit the model's budget (for example after `set_context_window` shrinks the window).
- `set_model` `{"provider":"...","model":"...","effort":"high"}` (any may be omitted: no provider keeps the current one, no model takes the provider default; a bare `model` searches the current provider first, then the rest) → `{"provider":"...","model":"...","api":"...","effort":"...","session_effort":"...","model_default_effort":"...","effort_fallback":false}`. Same switch as `/model` in the REPL; `get_state` reports the new model and api at once. `effort` sets the session effort override in the same step, as `set_effort` would; if the new model does not take it, the switch fails and nothing changes. Without `effort`, an override the new model cannot take is dropped and `effort_fallback` is `true`. The effort fields are as in `get_state`.
- `set_effort` `{"effort":"low"|"medium"|"high"|""}` → `{"effort":"...","session_effort":"...","model_default_effort":"..."}`. Overrides the current model's reasoning effort for the rest of the session without writing the config; `""` returns to the model's configured `effort`. `effort` is required, and levels are case-insensitive. A model takes an override when its config has `reasoning: true` or an `effort`; otherwise the request fails and nothing changes. Like `set_model`, it waits behind a running turn and requests queued before it, so the running turn keeps its effort. The override applies to the session's own requests: the fork compaction summary uses it, the flat summary lowers `high` or `medium` to `low` as it does for a configured effort, and delegated subagents keep their model's configured effort. It is not persisted: a new or resumed session starts without it.
- `set_context_window` `{"context_window":N}` → `{"context_window":N,"max_tokens":M,"auto_compact_tokens":T,"context_tokens":C,"context_tokens_estimated":bool}`. Overrides the context window in tokens without writing the config; `0` clears the override and restores the resolved limit (env `OPENAI_CONTEXT_LIMIT`, model `contextWindow`, config `contextLimit`, or default `128000`). Negative values and omitted `context_window` return an error. `max_tokens` is recomputed via `resolveMaxTokens` so shrinking and then expanding or clearing restores the original output limit instead of leaving it permanently clamped. Growing the window clears the `compactThrash` auto-compaction suspension guard without discarding measured `LastPromptTokens`. The override is preserved across `set_model` (matching `--context-limit` and `OPENAI_CONTEXT_LIMIT`) and is not persisted; like `set_model` and `set_effort`, it waits behind a running turn and queued requests.
- `list_sessions` → `{"sessions":[{"id":"...","messages":N,"modified":"...","preview":"...","current":true}]}` (newest first; audit sidecars and pre-compact archives are not sessions).
- `search_sessions` `{"query":"...","count":20}` → `{"matches":[{"session":"...","role":"user"|"assistant"|"tool"|"session","snippet":"...","messages":N,"modified":"...","current":bool}]}`. Case-insensitive full-text search across saved session IDs and transcripts (also routed from `/sessions search <query>`).
- `list_plugins` → `{"plugins":[{"name":"...","version":"...","description":"...","tools":["..."],"state":"loaded"|"disabled"|"skipped","error":"..."}]}` (directory order; `error` only for a skipped plugin, with the load failure as the reason; a disabled plugin's tools list is empty).
- `list_models` → `{"providers":[{"name":"...","api":"...","models":[{"id":"...","name":"...","api":"...","context_window":N,"max_tokens":N,"input":["text"],"reasoning":false,"effort":""}]}]}` (providers sorted by name; the resolved values Setup computes — per-model overrides applied, defaults filled — not the raw config file; a provider's flat model is listed too when it is not in its models array). `reasoning` and `effort` are the model's config values; `set_effort` accepts an override when either is set.
- `list_skills` → `{"skills":[{"name":"...","description":"..."}]}` (the discovered skills, the same listing the system prompt carries).
- `history` → `{"session":"<id>","messages":[...]}`. The session
  transcript in the session-file JSON shape (`role`/`content`/
  `tool_calls`/`tool_call_id`/`images`/`files`). The `files` list on a task
  contains `{ "path": "...", "content": "..." }` snapshots of attached text
  files. Image entries contain metadata and a digest. Defaults to the current session;
  `{"session":"<id>"}` fetches another session's transcript (an
  unknown id is an error). The full history, no truncation — the GUI
  asked for it, subject to the output frame limit. After a `/clear` or a compact the active view only holds
  what the model still sees, so history matches the live context.
  `user` messages with `kind:"turn_context"` are harness mode/plugin snapshots,
  appended after each task. They are turn-internal records, not additional user
  tasks; rollback removes them with their task. Automatic compaction retains
  the active task's snapshot alongside its summary.
  The compaction text is a `kind:"ledger"` or `kind:"summary"` user record.
  Tool batches kept verbatim carry `retained:true`; a `kind:"retained_notice"`
  record introduces those from earlier turns.
  Compaction also retains `kind:"checkpoint"` user records containing versioned
  historical source facts, independent of the model's summary. The latest task
  stays a rollback boundary, with its summary and full facts after it; a preceding
  checkpoint, when present, contains only the earlier baseline. These records do
  not grant approval or certify the current workspace. Tool results and job
  deliveries may carry harness-only `observation` metadata for actual errors,
  output references and job snapshots; provider wire adapters omit that metadata.
- `rename_session` `{"name":"old","new":"new"}` → `{"renamed":true,"from":"old","to":"new"}`. Same rename as `/rename` in the REPL.
- `resume_session` `{"session":"..."}` → `{"session":"...","messages":N}`. Same switch as `/resume` in the REPL; `get_state` reports the new session at once. When another process holds the writer the error is `session is already open for writing` and the session is not taken. Use `steal_session` for that.
- `steal_session` `{"session":"...","rebind":false}` → `{"session":"...","messages":N,"stolen":true}`. The request is the confirmation. The lock is taken and the session reopened as one handoff, matching `harness --resume <id> --steal` and `/steal <id>`. A live owner is terminated only when its host, heartbeat and process identity are proven and the heartbeat is stale. On Unix it is continued, sent SIGTERM, and then SIGKILL only if it still holds the lock and the same owner record is still stale. A refreshed heartbeat stops the steal. The steal fails when the lock is not released. A Linux record from before boot IDs is unproven while that PID exists and is not signalled, whether or not its start ticks still match. If Windows denies the identity query or termination, the request waits up to two seconds for the kernel writer lock. It resumes the existing session if it acquires the lock. Otherwise the error names the denied operation. Close the session from the owning account and retry `resume_session`. A PID that does not exist is a dead owner and may be taken. Windows diagnostics report `status=unknown` when the owner cannot be queried, including access denied, instead of calling it dead. `rebind` adopts a legacy transcript or moves the session, the same consent as `--rebind-session`.
- `prune_artifacts` → `{"deleted_blobs":N,"reclaimed_bytes":N,"deleted_replay_logs":N,"purged_trash":N}`. Purges expired trash entries (older than 30 days) and reclaims unreferenced image blobs older than seven days after scanning session history, archives, recovery records, and active trash entries. Also removes aged or oversized replay logs that no longer belong to a live session; `reclaimed_bytes` includes those files.
- `delete_session` `{"session":"..."}` → `{"deleted":true,"session":"..."}`. Archives another session's owned transcript, archives, audit, recovery records and unshared output family into `~/.nook/trash/sessions/<id>/` (30-day TTL). The current session cannot be deleted (resume or start another one first); an unknown id is an error.
- `list_trash` → `{"entries":[{"id":"...","session_id":"...","deleted_at":"...","expires_at":"...","bytes":N,"corrupt":false,"error":"..."}]}`. Lists trashed sessions newest-first; corrupt manifests are surfaced with `corrupt: true` without blocking healthy entries.
- `restore_trash` `{"trash_id":"..."}` → `{"restored":true,"id":"...","session":"..."}`. Restores a trashed session back into the active sessions directory. Fails without partial state if any destination artifact already exists.
- `purge_trash` `{"trash_id":"..."}` → `{"purged":true,"id":"..."}`. Permanently removes one trash entry (including corrupt entries).
- `purge_expired_trash` → `{"purged":N,"reclaimed_bytes":N}`. Permanently removes trash entries older than the 30-day TTL.
- `set_tool_mode` `{"mode":"plan"|"default"}` → `{"tool_mode":"plan"}`. First-class switch of the loop's tool set (read-only plan mode, or back to the full default set): the same effect as the plan plugin's `/plan` / `/execute`, but it works even when the project has no plan plugin. An unknown or missing mode is an error; switching to the current mode is a no-op. `get_state` and `agent_settled` report the new mode at once. The mode is session-only: a new or resumed session resets it to default.
- `set_team_mode` `{"mode":"on"|"off"}` → `{"team_mode":true|false}`. Dynamically attaches or detaches the opt-in team tools (`team_task`, `team_send`, `team_mailbox`, `team_status`). Normal sessions load none of these tools until enabled (also routed from `/team on` and `/team off`, or `-team` at startup).
- `set_approval_mode` `{"mode":"ask-for-approval"|"approve-for-me"|"full-access"}`
  → `{"mode":"..."}`. Applies immediately and lasts for the life of the
  server process. In-flight tool preparation and automated review use the
  mode captured for that invocation. Pending manual approvals are released
  only if the new mode permits that invocation without approval.
  `suggest` and `auto` are also accepted. The
  `/permissions <mode>` prompt maps to this method, and `/permissions`
  returns `get_state`.
- `command` `{"name":"plan","message":""}` → `{"ok":true,"output":"..."}`. Runs a plugin command by name (`message` is the raw args string, the text after `/name`); same as typing `/name` in the REPL. A `/name ...` prompt line behaves the same way.
- `quit` → `{"ok":true}`, then the process exits 0. It waits for the
  current turn; send `abort` first to quit at once. Closing stdin
  shuts down the same way (orderly). If a response, `output_gap`, or lifecycle
  frame is still waiting behind a full stdout queue when the process exits,
  the process reports `rpc output drain timed out` instead of a clean success.

Events (stdout):
- `turn_started` `{"text":"<first 200 runes of the task>"}`.
- `prompt_steered` carries the active turn in `turn_id` and the consumed
  queued prompt in `origin_turn_id` and `origin_request_id`. The saved
  message has `role:"user"` and `kind:"steering"` in history and belongs
  to the active turn for rollback.
- `text_delta` `{"text":"..."}` — streamed assistant text.
- `thinking_delta` `{"text":"..."}` — one streamed thinking
  fragment (the model's reasoning, not the answer). Deltas only, like
  `text_delta`; no `thinking_start` event.
- `thinking_end` `{"text":"..."}` — the full thinking text for one
  LLM call, so the GUI can replace the accumulated deltas with the
  authoritative text. Emitted only when the thinking is non-empty; a
  call with no thinking emits neither event. Thinking is display-only:
  it never enters `agent_settled.text`, the session file, or
  `history`.
- `llm_request` `{"operation":"LLM call","attempt":1,"request":{...}}` —
  emitted after every HTTP attempt, including retries and failed streams, and
  persisted in the session audit sidecar. `request` includes an opaque `id`,
  `previous_id`, model/API, SHA-256 hashes of the endpoint, session cache key,
  actual request, system, tools, settings and individual wire messages;
  `relation` (`baseline`, `identical`, `append`, `rewrite`), `shared_messages`,
  zero-based `first_changed_message` when an old message changes or is removed,
  and separate scope/system/tools/settings change flags. Relation compares
  messages only: unchanged messages do not guarantee an unchanged tool prefix.
  `started_at`, `request_bytes`, `status_code`, `headers_ms`, `duration_ms`,
  `outcome` and optional `upstream_request_id` correlate latency and errors.
  `headers_ms` measures response headers, not time to the first model token.
  `usage` is present when received, including usage on an interrupted chat
  stream. No prompt content, image bytes, API keys, arbitrary headers or error
  bodies are included. Comparisons are to the previous observed request on the
  client, not server token-prefix measurements. A scope change starts a baseline.
- `step_usage` `{"usage":{"prompt":N,"cached":N,"completion":N,"total":N,"reasoning":N,"cache_usage_reported":true,"cache_reported_prompt_tokens":N}}` — per LLM call. `reasoning` is the thinking
  part of the completion tokens — a subset of `completion`, never an
  extra charge — and is omitted when the provider did not report it.
  `cache_usage_reported` distinguishes an explicit zero from an absent/null cache
  counter; false means unknown, even when `cached` is zero. The optional
  `cache_usage_source` names the provider field. Turn/session totals set reported
  true only when all counted usage reports cache counters, and use `partial` for
  mixed coverage. `cache_reported_prompt_tokens` sums only input with known cache
  counters, so unknown usage is not silently used as a miss-rate denominator.
- `tool_start` `{"tool":"read","args":{...}}` — args as parsed JSON
  (the raw string when unparseable).
- `tool_end` `{"tool":"...","output":"...","truncated":bool,"error":null|"...","detail":"...","count":N}` — output capped at 32 KiB head+tail, like the loop's
  truncation for the LLM view. `detail` carries the write content / edit diff (display-only, never sent to the model); `count` is the
  grep/glob match count (omitted when 0).
- `tool_backgrounded` / `background_wait` / `tool_background_done` —
  the background bash events, the same shapes as the CLI's scrollback
  notices.
- `approval_request` `{"id":"appr-<connection_id>-1","tool":"write","args":{...},"prompt":"Run write ...?"}` — `args` contains the complete invocation, without a preview cap; render it in a scrollable or expandable view. Emitted by the approval bridge (not
  by the loop's `approval` event, which the server ignores to avoid
  sending it twice). The agent blocks until the GUI answers, the RPC
  approval timeout elapses, or the client detaches. The timeout defaults to
  300 seconds and applies only to RPC (`approval_request`,
  `continuation_request`, and `question_request`). It does not apply to the
  REPL or TUI. Set `approvalTimeoutSeconds` in config, or
  `NOOK_APPROVAL_TIMEOUT_SECONDS` (the environment value wins; an invalid
  value emits an operational warning and falls back to the configured or
  default timeout). `0` disables the dialog deadline. Detach, including the
  shutdown that follows a detach, reports
  `approval cancelled: rpc client detached`, not `approval timed out`. A
  pending continuation or question uses the same detach error. An ordinary
  `approval_request` timeout blocks only that invocation (allowing the turn to
  continue) and writes an audit record with `kind: "approval"`,
  `decision: "timed_out"`, `disposition: "timed_out"`,
  `outcome_source: "timeout"`, `approver: "timeout"`, `reason`, `error`,
  `tool_call_id`, and `invocation_id` (distinct from explicit user denial,
  which records `decision: "denied"`, `disposition: "denied"`,
  `outcome_source: "user"`, `approver: "user"`). Manual
  requests can come from `ask-for-approval`/`suggest` and from the
  protected operations still gated in legacy `auto`. Deny-without-prompt
  suppresses them.
- `approval_review` carries `tool`, `tool_call_id`, `invocation_id`,
  `decision` (`approved` or `denied`), and a display `text`.
  The server emits it when automatic review finishes. The GUI sends no
  reply for this event.
- `continuation_request` `{"id":"cont-<connection_id>-1","tool":"read","prompt":"<canonical args>","repeat_count":5,"threshold":5}` — the doom-loop guard: the same tool call (tool name + canonical arguments) was requested `threshold` (default five) consecutive times. A different file, command or error breaks the streak, and a tool result that differs from the previous one for the same call does too (the call is making progress). The agent blocks until the GUI answers with `continuation_response`, the client detaches (`abort`), or the RPC approval timeout elapses (`continuation_timed_out`). A continuation timeout audits `kind: "continuation"`, `decision: "timed_out"`, `disposition: "timed_out"`, `outcome_source: "timeout"`, `approver: "timeout"`, `reason`, `error`, `tool_call_id`, and `invocation_id`; an explicit user denial audits `kind: "continuation"`, `decision: "denied"`, `disposition: "denied"`, `outcome_source: "user"`, `approver: "user"`.
- `question_request` `{"id":"quest-<connection_id>-1","questions":[{"question":"Which database?","header":"DB","options":[{"label":"Postgres","description":"..."}],"multi_select":false}]}` — the model's `ask_user` tool: up to 4 questions, 2–4 options each. The agent blocks until the GUI answers with `question_response`. The answers reach the model as a tool observation; in a headless run there is nobody to ask, so the model gets an observation telling it to proceed with its best judgement and state its assumptions. The TUI does not ask either (same headless observation).
- `stop_blocked` `{"text":"go test failed"}` — a plugin `stop` hook vetoed the turn end (see `docs/plugins.md`). The turn continues; the GUI should show the reason as a notice, not as a failure. After 8 consecutive vetoes the turn is allowed to end anyway.
- `step_retry` `{"text":"LLM call failed (attempt 1/4): LLM API 403 Forbidden: ...; retrying in 2s"}` — a transient LLM failure is being retried; the turn continues. The GUI should show it as a notice, not as a failure.
- `step_discard` `{"text":"LLM stream cut off after partial output (...); discarding the partial reply"}` — the stream was cut off after showing partial text/thinking, and the call is being replayed from scratch. The GUI must drop everything it showed for the current step (text and thinking deltas since the last `step_usage`) before the replay's deltas arrive, or the half-reply will be duplicated.
- `output_gap` `{"count":N,"text":"output skipped streaming deltas while the client was behind"}` — the server dropped `text_delta` or `thinking_delta` bytes because stdout was behind. `count` is the omitted byte count. The turn is still running. Treat the following text as incomplete until the next `step_usage` or `agent_settled`, and use `replay` if the GUI needs the retained record. A gap is not a turn failure.
- `notice` `{"text":"...","job":"bg-1","error":"..."}` — non-fatal operational warning (for example a background-job record persistence failure, a damaged job record quarantined/skipped during recovery, or checkpoint eviction/compaction counts). `job` and `error` are present when applicable; the GUI should show it as a notice without treating it as a turn failure.
  A failed writer lock heartbeat emits one notice per outage, even while idle.
  Its `session` names the affected writer. Refreshes continue with backoff, and
  a failure after a successful refresh starts a new outage.
  If notices accumulate, older ones may omit the underlying I/O error. Each
  outage still has its own notice with the session ID it had at the time.

Transient LLM failures are retried, not fatal: a failed LLM call is
retried up to `maxLLMAttempts` attempts in total (default 4, configurable
1–20; see [configuration](configuration.md)) when the failure is
transient — HTTP 403, 408, 429, 500, 502, 503, 504 or 529, a dropped
connection, or a stream cut off mid-reply — with exponential backoff of
2s, 4s, 8s, 16s (capped at 16s; a provider `Retry-After`/`retry-after-ms`
header raises the delay to `min(max(retryAfter, backoff), 60s)`).
Hard quota/billing exhaustion (e.g. `insufficient_quota`, `credit
balance`) and 401/other non-transient 4xx are never retried; DNS
"no such host" caps the step at 4 attempts and a refused TCP dial at 2
attempts (one retry), whatever `maxLLMAttempts` says — the budget only
ever shrinks within a step, so alternating failure classes cannot raise
it again. Cumulative retry sleep is capped at 3 minutes per step; a
retry that would exceed it fails with `retry wait budget exceeded`
instead of sleeping on. The whole turn additionally shares one budget
across steps: at most one attempt per allowed step plus 40 extra
attempts (90 provider calls at the default 50-step cap) and 10 minutes
of cumulative retry sleep, failing with `turn LLM attempt budget
exceeded` / `turn retry wait budget exceeded` past that. A cut-off stream
is retried too: the partial reply is discarded first (a `step_discard`
event tells the GUI to drop it), so streamed text is never duplicated.
Only a completed message is never replayed: once the done message has
arrived, a later error ends the turn instead. A turn that still fails
reports the attempts used, e.g. `(after 4 attempts)` at the default
budget, in the step error.
- `agent_settled` has separate `reason` (why the turn stopped) and optional
  `outcome` (a task result). `end_turn` alone does not assert completion and
  normally omits `outcome`. A configured required-verification policy reports
  `completed` only after all exact checks pass for the current workspace version.
  Missing, failed or stale evidence receives up to three feedback rounds; another
  failure reports `reason: verification_failed`, `outcome: verification_failed`
  and an error. Verification evidence is persisted as `kind: verification` user
  messages, including invocation, command, cwd, exit code, timestamps and version.
  Error/cap exits report `incomplete`, blocked/denied exits
  report `blocked`, and cancellation reports `aborted`. Stop hooks can supply
  at most three feedback rounds; another veto ends with `reason: stop_cap`,
  `outcome: incomplete` and an error. The final veto is retained in resumed
  conversation context. Completion/required-verification records are a separate
  contract; consumers must not infer `completed` from a missing outcome.
- `agent_settled` — exactly one per turn, whatever happened:
  `{"text":"...","usage":{...},"session_usage":{...},"aborted":false,"reason":"end_turn"|"output_limit"|"max_turns"|"abort"|"error"|"repeated_tool_call_denied"|"continuation_timed_out"|"blocked"|"stop_cap"|"verification_failed","outcome":"completed"|"incomplete"|"blocked"|"aborted"|"verification_failed" (optional),"error":null|"...","tool_mode":"default"|"plan"}`.
  `reason` is the structured terminal reason: `"end_turn"` (the model
  finished), `"max_turns"` (step cap), `"abort"` (the GUI aborted the
  turn), `"error"` (LLM/provider failure),
  `"repeated_tool_call_denied"` (the user denied a repeated call at
  the continuation prompt, or no prompt was available),
  `"continuation_timed_out"` (the `continuation_request` timed out waiting for
  a response, settling with `outcome: "incomplete"` and the timeout error) or
  `"blocked"`
  (three failed tool attempts without proven state or result progress,
  including background failures). `aborted` is
  true only when the GUI aborted the turn — and an aborted turn
  carries no `error` string: cancellation is semantic, not an error.
  Any other failure is in `error`. `text` is the turn's final answer
  even when the turn ended in error: on `"max_turns"` it is the
  step-cap grace summary, on `"blocked"` it is the blocked-grace
  summary (what was verified, what failed, what is left — the grace
  prompt names the blocked reason and the last errors), on `"error"`
  the model's last message — empty only when the turn produced no
  text and the grace call (if any) failed too. The GUI waits for this event, never for the
  `prompt` response. `tool_mode` is the loop's tool mode at the end
  of the turn, so the GUI knows which tools the next turn offers.
- `compacted` `{"messages":N,"summary_tokens":N,"compact_mode":"...","reason":"auto|manual","before_tokens":N,"after_tokens":N,"pruned_outputs":N,"steps_summarized":N,"duration_ms":N,"summary_text":"...","summary_truncated":true,"before_breakdown":{...},"after_breakdown":{...},"retained_messages":N,"archive":"..."}` — a context checkpoint
  succeeded (manual `/compact` or automatic inside the tool loop): the
  history was replaced by a summary or a pruned context. `messages` is the new
  message count; `summary_tokens` is the compact call's completion-token count,
  or zero when no model was called. `compact_mode` is `prune`, `mechanical`
  (step ledger), `summary_fork`, `summary_flat` or `summary`. `reason` is
  `auto` or `manual`. `summary_text` is a bounded UTF-8-safe preview (capped
  at 16 KiB) of the rendered summary/ledger message, with `summary_truncated`
  set when clipped. `before_breakdown` and `after_breakdown` estimate token
  counts by category (`system`, `tools`, `checkpoint`, `summary`, `retained`,
  `other`) using the same estimator as `after_tokens`. `retained_messages`
  counts verbatim tool-batch messages kept across compaction.
  `pruned_outputs` counts pruned tool outputs and stubbed tool-call
  argument bodies. `archive` names the pre-compaction transcript file
  when written. The CLI and TUI print
  `[compact]`; the GUI should still re-fetch `history` when it needs the full
  untruncated session transcript.
- `error` `{"error":"..."}` — protocol-level errors only (a malformed
  line, an unknown request type). Turn errors go through
  `agent_settled`.

`tool_end` and `tool_background_done` include `status` (`success`, `error`,
`background`, or `deferred`). `deferred` is a `tool_end` for a call skipped
pending updated project guidance; the call did not execute and has no `error`.
Bash results include `exit_code` and `output_file` when available. `exit_code: 0` is preserved. `agent_settled.reason: output_limit`
means the provider stopped with incomplete output; unfinished tool arguments
are never executed. History messages may carry `kind`, `tool_error` and
`finish_reason` metadata; these fields are not forwarded as provider inputs.

Expired approval/question/continuation requests no
longer accept replies; the client should dismiss pending prompts on settlement.
