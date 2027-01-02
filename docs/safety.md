# Approval and tool safety

In `ask-for-approval` mode, write, edit, Bash, webfetch and plugin calls
ask first. Plain mode reads the answer from stdin, the TUI shows a dialog,
and RPC waits for its client. Read, grep, glob and `load_skill` are
exempt. Print mode (`-p`) refuses any call that would ask the user.

In `approve-for-me` mode, the configured model receives the original task,
the user's answers to questions in the same turn, and the effective tool
arguments in a separate, tool-free request. Bash reviews include the
resolved working directory. The executor checks its identity before launch
and refuses the command if the directory has changed. The reviewer has
45 seconds per call. Failure, timeout or an invalid response refuses the
call. Decisions use the same provider credentials, and their tokens
count toward usage.

In `full-access` mode, the approval gate is disabled, including for
protected writes and host Git status. Tool validation, path restrictions,
the denylist and a configured Bash sandbox still apply.
`--deny-instead-of-prompt`, `OPENAI_DENY_INSTEAD_OF_PROMPT=1` or the config
field `denyInsteadOfPrompt` refuses any call that still needs approval
without asking the user or reviewer, and denies doom-loop continuation
prompts immediately (or after one warning in `-p` print mode).

What is enforced:
- read/write/edit/grep/glob paths are jailed to the workspace root
  (`..` and symlink escapes refused). File and image operations use
  `os.Root`, which also protects the open/write operation against symlink
  swaps. Search subprocess paths are checked before launch; bash starts
  in the root.
- bash has a timeout (default 120s, per-call up to 600s,
  `-bash-timeout` / `OPENAI_BASH_TIMEOUT_SECONDS`) and a 64 KiB
  output cap.
- A denylist refuses the obvious catastrophes before they run:
  `rm -rf /` (or `~`), `mkfs` with a device, `dd` to a device,
  writes into `~/.ssh` / `~/.aws` / `~/.config/gcloud` / `~/.kube` /
  `~/.docker`, and anything touching the Docker socket.
- Every approval decision and every continuation denial or timeout records
  structured classification fields in `<session>-audit.jsonl` alongside Bash
  runs and tool-policy denials (`continue once` and `continue for the session`
  proceed without writing a continuation audit entry):
  - `kind`: `"approval"` for approval prompts/reviews, `"continuation"` for
    doom-loop continuation denials and timeouts, `"denied"` for policy/plugin/
    progress-guard/denylist refusals, and `"bash"` for command executions.
  - `decision` and `disposition`: `"approved"`, `"denied"`, `"timed_out"`
    (with `disposition: "errored"` and `decision` omitted when an approval fails
    with a transport detach, cancellation, or reviewer error).
  - `outcome_source` (alongside `approver` for approval/continuation outcomes):
    `"user"`, `"reviewer"`, `"policy"`, `"timeout"`, `"detached"`,
    `"cancelled"`, `"plugin"`, `"progress_guard"`, or `"denylist"`.
  - Approval and continuation timeouts preserve `approver: "timeout"`, `reason`,
    `error`, `tool_call_id`, and `invocation_id` for correlation without
    error-text parsing.
  - When a running Bash command exceeds its deadline, its completion records
    `kind: "bash"`, `disposition: "timed_out"`, and `outcome_source: "timeout"`
    alongside the exit code, diagnostic text, and invocation and tool-call IDs.
  - Read compatibility (`tools.AuditEntry.Classify()`): legacy entries written
    without `disposition`, `outcome_source`, or `kind: "continuation"` normalize
    records with `approver: "timeout"` to `disposition: "timed_out"` and
    `outcome_source: "timeout"` (and legacy `kind: "denied"` + `approver:
    "timeout"` to `kind: "continuation"`), fall back from `decision` and
    `approver` for prior approvals/denials, and keep `tool_call_id` and
    `invocation_id`. Legacy Bash rows with only a timeout diagnostic retain
    an empty disposition and outcome source.
- webfetch refuses private, loopback (except localhost, kept for the
  user's own dev servers), link-local and cloud-metadata addresses
  before any network use, and never follows a redirect to another
  host — it reports the target instead. The connection is then
  pinned to one of the addresses the check already validated
  (transport-layer IP pinning), so a DNS record cannot change
  between the check and the dial; TLS still verifies against the
  hostname. Pinning is skipped when a proxy is in use — the proxy
  dials the target itself. It returns Markdown by default, in
  30,000-character pages (`offset` pages on), and caches a fetched
  page for 15 minutes.
- `--sandbox` (also `NOOK_SANDBOX=1` or config `sandbox`) runs bash
  calls under bwrap (bubblewrap, Linux only): the filesystem outside
  the workspace is hidden behind a fresh tmpfs root, then only /usr
  and /etc come back (read-only), plus /proc, /dev, a fresh /tmp and
  the workspace itself (read-write, HOME set to it). A sandboxed bash
  cannot write outside the root; the network is NOT blocked, and each
  call gets a fresh /tmp. Setup fails fast when bwrap is missing or
  cannot create a sandbox here (unprivileged user namespaces
  disabled). read/write/edit run in-process and are jailed by the
  harness itself, not by bwrap.
  Host-side Git that reads a writable delegate's worktree after the child
  ran (change summary, saved patch, `team_task` `accept`) passes the
  worktree's Git directory recorded at creation and the work tree
  explicitly, with `core.fsmonitor` and hooks off and external diff
  drivers disabled, so a child that rewrites the worktree's `.git` file
  cannot point it at configuration that runs programs on the host.
  Writable delegation is refused in an untrusted workspace.
  The fixed `git_status` lookup in a trusted workspace also runs on the host
  so linked worktrees can read their Git metadata. With the Bash sandbox
  enabled, the approval gate covers this lookup except in `full-access`
  mode. The tool takes no caller-supplied arguments.
- The persistent-memory index injected into the system prompt escapes stored
  keys, tags and snippets (so memory content cannot forge prompt structure
  such as a closing `</persistent_memory>` tag), labels project and global
  memories in separate sections, and declares them historical data, not
  instructions. In an untrusted workspace only global memories are injected;
  that workspace's project memories are withheld until it is trusted.
  Memory saves cap tags (32 per entry, 64 bytes each) and each scope file
  is read under a 16 MiB cap; rendering bounds crafted oversized fields,
  and one corrupt or oversized scope file does not suppress the other.

What is NOT promised (residual risk — run on disposable copies or in
a container):
- The denylist is pattern matching over the command text; it can be
  bypassed with variables, quoting, or indirection.
- Without `--sandbox`, bash is only started in the root — once a bash
  call is approved it can `cd` out and write anywhere, including
  paths the write/edit tools refuse. Denying write/edit does not stop
  bash from writing.
- There is no OS sandbox by default; the denylist and jail are harm
  reduction, not isolation. `--sandbox` adds one for bash only.

Cancellation stops a foreground bash process tree. An explicit abort also
cancels background jobs belonging to the active session; normal turn cleanup
leaves them running. Switching sessions isolates job results, approval guards,
read snapshots and queued images. Background completions keep their owner's
audit destination after a switch. Job ownership survives switches within the
process. On session reopen after a crash or restart, persisted jobs are re-adopted once
live OS process identity (`PID`, `PGID`, and start token) is verified (with
transient initial inspection errors keeping the job `running` and stoppable
under guarded stop checks rather than marking it `unknown`). Both exited leaders
and reused leader PIDs with no pending cleanup and no independent surviving
verified group are marked `unknown` without sending signals or replaying
commands. When an exited or PID-reused leader has pending cleanup or surviving
descendants matching an independent persisted group proof, recovery revalidates
those descendants, stops them and marks the job `done` (or keeps it `running`
and stoppable on transient cleanup failure, marking it `unknown` only on
identity mismatch). Output captured before the crash remains readable via its
session-owned path (with the live stdout/stderr pipe having closed at process
exit).

Search subprocesses are not an OS sandbox: a concurrent path replacement
after validation remains a race. Use the sandbox or a disposable workspace
when files may be changed by untrusted processes.

## Delegated subagents

- A child never has more than the parent. A user-defined type's tools are
  intersected with the parent's, and writable types run only in a temporary
  worktree with the usual `writable` approval. The worktree is not a sandbox:
  without `sandbox`, a child's shell can write elsewhere.
- `.agents/agents/` is a protected path, read only in a trusted workspace.
- MCP servers stay in the parent process. A child asks the parent to call a
  tool, and the parent runs it only if it granted that tool to that child,
  whatever the child claims. The child applies the approval policy first.
- Only messages from the user (RPC `steer_subtask`) inform a child's automatic
  approvals. Messages from teammates or the parent model, and messages added to
  the lead's conversation, never count as user authorization.
