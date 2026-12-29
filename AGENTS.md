# AGENTS.md

Nook Code (`nookcode`) is a lightweight coding agent harness in Go: CLI/REPL,
headless `-p`, and JSONL stdio `--rpc` for GUIs, with MCP, LSP, shell hooks,
and an embedded JS plugin runtime (`moejs`).

**Read [docs/architecture.md](docs/architecture.md) before changing code.**
Also read the relevant doc when touching its area:
[safety](docs/safety.md) (approvals, jail, sandbox),
[rpc](docs/rpc.md) (wire protocol),
[plugins](docs/plugins.md) (JS host API & trust),
[configuration](docs/configuration.md) (schema & merge rules),
[usage](docs/usage.md) (modes, commands, team/subtask flow).

## Hard rules

- **Pure Go, cross-platform.** Keep core code cgo-free and stdlib-leaning;
  `GOOS=linux go build ./...` and `GOOS=windows go build ./...` must pass.
  Guard Unix-only syscalls/process tests (`syscall.Kill`, FIFOs, etc.) with
  build tags.
- **Never trust model input or untrusted project dirs.** Caller identity
  (e.g., `team_send` sender, `team_mailbox` owner) must come from runtime
  delegation/supervisor context, never tool arguments. Do not record a plugin
  name as `seen` before passing the trust check so untrusted repos cannot
  shadow `~/.nook/plugins`. Workspace writes (including task `accept`
  `git apply`) must be all-or-nothing, refusing plan mode, conflicts,
  outside-workspace paths, protected paths, and symlink escapes.
- **Ownership, lifecycle, and cleanup.** Validate inputs (e.g., `task_id`)
  *before* creating worktrees. Reserve team task IDs and member names
  in-process before launch, and guard completion writes by invocation
  ownership so stale runs cannot overwrite newer ones. Settle tasks after
  final status; clean up replaced, failed, and mid-run-settled worktrees and
  clear registries on session reset/close. Keep deadlock detection scoped to
  the task board, not unrelated subtasks. Make `Close` idempotent
  (`sync.Once`), kill full process groups on timeout/cancel, and deduplicate
  concurrent startups/mounts.
- **Bounded, safe persistence & UTF-8.** Guard session/team/subtask file
  reads with `checkRootRegularOrMissing`, `os.SameFile`, link checks, and
  size caps; write shared stores atomically (`fsync` + rename) under advisory
  locks. Skip corrupt JSONL lines (torn appends) via `truncated` instead of
  failing subsequent reads, and use bounded tail APIs (`ReadTeamMailboxTail`).
  Reuse `replayTranscript` (with `OutputID` verification and
  `RepairToolBatches`) for resume/replay. Always truncate text and thinking
  on UTF-8 rune boundaries. Preserve hard caps on undo memory, SSE/LSP/MCP
  payloads, `pendingSteers`, and resume reads.
- **Synchronized state & tool wiring.** `ReloadPlugins` must update
  `Cfg.Tools` via `SetBaseTools` (which preserves `tools.TeamToolDefs()` and
  searched deferred tools through `rebuildToolsLocked`), and rebuild the
  deferred tool directory from `baseSystem`. Snapshot mutable state (plugins,
  `teamMode` as `atomic.Bool`, `Job.ProcessID`) across goroutines so
  `-race` stays clean. Always unwrap deferred `tool_call` proxy arguments
  (`unwrapToolCallProxy` in `internal/agent/deferred.go`) before inspecting
  delegated tool arguments. Keep foreground and background provider relay
  slot caps separate.
- **Prompt cache stability.** Keep tool schemas immutable across Plan Mode
  and `graceCall`, keep project guidance append-only across turns, maintain
  deterministic ordering for memory index / MCP tools / custom servers, and
  isolate prompt cache state for approval review and subagents.
  One deliberate, configurable exception: when `deferredTools` is enabled,
  `mountSearchedTools` defaults to `true` and a `tool_search` that finds new
  tools extends the wire `tools` list on the next request. On providers that
  place `tools` before the system prompt (such as Anthropic), that invalidates
  the cached prefix; this is an intentional trade-off for calling searched
  tools directly. Setting `"mountSearchedTools": false` restores an immutable
  wire tool list (searched tools stay callable through `tool_call` only).
  When mounting is enabled, prefer batching parallel `tool_search` calls to
  minimize prefix invalidations.

## Feature checklist

- **New tool:** `internal/tools/definitions.go`, `internal/tools/dispatch.go`,
  approval rules (`internal/agent/approval.go`), `tool_call` proxy unwrap if
  inspected, and child relay if exposed to named team members.
- **New slash command:** reserve in `builtinCommands`
  (`internal/plugins/host.go`) to prevent plugin shadowing, wire in
  `internal/app/commands.go`, and update [docs/usage.md](docs/usage.md).
- **New config field:** `internal/config/schema.go`, `validate.go`, merge in
  `load.go`/`resolve.go`, `config.example.json`, and
  [docs/configuration.md](docs/configuration.md).
- **RPC change:** `internal/rpc/protocol.go`, `dispatch.go`,
  `server.go` (snapshot safety for reader goroutines), and
  [docs/rpc.md](docs/rpc.md).
- **Team/subtask state change:** file/size/corrupt-line guards in
  `internal/session`, invocation ownership checks, and worktree cleanup on
  every error/replace path.

## Commands

```sh
git config core.hooksPath .githooks          # enable repo pre-commit hook (once per clone)
gofmt -l .                                   # must be clean
go vet ./...
go build ./... && GOOS=linux go build ./... && GOOS=windows go build ./...
go test -race ./... -timeout=10m             # matches Linux CI
go test ./internal/plugins ./internal/config ./internal/rpc ./internal/app
go run ./cmd/nook-eval > /tmp/nook-scenario-baseline.json
go run ./cmd/nook-package -targets "$(go env GOOS)/$(go env GOARCH)" -version dev -out dist
```

## Testing & git hook

- **Never rely on wall-clock timing in tests.** Wait on channels, events, or
  conditions (e.g., `turn_started`, detached load entry) rather than adding
  `time.Sleep` or bumping timeouts. A test that fails under load has a race
  to fix, not a sleep to lengthen.
- **Pre-commit hook (`.githooks/pre-commit`):** inspects staged `.go` index
  contents for `gofmt` compliance and enforces a non-test file size limit
  (`MAX_GO_LINES=700`, warning at `WARN_GO_LINES=600`). Existing files already
  over 700 lines are ratcheted: bugfixes may keep or shrink their line count,
  but cannot grow them further.
