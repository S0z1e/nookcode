# Architecture & Layout

`nookcode` is a pure-Go coding agent harness organized around three binaries in
`cmd/` and focused internal packages grouped by layer.

## Commands (`cmd/`)

```
cmd/nookcode/                 // CLI: REPL, -p print mode, --resume, --rpc, -doctor, -check-plugin, -version
cmd/nook-eval/                // deterministic & live scenario evaluation harness
cmd/nook-package/             // reproducible cross-platform release archive builder
```

## Core runtime (`internal/`)

```
internal/agent/               // agent loop, task runner, compaction, approvals, deferred tools, delegation & team
  loop.go, task_run.go        // single loop (LLM -> tool -> observe) & cohesive per-turn runner
  compact.go, checkpoint_state.go, prompt_view.go, guidance.go  // context budget, pruning & prompt caching
  compact_{plan,ledger,retain,body,summary,prompt,threshold,read}.go // mechanical ledger, retention, summaries
  deferred.go                 // deferred tool registry, tool_search & tool_call proxy (unwrapToolCallProxy)
  approval.go, approval_review.go, doomloop.go, breaker.go, active_deadline.go  // safety & loop guards
  subtask.go, subtask_context.go, background_subtask.go, worktree.go  // delegation & worktree snapshots
  subtask_profile.go, subtask_control.go  // delegate profiles/limits/agent types & the subtask list/steer/cancel tool
  child_messages.go           // message_parent relay queue, report files for long child answers
  subtask_steer.go, subtask_mcp.go            // acknowledged follow-ups & MCP relay to the parent
  investigation_{host,http,model,worker}.go  // isolated child-model delegation relay
  team.go, team_monitor.go    // opt-in team task board, mailbox relay & deterministic deadlock/orphan checks
  prompts/                    // embedded lightweight system prompt (system.md)
internal/app/                 // startup, config/trust wiring, REPL runner, Slash registry, ReloadPlugins, close
internal/rpc/                 // --rpc JSONL stdio server, protocol, dispatch, dialogs, steering, output hold
internal/llm/                 // OpenAI Chat & Responses, Anthropic Messages, Gemini SSE, images, retry, guards
internal/eval/                // deterministic suite & live scenario runner (used by cmd/nook-eval)
```

## Tools, sandbox & workspace safety

```
internal/tools/               // built-in tool definitions, generic dispatch, bash jobs & OS isolation
  definitions.go, dispatch.go, executor.go, invocation.go, mutation.go, audit.go
  read.go, write.go, edit.go, edit_text.go, edit_mutex.go, apply_patch.go, atomic_write.go, undo.go
  bash.go, bash_directory.go, jobs.go, jobs_lifecycle.go, output.go, sandbox*.go, process_*.go
  grep.go, glob.go, glob_match.go, git_status.go, image.go, attachment.go, todo.go, team.go
  webfetch.go, websearch.go, html2md.go, ssrf.go, deny.go, path_window.go
internal/fileguard/           // OS-level workspace confinement & symlink-escape checks
internal/workspace/           // canonical path, volume/dir identity & workspace trust tracking
internal/verification/        // evidence, policy, root anchoring & workspace snapshots
internal/approvalmode/        // approval mode enum (ask-for-approval, approve-for-me, full-access)
internal/workdir/             // working-directory resolution helpers
internal/toolargs/            // JSON Schema validation/slimming helpers for tool definitions
```

## Persistence, config & context

```
internal/session/             // JSONL transcripts, locking/leases, resume/replay, trash, search, artifacts
  session.go, operations.go, manage.go, search.go, trash.go, export.go, rollback/tail helpers
  subtask.go, background_subtask.go, images.go, artifacts.go, artifact_metadata.go
  team.go, team_mailbox.go    // team task board (team/tasks.json) & member mailbox (mailbox/*.jsonl)
  lock*.go, lease.go, binding.go, invocation.go, output_owner.go, retention.go
internal/checkpoint/          // checkpoint codec, merge, eviction & validation
internal/config/              // JSON config schema, credentials, load, resolve & validation (stdlib only)
internal/memory/              // persistent cross-session project/global markdown notes
internal/guidance/            // scoped project guidance discovery & ancestry resolution
internal/skills/              // .agents/skills/*/SKILL.md discovery & reference loader
internal/subagents/           // .agents/agents/*.md delegate agent types (profile, tool subset, steps, model)
```

## Extensibility & protocols

```
internal/plugins/             // embedded JS plugins (moejs): discovery, trust, host API, hooks, restart/backoff, check
internal/hooks/               // declarative shell hooks (PreToolUse, PostToolUse, Stop, SessionStart)
internal/lsp/                 // lazy stdio Language Server Protocol client & idle-evicting manager
internal/mcp/                 // MCP client (stdio & Streamable HTTP transports, lazy mount dedup)
```

## Shared utilities & packaging

```
internal/buildinfo/           // shared release version & user-agent string
internal/endpoint/            // LLM provider endpoint normalization
internal/failureguard/        // structured unresolved-failure retention guard
internal/filelock/            // cross-process advisory file locks (unix/windows)
internal/input/               // REPL line/prompt input helpers
internal/privatefile/         // restrictive-permission file creation helpers
internal/release/             // release archive builder helpers (used by cmd/nook-package)
internal/textutil/            // UTF-8 rune-boundary truncation & text utilities
```
