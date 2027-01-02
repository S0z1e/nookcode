# Configuration file (JSON)

Model setup lives in a JSON file instead of a dozen exports, following
the `models.json` shape.
Two files, merged field by field after the workspace is explicitly trusted
(project wins where it sets a value):

- global: `~/.nook/config.json`
- project: `<root>/.nook.json`

Workspaces start untrusted. Run `nookcode --workspace-trust trust` to save
trust for this canonical directory.
Future runs reuse the decision. `--workspace-trust untrust` revokes it.
Decisions live under `~/.nook/trust/`, bind the directory identity,
including creation time, and do not apply to child or replacement directories.
Case/Unicode aliases of the same directory share the decision. Filesystems
without a creation identity remain untrusted;
global and explicit configuration still work there. Older trust-record formats
require a new explicit decision.

Untrusted workspaces use global configuration; project config, plugins,
project instructions, project skills and `git_status` are disabled.
Explicit CLI flags and `--config <path>` remain direct user choices; an
explicit config does not enable project plugins. Trust takes effect on the
next process start. It allows project configuration and executable plugins;
it does not create an OS sandbox. RPC `get_state.workspace_trusted` reports
the active decision.

```json
{
  "defaultProvider": "example-anthropic",
  "defaultModel": "example-reasoning-model",
  "providers": {
    "example-chat": {
      "baseUrl": "https://api.example.com/v1",
      "api": "openai-completions",
      "apiKey": "$EXAMPLE_API_KEY",
      "models": [
        {"id": "example-chat-model", "contextWindow": 1000000, "maxTokens": 16384,
         "input": ["text", "image"],
         "samplingParams": {"temperature": 0.7}}
      ]
    },
    "example-anthropic": {
      "baseUrl": "https://api.example.org/v1",
      "api": "anthropic-messages",
      "apiKey": "$EXAMPLE_API_KEY",
      "models": [
        {"id": "example-reasoning-model", "reasoning": true, "contextWindow": 256000, "maxTokens": 16384,
         "input": ["text", "image"]},
        {"id": "example-chat-model-2", "api": "openai-completions"}
      ],
      "investigationModel": "example-chat-model-2"
    }
  }
}
```

A provider must be configured by the user — there is no built-in
default provider. With no config file, or a config with no provider,
setup fails with "no providers configured". A new provider needs a
`baseUrl` and an `api` at provider or model level.

Each `models` entry's only required field is `id`. The rest is
optional, with defaults: `contextWindow` 128000 (drives the
compact trigger), `maxTokens` 16384, `reasoning` false,
`input` `["text"]`. The rest has no default: `name`, `api` and
`baseUrl` (override the provider's), `effort`, `samplingParams`, `headers`.
`api` accepts the long spellings and the short names:
`openai-completions` = `chat`, `openai-responses` = `responses`,
`anthropic-messages` = `anthropic`, and `google-generative-ai` = `gemini`.

`apiKey` accepts a literal key or a `"$NAME"` / `"${NAME}"` environment
reference. An unset referenced variable is an error; `!command` is not supported.
Global and explicitly selected config files may omit `apiKey` to use
`OPENAI_API_KEY`. A provider introduced by project config must explicitly
declare its credential, for example `"apiKey": "$OPENAI_API_KEY"`.
`headers` (provider and per-model, model wins) accept the same
`$NAME` references; auth headers are never taken from them.

Credentials are bound to the endpoints declared by their configuration
source. A project override of a provider or model `baseUrl` cannot silently
inherit a global API key or header at the new destination. Declare `apiKey`
and any inherited headers explicitly alongside the new endpoint, or configure
a separate provider globally. A model-only override that keeps the endpoint
continues to inherit credentials. Startup and `/model` use the same check.
The direct `OPENAI_BASE_URL` environment override remains a user choice.
Provider HTTP redirects are rejected, including redirects to another API
path, so custom credential headers cannot be forwarded automatically.

`samplingParams` (e.g. `temperature`, `top_p`) is merged into every
request body of the two OpenAI modes only; Anthropic
ignores it. Structural keys (`model`, `messages`, `tools`, `stream`,
`max_tokens`, …) are never overridden by it.

For Anthropic, the optional per-model `thinking` selects `adaptive` or
`enabled` when `effort` is set. By default known Claude 4.6+ IDs use adaptive
thinking plus `output_config.effort`; older Claude and unknown gateway IDs
retain manual budgets. Set `thinking` explicitly for model aliases.
Manual thinking requires `maxTokens` greater than 1024. Anthropic response
blocks (including opaque signatures) are persisted for replay through tool
loops; signatures and redacted data are never rendered as text.

`effort` (`low`, `medium` or `high`; empty means the provider
default) is how hard a reasoning model thinks, sent per API shape:
chat sends `reasoning_effort`, responses sends
`reasoning: {"effort": ...}`, and Anthropic sends
`thinking: {"type": "enabled", "budget_tokens": ...}` with a budget
of maxTokens/16, /4 or /2 (at least 1024 tokens, always below
maxTokens — with the default maxTokens of 16384 that is 1024, 4096
or 8192). A model that does not reason ignores it. `effort` is
per-model, so switching models with `/model` (or RPC `set_model`)
carries each model's own effort. RPC `set_effort` overrides it for the
rest of a session without writing the config; a model takes the
override when it has `reasoning: true` or an `effort`. `maxTokens` is sent by
all three modes (chat: `max_tokens`, responses: `max_output_tokens`,
anthropic: `max_tokens`). `input` declares what the model accepts
(`["text"]`, or `["text", "image"]` for image input — see
[images](images.md)).

`investigationModel` on a provider selects the default model for a `delegate`
subtask (read-only or writable, foreground or background). A child's model is
the first of: the `model` argument of the `delegate` call, the `model` of its
agent type, `investigationModel`, then the parent model. `inherit`, or the
parent's own model ID, keeps the parent model.
The ID must be that provider's `model` or one of its `models` entries,
and it must resolve to the parent's effective base URL, with the usual
endpoint-bound credential check.
The child uses the selected model's API, supported inputs, context
window and output limit; the parent's client stays as it was.
The same checks apply to a requested model. An unknown or ineligible ID fails
that investigation with `model_unavailable` and does not contact the provider.
Child token usage is added to the turn's usage. Project values of this field
follow the same workspace trust rule as the rest of the file.

Merge rules: a project file's `models` list replaces the provider's
whole list; a `baseUrl`/`headers`-only override keeps the
provider's models. Values are validated on the merged result, not
per file. Unknown fields are rejected, so a typo fails fast. A
`"$schema"` key is accepted and ignored. The top-level `baseUrl` /
`api` / `model` fields are a shorthand for a single provider without
the `providers` map. The `mode` field accepts `ask-for-approval`,
`approve-for-me`, `full-access`, and the legacy values `suggest` and
`auto`. The `-mode` flag takes precedence. Other top-level knobs include
[`maxSteps`](#per-turn-step-limit) (per-turn agent step limit),
[`maxFailedFixAttempts`](#failed-fix-attempt-limit) (consecutive failed
tool attempts before the turn is blocked; default 3),
`bashTimeoutSeconds`,
[`bashOutputInlineMaxBytes` / `bashOutputHeadLines` / `bashOutputTailLines`](#bash-output-limits)
(inline `bash` result cap and head/tail line counts; defaults `8192` / `10` / `30`),
`approvalTimeoutSeconds` (RPC dialogs only:
approval, continuation, and question requests; default 300;
`0` disables the dialog deadline; `NOOK_APPROVAL_TIMEOUT_SECONDS`
overrides the file and warns if invalid), `bgThresholdSeconds` (`0`
disables backgrounding), `backgroundMaxLifetimeSeconds` (default 7200 / 2 hours;
`0` disables the lifetime cap; `OPENAI_BACKGROUND_MAX_LIFETIME_SECONDS` and
`-bg-max-lifetime` override), `denyInsteadOfPrompt`, `contextLimit`,
`anthropicMaxTokens`, `tuiTheme`
(`default|terminal|catppuccin-mocha`), and the
[delegated subtask limits](#delegated-subtask-limits). Precedence is flag >
environment variable > model value > project file > global file > the
default, so existing flag/env usage keeps working unchanged.

### Delegated subtask limits

`maxBackgroundSubtasks` sets how many `background:true` children may run
at once (`0`–`16`; `0` or unset uses 2). `subtaskMaxSteps` sets each
`delegate` profile's step cap, `{"explore": 8, "reviewer": 12, "coder": 20}`
by default; each field is `1`–`500`, and an omitted field keeps its default.
A project file overrides the global file field by field. An agent type's
`maxSteps` replaces its profile's cap, and the parent's own step limit still
bounds every child. `subtaskTimeoutSeconds` bounds each child's active run
time (`30` up to the duration maximum; unset uses 300). Approval and
continuation waits do not count against it.

```json
{ "subtaskMaxSteps": { "coder": 60 }, "subtaskTimeoutSeconds": 900 }
```

`bashEnv` replaces the list of environment variables inherited by Bash,
including background and sandboxed jobs and Bash run by a `delegate` child. Omit it for OS basics: `PATH`,
`HOME`, user/shell/locale/terminal names, temporary-directory variables,
and Windows system/profile/application directories. Provider keys, arbitrary
application variables, proxy/SSH-agent settings and shell startup variables
are excluded by default. Add required variables explicitly, for example
`"bashEnv": ["PATH", "HOME", "LANG", "GOCACHE", "HTTPS_PROXY"]`.
An empty list (`"bashEnv": []`) disables optional inheritance; Windows may
retain required system variables, and Bash may initialize its own variables.
Project overrides require workspace trust. This controls
environment inheritance; Bash retains its existing filesystem permissions.

With that file in place, `harness` needs nothing but the keys — no
`OPENAI_BASE_URL` / `OPENAI_MODEL` / `OPENAI_API_MODE` exports.
Switch providers without editing the file:
`harness -provider example-chat`. Switch models:
`harness -model example-chat-model-2`. Point at one file
explicitly: `nookcode -config /path/to/config.json`.

## Per-turn step limit

The CLI accepts Go integer syntax for `-max-steps`. For example,
`-max-steps 50` allows 50 steps, `-max-steps 050` allows 40 (octal), and
`-max-steps 0x10` allows 16 (hexadecimal). The flag also accepts `0b`
for binary, `0o` for octal, and underscores between digits. In a JSON
configuration file, write an unquoted decimal integer such as
`"maxSteps": 40` or `"maxSteps": 16`. The literals `050` and `0x10` are
invalid JSON.

When the flag is omitted, the trusted project setting takes precedence.
A project file that omits `maxSteps` or sets it to `null` inherits the
global value, including zero. If neither file sets a value, the limit is
50. The merged configuration (or the single file named by `-config`)
must pass validation before a flag can override it. A negative `maxSteps`
at that point is an error. The flag rejects negative values during parsing.
An explicit `-max-steps 0` or `"maxSteps": 0` disables the step cap.

In Go, constructing an `agent.Config` with `MaxSteps` set to zero selects
the default of 50. A positive value sets the cap and a negative value
disables it.

## Failed-fix attempt limit

`maxFailedFixAttempts` bounds consecutive failed tool attempts that
prove no state change and have no successful rerun of the same
invocation. Once the count reaches the limit, the turn is blocked
(after one grace call). The default is 3 and the value must be at
least 1. In Go, a zero `agent.Config.MaxFailedFixAttempts` selects the
default.

## LLM retry budget (`maxLLMAttempts`)

`maxLLMAttempts` (optional integer, `null` or `0` = default `4`; explicit
`1` = no retry; range `0`–`20`) caps attempts per LLM call (first attempt
plus retries). Failures are classified before retrying:

| Category | Behavior |
| --- | --- |
| Hard quota/billing exhaustion on a 400/402/403/429, or in-stream with no status code (`insufficient_quota`, `insufficient-quota`, `billing_hard_limit_reached`, `credit balance`, `insufficient balance`, `额度已用完`, etc.; JSON `\uXXXX`-escaped spellings are decoded before matching) | Never retried. Per-window usage-limit 429s (often sent with `Retry-After`) and ordinary rate limits still retry. |
| DNS failures (NXDOMAIN / no such host, and temporary resolver failures) | Caps the step at `min(maxLLMAttempts, 4)` attempts; a brief offline period can surface this way, but a dead hostname or broken resolver still fails after at most 4 attempts. |
| Auth/permission rejection (401, or 403 with an authentication/permission code or wording and no `Retry-After`), TLS certificate/hostname verification failure, unsupported URL scheme | Never retried: a dead key or bad endpoint will not heal inside a backoff window. Ordinary 403s (gateway/WAF waves) still retry. |
| Transport-level connection refused (`ECONNREFUSED` / Windows `WSAECONNREFUSED`) | Caps the step at 2 attempts (one retry), so a provider restart or proxy auto-start race can recover; a stopped local proxy then fails. Classification uses typed transport errors only, never API body text, so a 502/503 gateway body mentioning `Connection refused` stays on the ordinary retry budget. |
| Transient 408/500/502/503/504/529, ordinary 429/403, idle stream timeout, protocol/stream cutoff | Retried up to `maxLLMAttempts`. Backoff is 2s, 4s, 8s, 16s (capped at 16s); with `Retry-After` or `retry-after-ms`, delay is `min(max(retryAfter, cappedBackoff), 60s)`. |

The attempt budget only ever shrinks within a step: once a DNS or refused
failure caps it, later failures of another class cannot raise it again, so
a gateway alternating error classes cannot resurrect the full
`maxLLMAttempts` budget. Cumulative retry sleep is also capped at 3
minutes per step; a retry whose delay would exceed that fails with a
`retry wait budget exceeded` error instead of sleeping on (so a provider
answering every attempt with a long `Retry-After` cannot park a step for
~19 minutes).

Those per-step caps reset every step, so a whole turn also has a shared
budget: at most one attempt per allowed step plus 40 extra attempts for
retries and in-turn compaction (90 provider calls total at the default
50-step cap), and at most 10 minutes of cumulative retry sleep per turn.
A step that would exceed either fails with a `turn LLM attempt budget
exceeded` or `turn retry wait budget exceeded` error instead of calling
or sleeping again. Normal turns (one successful attempt per step) never
approach these caps. Manual compaction outside a turn and delegated
workers (which run their own turn) keep their own budgets.
## Empty replies (`emptyReplyRetries`)

`emptyReplyRetries` (optional integer, `null` = default `3`; explicit `0`
disables; range `0`–`5`) bounds extra re-prompts when the model returns a
completed non-refusal response with empty text and no tool calls. Retries
wait a fixed 500ms, emit a `notice` event before each wait, and reset only
after a tool batch executes at least one tool successfully (denied,
skipped, deferred or failed calls do not reset it) and on a new user turn. A per-turn total cap of three times
`emptyReplyRetries` also applies and does not reset on tool progress, so
alternating empty replies with cheap tool calls cannot retry indefinitely. A structured refusal (a `refusal`
payload, or a `refusal` / `content_filter` finish reason) still fails
immediately without retry — plain refusal text is a normal answer — and at
the hard step cap an empty reply fails as an empty answer instead of
retrying. The synthetic re-prompt is transient: it is never written to the
session transcript, so aborting during the wait leaves no dangling
instruction to replay on resume.

## Bash output limits

Control how much `bash` output is returned inline to the model (the
full raw stdout+stderr is always saved to the session's `bash-output/`
log file):

```json
{
  "bashOutputInlineMaxBytes": 8192,
  "bashOutputHeadLines": 10,
  "bashOutputTailLines": 30
}
```

- **`bashOutputInlineMaxBytes`** (default `8192`, range `1024`–`65536`):
  bounds the inline `bash` result (header, head/tail lines, and optional
  error excerpts). It does not change the 64 MiB per-file on-disk
  capture limit, the 32 KiB stopped-job reconciliation preview, or the
  32 KiB RPC `tool_end` display cap.
- **`bashOutputHeadLines`** (default `10`, range `1`–`100`): leading
  lines retained in a truncated inline `bash` result.
- **`bashOutputTailLines`** (default `30`, range `1`–`200`): trailing
  lines retained in a truncated inline `bash` result.

Inline previews strip ANSI escape sequences, collapse `\r` progress
updates and runs of 3+ identical lines, prioritize tail lines when
space is tight, and include middle error excerpts when a truncated
command fails. Saved `bash-output/*.log` files can be inspected with
`read` or single-file `grep`. As with other top-level knobs, project
overrides require workspace trust, omitted or `null` values inherit
from the global file or default, and validation runs on the merged
configuration.

## Declarative Shell Hooks

Configure zero-code shell hooks under `hooks` for lifecycle events:
`PreToolUse`, `PostToolUse`, `Stop`, and `SessionStart`. Project hooks in
`<root>/.nook.json` only run after the workspace is explicitly trusted.

```json
{
  "hooks": {
    "PreToolUse": [
      {"matcher": "^bash$", "command": "jq -r '.args.command' | grep -vq 'rm -rf'", "timeoutSeconds": 5}
    ],
    "PostToolUse": [
      {"matcher": "^(write|edit|apply_patch)$", "command": "gofmt -w . 2>/dev/null || true"}
    ],
    "Stop": [
      {"command": "go test ./..."}
    ],
    "SessionStart": [
      {"command": "echo session started >&2"}
    ]
  }
}
```

Each hook receives a JSON payload on stdin (`event`, `session_id`, `tool`,
`args`, `output`, `is_error`, `workspace`). For `PreToolUse` and `Stop`, a
non-zero exit code blocks the tool call or vetoes turn completion with the
hook's stderr/stdout message.

A `delegate` child runs the parent's `PreToolUse` and `PostToolUse` hooks for
its own tool calls, in its working directory (the temporary worktree for a
writable child). `Stop` and `SessionStart` stay with the parent session.

## Web Search (`webSearch`)

Enable or customize the `websearch` tool by configuring a provider (`brave`,
`tavily`, `searxng`, `exa`, or `duckduckgo`):

```json
{
  "webSearch": {
    "provider": "brave",
    "apiKey": "$BRAVE_API_KEY"
  }
}
```

- For `searxng`, set `"baseUrl": "https://your-searxng.example"` (no API key required).
- For `exa`, `apiKey` (or `EXA_API_KEY`) is optional; by default it calls the keyless Exa Hosted MCP endpoint (`https://mcp.exa.ai/mcp`) on demand.
- If no provider or API key is configured, `websearch` automatically falls back to keyless Exa MCP and then DuckDuckGo HTML. Set `"disableFallback": true` to disable automatic fallback. Note: if neither `webSearch` nor `BRAVE_API_KEY` / `TAVILY_API_KEY` / `SEARXNG_URL` is configured, `websearch` is omitted from the tool list at startup to save context tokens.

## Tool Loading & Context Optimization

To reduce initial prompt token overhead—especially when many MCP servers or built-in tools are present—`nookcode` supports tool filtering and a **static deferred tool proxy** that keeps the wire `tools` array immutable across turns (preserving Prompt KV Cache across all providers):

```json
{
  "disabledTools": ["memory"],
  "disableSkillListing": false,
  "deferredTools": true,
  "coreTools": ["read", "write", "edit", "bash", "grep", "glob", "load_skill"],
  "eagerTools": ["mcp__host__*"]
}
```

- **`disabledTools`**: Array of tool names or `*`-suffixed prefixes (e.g. `"memory"`, `"mcp__foo__*"`) to completely omit from registration and execution. When `"memory"` is disabled, `nookcode` also skips injecting the built-in `~/.nook/memory/` `PromptIndex` into the system prompt. The injected index escapes stored keys, tags and snippets, labels project and global memories in separate sections as historical data rather than instructions, and omits project memories entirely in an untrusted workspace (global memories are still injected).
- **`deferredTools`**: When `true`, non-core built-in tools (`lsp`, `delegate`, `apply_patch`, `webfetch`, `websearch`, `todo_write`, `ask_user`, `read_guidance`, etc.) and external MCP tools are moved into a deferred registry. The system prompt receives a compact one-line-per-tool directory, and the wire registers two fixed proxy tools: `tool_search(query, limit)` (returns full JSON schemas on demand) and `tool_call(name, arguments)` (unwraps and executes the target tool through the full `ToolMode`, plugin hook, `PreToolUse` hook, and approval pipeline). A deferred tool is callable only after `tool_search` has returned its schema in an earlier request: unsearched deferred calls (direct or via `tool_call`, including a `tool_call` in the same response as the `tool_search`) are rejected before hooks and approval. Searched state lasts for the session and is cleared on session reset, whenever plugins reload, and when an MCP server reconnects with changed tool definitions (a re-registered tool may keep its name but carry a different schema, so it must be searched again); it is not persisted across resume, so a resumed session searches again. A schema only counts as searched if it survives result hooks into the observation the model sees. Duplicate tool names resolve last-registered-wins, matching dispatch precedence.
- **`coreTools`**: Optional override for the default 7 eager built-in tools (`read`, `write`, `edit`, `bash`, `grep`, `glob`, `load_skill`) when `deferredTools` is enabled. For minimal chat/assistant roles, set e.g. `["read", "bash", "load_skill"]`.
- **`eagerTools`**: Additional tool names or `*`-suffixed prefixes kept directly on the wire even when `deferredTools` is enabled (e.g. high-frequency host MCP tools).
- **`disableSkillListing`**: When `true`, omits the auto-injected `.agents/skills/` listing from the system prompt (useful when an embedding host app injects its own skill list).

## MCP Lazy Mounting & Idle Unloading

By default, `nookcode` caches each MCP server's discovered tool catalog in `~/.nook/mcp-state.json` (overridable via `NOOK_MCP_STATE`), keyed by server name and a hash of its configuration. On subsequent sessions, unchanged servers are registered from the cache without spawning their subprocesses until a tool is actually called, and idle clients are unloaded after a timeout while keeping their tools registered:

```json
{
  "mcpLazyMount": true,
  "mcpIdleMinutes": 15,
  "mcpServers": {
    "github": {
      "type": "stdio",
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "keep": true
    }
  }
}
```

- **`mcpLazyMount`** (default `true`): When `true`, unchanged non-`keep` MCP servers register cached tools at startup and mount on demand on first tool call. Set to `false` to restore eager startup for all servers.
- **`mcpIdleMinutes`** (default `15`): Minutes of inactivity before unloading an unused non-`keep` MCP client. Set to `0` to never unload idle clients. Active in-flight calls are never torn down mid-flight.
- **`mcpServers.<name>.type`** (optional): Transport type — `"stdio"`, `"http"`, or `"streamable-http"` (case-insensitive). When omitted, it is inferred from `url` (Streamable HTTP) or `command` (stdio). Legacy `"sse"` transport is not supported and is rejected with an error.
- **`mcpServers.<name>.keep`** (default `false`): Pins an individual MCP server so it connects eagerly at startup and is never unloaded when idle.
