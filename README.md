# Nook Code

A slim, powerful coding agent harness in Go. The core (CLI, agent loop, tools, sessions, config, MCP, LSP, memory, shell hooks, RPC) is lightweight and mostly stdlib-only, with an embedded JS plugin runtime (`moejs`).

It supports:
- **Core coding tools**: `read`, `write`, `edit`, `apply_patch` (atomic multi-file patches), `bash` (with in-process background jobs), `grep`, `glob`, `git_status`
- **Intelligence & planning**: `lsp` (lazy stdio Language Server Protocol client: diagnostics, definition, references, hover, document & workspace symbols), `memory` (persistent cross-session project/global notes), `todo_write` (structured task checklist), `load_skill` (`SKILL.md` skills), `ask_user`
- **Web**: `webfetch` (HTML-to-Markdown with SSRF protection), `websearch` (Brave, Tavily, or SearXNG)
- **Delegation & Team Mode**: `delegate` (profiles: `explore`, `reviewer`, `coder`; writable worktree isolation; `resume` continuation; background slots), plus opt-in Team Mode (`-team` / `/team [on|off|status]`) with shared task board (`team_task`), direct mailbox (`team_send` / `team_mailbox`), worktree changes applied to the workspace on `accept` and dropped on `discard`, and deterministic health checks (`team_status`)
- **Extensibility**: MCP client (stdio & Streamable HTTP), JavaScript plugins, and declarative Shell Hooks (`PreToolUse` / `PostToolUse` / `Stop` / `SessionStart`)
- **Safety & recovery**: approval modes (`ask-for-approval`, `approve-for-me`, `full-access`), OS sandboxing (`--sandbox`: macOS Seatbelt / Linux `bwrap`), per-turn file rollback (`/undo`), and transcript rollback (`/rollback`)
- **Interfaces**: interactive REPL, headless single-task `-p`, and JSONL stdio `--rpc` for GUIs (see [docs/rpc.md](docs/rpc.md))

## Getting started

You need Go and an API key. Set the key in an environment variable or in your provider's `apiKey` config field.

```bash
go build -o nookcode ./cmd/nookcode
```

Copy the example config into place (see [docs/configuration.md](docs/configuration.md) for the full format):

```bash
cp config.example.json ~/.nook/config.json
```

Then run it in the project you want it to work in:

```bash
./nookcode -root /path/to/project

# One task, headless, then exit (also supports piped stdin & JSON output):
./nookcode -root /path/to/project -p "look at this project and add a test"
git diff | ./nookcode -root /path/to/project -p "review this diff" -output-format json

# Resume a session:
./nookcode --resume <session-id> -root /path/to/project

# Drive from a GUI over JSONL stdio:
./nookcode --rpc -root /path/to/project

# Check environment, config, providers, sandbox & local tools:
./nookcode -doctor -root /path/to/project

# Print version:
./nookcode -version
```

Flags and env vars override the config file (flag > env > model > project file > global file > default). Four API shapes are supported: `-api chat`, `-api responses`, `-api anthropic`, and `-api gemini` (`google-generative-ai`).

## Safety

Choose an approval mode with `-mode` at startup or `/permissions <mode>` between turns:

- `ask-for-approval` (default) asks before write, edit, `apply_patch`, Bash, `webfetch`, and plugin calls.
- `approve-for-me` uses a separate request to the configured model to approve or deny each gated operation.
- `full-access` skips tool approval prompts. Tool checks and the optional Bash sandbox still apply.

Paths are jailed to the workspace root, bash has a timeout and output cap, and `--sandbox` runs bash under native macOS Seatbelt or Linux `bwrap` for real filesystem isolation. Full details are in [docs/safety.md](docs/safety.md).

## Documentation

| Doc | What it covers |
| --- | --- |
| [configuration](docs/configuration.md) | Providers, models, APIs, effort, MCP, LSP, hooks, webSearch, deferredTools, bash output limits |
| [usage](docs/usage.md) | Modes, skills, sessions, compaction, `/undo`, commands |
| [safety](docs/safety.md) | Approval modes, sandboxing, and tool restrictions |
| [background-bash](docs/background-bash.md) | Long bash calls as in-process background jobs |
| [images](docs/images.md) | Sending images to a model that accepts them |
| [videos](docs/videos.md) | Sending videos to a model that accepts them |
| [file attachments](docs/attachments.md) | Attach logs and other UTF-8 text files to a turn |
| [plugins](docs/plugins.md) | JavaScript plugins: tools, commands, hooks, plan mode |
| [architecture](docs/architecture.md) | Source layout |
| [rpc](docs/rpc.md) | `--rpc`: JSONL over stdio for a GUI |

## Development

```bash
git config core.hooksPath .githooks  # enable pre-commit hook
go build ./...
go vet ./...
go test ./...
```

See [AGENTS.md](AGENTS.md) for repo invariants, checklists, and pre-commit hook details (staged `.go` files are checked for `gofmt`, and non-test files are capped at 700 lines with a warning at 600; existing files over 700 lines are ratcheted so they cannot grow).

### Release

Use [scripts/release.sh](scripts/release.sh) to create an annotated `vX.Y.Z` Git tag from the latest semver tag (requires a clean working tree). Pushing the tag triggers the GitHub Actions workflow to build archives and publish a GitHub Release.

```bash
./scripts/release.sh patch         # e.g. v0.0.21 -> v0.0.22
./scripts/release.sh minor --push  # bump minor and push tag to trigger release
./scripts/release.sh v0.0.25 --dry-run
```

### Release archives

```bash
go run ./cmd/nook-package -version v1.0.0 -out dist
# Or build just the current target:
go run ./cmd/nook-package -targets darwin/arm64 -version dev -out dist
```

### Fixed scenario baseline

```bash
go run ./cmd/nook-eval > /tmp/nook-scenario-baseline.json
```
