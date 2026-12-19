# Layout

```
cmd/nookcode/main.go          // CLI: -p print mode, REPL, --resume, --rpc, -version
cmd/nook-eval/main.go     // deterministic & live scenario evaluation harness
cmd/nook-package/main.go  // reproducible cross-platform release archive builder
internal/llm/client.go       // OpenAI Chat & Responses client, streaming, tool-call accumulation
internal/llm/anthropic.go    // Anthropic Messages API streaming & replay blocks
internal/llm/gemini.go       // Native Google Gemini API (streamGenerateContent?alt=sse)
internal/llm/image.go        // Image type + wire parts for chat/responses/anthropic/gemini
internal/agent/loop.go       // single loop: LLM -> tool -> observe -> repeat
internal/agent/deferred.go   // deferred tool registry, tool_search & tool_call static proxy
internal/agent/prompts/system.md // lightweight system prompt, embedded
internal/app/app.go          // startup, config/trust wiring, REPL runner & session lifecycle
internal/tools/tools.go      // read/write/edit/bash, workspace-root jail, timeout
internal/tools/apply_patch.go // atomic multi-file patch tool (Add/Update/Move/Delete)
internal/tools/undo.go       // per-turn file snapshot stack for /undo
internal/tools/todo.go       // structured per-session task checklist (todo_write / /todo)
internal/tools/sandbox.go    // --sandbox: macOS Seatbelt / Linux bwrap invocation + probe
internal/tools/webfetch.go   // webfetch tool: http(s) fetch, HTML to Markdown, SSRF protection
internal/tools/websearch.go  // websearch tool: Brave, Tavily, SearXNG, Exa MCP, and DuckDuckGo providers with keyless fallback
internal/tools/html2md.go    // stdlib streaming HTML to Markdown converter
internal/tools/ssrf.go       // webfetch SSRF guard: public-IP check, cross-host redirect refusal, IP pinning
internal/tools/grep.go       // grep tool (ripgrep backend, grep -r fallback)
internal/tools/glob.go       // glob tool (rg --files backend, WalkDir fallback)
internal/hooks/hooks.go      // declarative shell hooks (PreToolUse, PostToolUse, Stop, SessionStart)
internal/lsp/                // lazy stdio Language Server Protocol client & manager
internal/mcp/                // MCP client (stdio & Streamable HTTP transports)
internal/memory/             // persistent cross-session project/global markdown notes
internal/session/session.go  // JSONL append, OS file locking, resume & rollback
internal/session/manage.go   // session list, rename, delete, id validation
internal/config/config.go    // JSON config file: providers, models, merge (stdlib only)
internal/skills/skills.go    // .agents/skills/*/SKILL.md discovery & reference loader
internal/plugins/plugins.go  // JS plugin discovery, registry, handler calls (moejs)
internal/plugins/host.go     // JS host API: registerTool/registerCommand/on/log, jailed store
internal/rpc/server.go       // RPC mode: JSONL over stdio for a GUI (see [rpc](rpc.md))
internal/rpc/protocol.go     // RPC request/response/event JSON types
```
