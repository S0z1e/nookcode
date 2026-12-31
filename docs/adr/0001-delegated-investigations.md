# Model and tool choices for delegated investigations

> **Status note:** Partially superseded. `delegate` now also supports static profiles (`explore`, `reviewer`, `coder`), `writable=true` in isolated temporary git worktrees, `resume` continuation, and opt-in Team Mode (`task_id`, `member`, `team_task`, `team_send`, `team_mailbox`, `team_status`). See [usage](../usage.md) for current behavior.
>
> Model selection has also changed: `delegate` accepts a per-call `model`, and agent definitions may name one. Both are limited to models configured on the active provider with the parent's endpoint. The "Model override" row and the statement that background delegation keeps the parent model no longer apply. Turn budgets, dollar caps and pricing have since been removed, so the budget and pricing statements below are historical.

Keep one child profile, the read-only investigation. A foreground `delegate(task, context)` call uses the active parent model unless the active provider sets `investigationModel`. That setting assigns a smaller model to the same investigation while the parent handles the rest of the task. A general-purpose child is deferred. The model choice alone needs no additional tools or workspace permissions. [Decision #98](https://github.com/S0z1e/gmh/issues/98) · [Current usage](../usage.md)

## Investigation capabilities

| Capability | Decision for the default and configured-model investigation |
| --- | --- |
| Workspace reads | Supported. Offer the parent's available `read`, `grep`, `glob`, `read_guidance` and `git_status`. |
| Model override | The user selects one model in the active provider's configuration for a foreground investigation. Omission inherits the parent model. Background delegation keeps the parent model. Cross-provider and per-call selection are deferred. |
| Workspace writes | Excluded. The child can report a suggested edit for the parent to apply. |
| Shell | Excluded, including background jobs. `git_status` provides the scoped status operation. |
| Network tools | Excluded. The configured model client still contacts its provider. |
| Skills | Explicit skill loading (`load_skill`) is excluded. Applicable workspace guidance follows the parent's trust decision. |
| User dialogs | Child-initiated questions (`ask_user`) are excluded. Approval and continuation prompts use the parent's callbacks. |
| Nested delegation | Excluded. Only the parent can call `delegate`, giving a maximum child depth of one. |
| Plugin and MCP tools | Plugin tools are excluded. MCP integration is deferred. An investigation neither discovers nor starts MCP servers, so an offline server has no effect on it. |

On tool-using steps the provider receives the intersection of the five investigation tools and the parent's effective tools. The harness rejects calls outside that set. The child instructions should describe that same set, including when workspace trust removes `read_guidance` and `git_status`. The current child prompt still includes parent tool instructions. [Prompt alignment #96](https://github.com/S0z1e/gmh/issues/96)

## Selecting a model

A user with `reader-small` configured on the active provider can set `"investigationModel": "reader-small"` in that provider entry. The setting does not change a background delegation. They can ask, “Delegate tracing where the CLI parses `-max-steps`, then explain how zero is handled.” The child reads the relevant files and returns its finding and transcript reference. The parent answers on its original model. The existing `task` and `context` arguments suffice.

Resolve the setting for the active provider at delegation time using the parent's trust-filtered configuration. The alternate model must be that provider's configured `model` or a `models` entry, resolve to the same effective base URL and pass the normal credential checks. Use its own API, supported inputs, context window and output limit. This keeps investigation data at the provider endpoint the user selected for the parent. [Provider configuration](../configuration.md)

An unknown or ineligible model yields one `failed` child result with reason `model_unavailable`, the provider and model IDs, and the transcript reference. Local resolution failures make zero child provider requests. If the provider rejects the selected model, apply its ordinary retry policy and report the failure with the same reason. A live parent can consume the result within its remaining budget. There is no automatic fallback.

## Accounting, approvals and cancellation

Each provider attempt uses the issuing model's API and effective rates at dispatch, including environment overrides. When usage arrives, the harness calculates cost using the reported cache counters, applicable tier and request start time. The parent session journal records the provider, model, API, token usage and, when known, the exact estimate and rate source. The shared turn and session budgets use the same evidence. Retries and the child's tool-free final attempt follow the usual metering rules. Reopening a result uses the recorded amounts. [Metering policy](../usage.md)

If a positive turn or session dollar cap applies and the alternate model lacks usable rates, return a failed child result with reason `pricing_unavailable` before dispatch. With no dollar cap an unpriced child can run, with reported token usage recorded and cost marked unknown. Missing usage follows the parent's strict or non-strict metering policy for either model.

Both model choices inherit the parent's workspace root, trust, sandbox settings and policy hooks. A protected `git_status` call goes through the active approval mode. Under `approve-for-me` the parent model reviews the exact action against the user's task and its attempt is charged at the parent rate. Headless mode refuses calls requiring manual approval. Today a detached child approval can stop the parent. The child approval fix will settle a child-only loss at that invocation while preserving whole-turn cancellation. [Approval policy](../safety.md) · [Child approval handling #88](https://github.com/S0z1e/gmh/issues/88)

The parent waits for a foreground investigation. With `background: true`, it can continue while up to two children run. Cancelling the turn cancels all live children. RPC `cancel_subtask` targets one invocation ID and leaves the parent and its other children live. Either model gets up to eight steps (fewer under a smaller parent limit) plus the usual tool-free final attempt. The parent receives up to 4,096 UTF-8 bytes of result text and a reference to the separate transcript. If the worker is still running 250 ms after cancellation, the parent terminates it along with its search processes. [RPC contract](../rpc.md) · [Bounded cancellation #89](https://github.com/S0z1e/gmh/issues/89)

## Implementation order

1. **Per-attempt pricing** can start against the current runner. With two scripted model prices, compare the shared meter to the parent journal and reopened session totals. [#99](https://github.com/S0z1e/gmh/issues/99)
2. **Foreground investigation model selection** depends on #99. Exercise the configured child between two parent requests, then test inheritance, unavailable models, unpriced models, approvals and cancellation. [#100](https://github.com/S0z1e/gmh/issues/100)

The single-child budget and parent reserve, child-only approval failure, and prompt correction can each ship independently of model selection. Background investigations have a separate scheduling issue that depends on the budget, approval and stoppable-runner work. [Budget #87](https://github.com/S0z1e/gmh/issues/87) · [Approvals #88](https://github.com/S0z1e/gmh/issues/88) · [Background scheduling #90](https://github.com/S0z1e/gmh/issues/90)
