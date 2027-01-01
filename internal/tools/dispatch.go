package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"nook/internal/hooks"
	"nook/internal/llm"
	"nook/internal/skills"
	"nook/internal/toolargs"
)

type dispatchHandler func(e *Executor, ctx context.Context, argsJSON string) (ToolResult, error)

var dispatchTable = map[string]dispatchHandler{
	GitStatusTool: func(e *Executor, ctx context.Context, _ string) (ToolResult, error) {
		return e.gitStatus(ctx)
	},
	GuidanceTool: func(e *Executor, ctx context.Context, argsJSON string) (ToolResult, error) {
		return e.readGuidance(ctx, argsJSON)
	},
	"read": func(e *Executor, ctx context.Context, argsJSON string) (ToolResult, error) {
		return dispatchTyped("read", argsJSON, func(a ReadArgs) (ToolResult, error) { return e.dispatchRead(ctx, a) })
	},
	"write": func(e *Executor, ctx context.Context, argsJSON string) (ToolResult, error) {
		return dispatchTyped("write", argsJSON, func(a WriteArgs) (ToolResult, error) { return e.dispatchWrite(ctx, a) })
	},
	"edit": func(e *Executor, ctx context.Context, argsJSON string) (ToolResult, error) {
		return dispatchTyped("edit", argsJSON, func(a EditArgs) (ToolResult, error) { return e.dispatchEdit(ctx, a) })
	},
	ApplyPatchTool: func(e *Executor, ctx context.Context, argsJSON string) (ToolResult, error) {
		return dispatchTyped(ApplyPatchTool, argsJSON, func(a ApplyPatchArgs) (ToolResult, error) { return e.ApplyPatch(ctx, a) })
	},
	"bash": func(e *Executor, ctx context.Context, argsJSON string) (ToolResult, error) {
		return dispatchTyped("bash", argsJSON, func(a BashArgs) (ToolResult, error) { return e.bashResult(ctx, a) })
	},
	"grep": func(e *Executor, ctx context.Context, argsJSON string) (ToolResult, error) {
		return dispatchTyped("grep", argsJSON, func(a GrepArgs) (ToolResult, error) { return e.grepResult(ctx, a) })
	},
	"glob": func(e *Executor, ctx context.Context, argsJSON string) (ToolResult, error) {
		return dispatchTyped("glob", argsJSON, func(a GlobArgs) (ToolResult, error) { return e.globResult(ctx, a) })
	},
	LSPTool: func(e *Executor, ctx context.Context, argsJSON string) (ToolResult, error) {
		return dispatchText(LSPTool, argsJSON, func(a LSPArgs) (string, error) { return e.dispatchLSP(ctx, a) })
	},
	MemoryTool: func(e *Executor, _ context.Context, argsJSON string) (ToolResult, error) {
		return dispatchText(MemoryTool, argsJSON, e.dispatchMemory)
	},
	TodoWriteTool: func(e *Executor, _ context.Context, argsJSON string) (ToolResult, error) {
		return dispatchText(TodoWriteTool, argsJSON, e.TodoWrite)
	},
	"load_skill": func(e *Executor, _ context.Context, argsJSON string) (ToolResult, error) {
		return dispatchText("load_skill", argsJSON, e.LoadSkill)
	},
	"webfetch": func(e *Executor, ctx context.Context, argsJSON string) (ToolResult, error) {
		return dispatchText("webfetch", argsJSON, func(a WebfetchArgs) (string, error) { return e.Webfetch(ctx, a) })
	},
	WebSearchTool: func(e *Executor, ctx context.Context, argsJSON string) (ToolResult, error) {
		return dispatchText(WebSearchTool, argsJSON, func(a WebSearchArgs) (string, error) { return e.WebSearch(ctx, a) })
	},
}

func decodeToolArgs[T any](name, argsJSON string) (T, error) {
	var a T
	if err := json.Unmarshal([]byte(argsJSON), &a); err != nil {
		return a, &InputError{Err: fmt.Errorf("bad %s args: %w", name, err)}
	}
	return a, nil
}

func dispatchTyped[T any](name, argsJSON string, fn func(T) (ToolResult, error)) (ToolResult, error) {
	a, err := decodeToolArgs[T](name, argsJSON)
	if err != nil {
		return ToolResult{}, err
	}
	return fn(a)
}

func dispatchText[T any](name, argsJSON string, fn func(T) (string, error)) (ToolResult, error) {
	a, err := decodeToolArgs[T](name, argsJSON)
	if err != nil {
		return ToolResult{}, err
	}
	out, err := fn(a)
	return ToolResult{Text: out}, err
}

func (e *Executor) dispatchRead(ctx context.Context, a ReadArgs) (ToolResult, error) {
	if _, ok := MediaTypeForPath(a.Path); ok {
		if !e.ImageInput {
			return ToolResult{}, fmt.Errorf("image input is not enabled for this model: add \"image\" to the model's input in the config file")
		}
		img, err := e.ReadImage(a.Path)
		if err != nil {
			return ToolResult{}, err
		}
		return ToolResult{
			Text:   fmt.Sprintf("Image %s — attached as an image below.", img.Describe()),
			Images: []llm.Image{img},
		}, nil
	}
	out, err := e.ReadContext(ctx, a)
	return ToolResult{Text: out}, err
}

func (e *Executor) dispatchWrite(ctx context.Context, a WriteArgs) (ToolResult, error) {
	target, err := e.mutationTarget(ctx, a.Path)
	if err != nil {
		return ToolResult{}, err
	}
	out, err := e.write(a, target)
	if err != nil {
		return ToolResult{Text: out}, err
	}
	return ToolResult{Text: out, Detail: capDetail(a.Content)}, nil
}

func (e *Executor) dispatchEdit(ctx context.Context, a EditArgs) (ToolResult, error) {
	target, err := e.mutationTarget(ctx, a.Path)
	if err != nil {
		return ToolResult{}, err
	}
	out, removed, err := e.edit(a, target)
	if err != nil {
		return ToolResult{Text: out}, err
	}
	normNew := strings.ReplaceAll(a.NewText, "\r\n", "\n")
	return ToolResult{Text: out, Detail: diffDetail(removed, normNew)}, nil
}

func (e *Executor) dispatchLSP(ctx context.Context, a LSPArgs) (string, error) {
	if e.LSP == nil {
		return "", fmt.Errorf("lsp is not enabled for this workspace")
	}
	absPath, err := e.resolve(a.Path)
	if err != nil {
		return "", err
	}
	return e.LSP.Query(ctx, a.Action, absPath, a.Line, a.Character, a.Query)
}

func (e *Executor) dispatchMemory(a MemoryArgs) (string, error) {
	if e.Memory == nil {
		return "", fmt.Errorf("persistent memory is not configured")
	}
	return e.Memory.Execute(a.Action, a.Scope, a.Key, a.Content, a.Query, a.Tags)
}

// Dispatch runs a tool call by name and returns the observation.
// A read of an image file (png, jpg, gif, webp) returns the image
// alongside its marker text instead of the file's bytes as text.
func (e *Executor) Dispatch(ctx context.Context, name, argsJSON string) (result ToolResult, resultErr error) {
	defer func() {
		if resultErr != nil && result.Status != ResultNotExecuted {
			result.Status = ResultError
		} else if result.Status == "" {
			result.Status = ResultSuccess
		}
	}()
	if schema, ok := defsByName[name]; ok {
		if err := toolargs.Validate(schema, argsJSON); err != nil {
			return ToolResult{}, &InputError{Err: fmt.Errorf("bad %s args: %w", name, err)}
		}
	}
	if e.Hooks != nil {
		sessionID := e.currentSessionID()
		if _, err := e.Hooks.Run(ctx, hooks.Payload{
			Event: hooks.EventPreToolUse, SessionID: sessionID,
			Tool: name, Args: json.RawMessage(argsJSON), Workspace: e.Root,
		}); err != nil {
			return ToolResult{Status: ResultNotExecuted}, err
		}
		defer func() {
			_, _ = e.Hooks.Run(ctx, hooks.Payload{
				Event: hooks.EventPostToolUse, SessionID: sessionID,
				Tool: name, Args: json.RawMessage(argsJSON),
				Output: result.Text, IsError: resultErr != nil, Workspace: e.Root,
			})
		}()
	}
	if handler, ok := dispatchTable[name]; ok {
		return handler(e, ctx, argsJSON)
	}
	if e.MCP != nil && e.MCP.Has(name) {
		out, err := e.MCP.Call(ctx, name, argsJSON)
		return e.spillToolOutput("mcp", out), err
	}
	if plugins := e.PluginsSnapshot(); plugins != nil && plugins.Has(name) {
		out, err := plugins.Call(ctx, name, argsJSON)
		return ToolResult{Text: out}, err
	}
	return ToolResult{}, fmt.Errorf("unknown tool: %s", name)
}

// LoadSkillArgs names one skill to load, and optionally one file from
// its references/ directory.
type LoadSkillArgs struct {
	Name      string `json:"name"`
	Reference string `json:"reference,omitempty"`
}

// LoadSkill returns the SKILL.md body for a skill by name (plus a footer
// listing its references/), or the content of one references/ file when
// Reference is set. Read-only: it never writes, so it needs no approval.
// The name match is exact first, then case-insensitive.
func (e *Executor) LoadSkill(a LoadSkillArgs) (string, error) {
	name := strings.TrimSpace(a.Name)
	if name == "" {
		return "", &InputError{Err: fmt.Errorf("load_skill needs a skill name")}
	}
	found := skills.DiscoverForTrust(e.Root, !e.UntrustedWorkspace)
	var match *skills.Skill
	for i, sk := range found {
		if sk.Name == name {
			match = &found[i]
			break
		}
	}
	if match == nil {
		for i, sk := range found {
			if strings.EqualFold(sk.Name, name) {
				match = &found[i]
				break
			}
		}
	}
	if match == nil {
		names := make([]string, len(found))
		for i, sk := range found {
			names[i] = sk.Name
		}
		return "", fmt.Errorf("unknown skill %q (available: %s)", name, strings.Join(names, ", "))
	}
	if strings.TrimSpace(a.Reference) != "" {
		return match.LoadReference(a.Reference)
	}
	return match.Load()
}
