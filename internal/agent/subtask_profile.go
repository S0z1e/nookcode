package agent

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"nook/internal/llm"
	"nook/internal/subagents"
	"nook/internal/tools"
)

var (
	maxSubtaskSteps         = 8
	maxReviewerSubtaskSteps = 12
	maxWritableSubtaskSteps = 20
	subtaskTimeout          = 5 * time.Minute
)

const (
	delegateProfileExplore  = "explore"
	delegateProfileReviewer = "reviewer"
	delegateProfileCoder    = "coder"
)

func resolveDelegateProfile(profile string, writable bool) (string, error) {
	profile = strings.TrimSpace(profile)
	if profile == "" {
		if writable {
			return delegateProfileCoder, nil
		}
		return delegateProfileExplore, nil
	}
	switch profile {
	case delegateProfileExplore, delegateProfileReviewer:
		if writable {
			return "", fmt.Errorf("profile %q is read-only and cannot be used with writable=true", profile)
		}
		return profile, nil
	case delegateProfileCoder:
		if !writable {
			return "", fmt.Errorf("profile %q requires writable=true", profile)
		}
		return profile, nil
	default:
		return "", fmt.Errorf("unknown delegate profile %q", profile)
	}
}

var errSubtaskApprovalUnavailable = errors.New("subtask approval unavailable")

// Tool names each profile may use. An agent type can only narrow these.
var (
	exploreToolNames  = []string{"read", "grep", "glob", tools.GuidanceTool, tools.GitStatusTool}
	reviewerToolNames = []string{"read", "grep", "glob", "lsp", tools.GuidanceTool, tools.GitStatusTool}
	coderToolNames    = []string{"read", "write", "edit", "apply_patch", "bash", "grep", "glob", "lsp", "memory", tools.GuidanceTool, tools.GitStatusTool}
)

func profileToolNames(profile string, writable bool) []string {
	switch {
	case writable || profile == delegateProfileCoder:
		return coderToolNames
	case profile == delegateProfileReviewer:
		return reviewerToolNames
	default:
		return exploreToolNames
	}
}

func filterToolDefs(offered []llm.ToolDef, names []string) []llm.ToolDef {
	var defs []llm.ToolDef
	for _, def := range offered {
		if slices.Contains(names, def.Function.Name) {
			defs = append(defs, def)
		}
	}
	return defs
}

// narrowAgentTools keeps the agent type's tools from the profile's set.
// A nil list keeps the whole set; a name outside the profile is an error.
func narrowAgentTools(defs []llm.ToolDef, profile string, writable bool, allowed []string) ([]llm.ToolDef, error) {
	if allowed == nil {
		return defs, nil
	}
	names := profileToolNames(profile, writable)
	for _, name := range allowed {
		if !slices.Contains(names, name) {
			return nil, fmt.Errorf("tool %q is not available to the %s profile (allowed: %s)", name, profile, strings.Join(names, ", "))
		}
	}
	return filterToolDefs(defs, allowed), nil
}

// subtaskAnswerNote explains how the final answer reaches the parent.
const subtaskAnswerNote = " Lead your final answer with the conclusions: the parent sees its first 4 KiB inline and reads the rest from a saved report file."

// subtaskBasePrompt is shared by every delegate profile. It must not name a
// tool, because each profile offers a different set.
const subtaskBasePrompt = "\nYou started fresh: you have not seen the parent's conversation, and the task and context are everything you get. Do only that task." +
	"\nThe parent gets your results from your final answer. Keep interim text short and put everything the parent needs there; cite file paths and symbols instead of pasting long code." +
	"\nStart your final answer with one status line: \"[done]\" when the task is finished and verified, \"[partial]\" when only part of it is, or \"[blocked] <reason>\" when you could not proceed."

func formatSubtaskPrompt(scope string, defs []llm.ToolDef) string {
	scope += subtaskBasePrompt + "\n" + strings.TrimSpace(subtaskAnswerNote)
	if len(defs) == 0 {
		return scope + "\nNo tools are available. Answer from the supplied context."
	}
	names := make([]string, len(defs))
	for i, def := range defs {
		names[i] = def.Function.Name
	}
	return scope + "\nSteps are limited: issue independent tool calls together in one turn." +
		"\nThe available tools are " + strings.Join(names, ", ") + "."
}

func investigationPrompt(defs []llm.ToolDef) string {
	return formatSubtaskPrompt("Conduct a read-only investigation within the parent's workspace. Follow applicable project guidance and approval requirements. Return concise findings to the parent, separating confirmed facts (with file paths and symbols), unconfirmed items, and any suggested edits (do not modify files).", defs)
}

func investigationTools(offered []llm.ToolDef) []llm.ToolDef {
	return filterToolDefs(offered, exploreToolNames)
}

func writableSubtaskPrompt(defs []llm.ToolDef) string {
	return formatSubtaskPrompt("Complete the delegated coding task inside an isolated temporary git worktree. You may read, write, edit files, and run shell commands to verify your changes. The parent working tree is untouched; changed files and diff are summarized back to the parent automatically. End with a concise report covering: (1) changes made (files and behavior), (2) verification run (exact commands and results), (3) what was not verified and why, and (4) remaining risks or open items.", defs)
}

func writableSubtaskTools(offered []llm.ToolDef) []llm.ToolDef {
	return filterToolDefs(offered, coderToolNames)
}

func reviewerPrompt(defs []llm.ToolDef) string {
	return formatSubtaskPrompt("Conduct a read-only code review within the parent's workspace. Follow applicable project guidance and approval requirements. Focus on concrete bugs, regressions, edge cases, and missing tests. Cite exact file paths, line numbers, and symbols. Do not modify files; separate confirmed issues from open questions.", defs)
}

func reviewerTools(offered []llm.ToolDef) []llm.ToolDef {
	return filterToolDefs(offered, reviewerToolNames)
}

// subtaskPromptFor renders the profile's instructions for the final tool set,
// so the prompt names exactly the tools the child is offered.
func subtaskPromptFor(profile string, writable bool, defs []llm.ToolDef) string {
	switch {
	case writable || profile == delegateProfileCoder:
		return writableSubtaskPrompt(defs)
	case profile == delegateProfileReviewer:
		return reviewerPrompt(defs)
	default:
		return investigationPrompt(defs)
	}
}

func subtaskToolsAndPrompt(profile string, writable bool, offered []llm.ToolDef) ([]llm.ToolDef, string, int) {
	if writable || profile == delegateProfileCoder {
		defs := writableSubtaskTools(offered)
		return defs, writableSubtaskPrompt(defs), maxWritableSubtaskSteps
	}
	if profile == delegateProfileReviewer {
		defs := reviewerTools(offered)
		return defs, reviewerPrompt(defs), maxReviewerSubtaskSteps
	}
	defs := investigationTools(offered)
	return defs, investigationPrompt(defs), maxSubtaskSteps
}

// SubtaskSteps holds configured per-profile step caps; zero keeps the default.
type SubtaskSteps struct {
	Explore, Reviewer, Coder int
}

// stepsFor returns the configured cap for the resolved profile, or def.
func (s SubtaskSteps) stepsFor(profile string, writable bool, def int) int {
	v := s.Explore
	switch {
	case writable || profile == delegateProfileCoder:
		v = s.Coder
	case profile == delegateProfileReviewer:
		v = s.Reviewer
	}
	if v > 0 {
		return v
	}
	return def
}

func (c *Config) subtaskTimeout() time.Duration {
	if c != nil && c.SubtaskTimeout > 0 {
		return c.SubtaskTimeout
	}
	return subtaskTimeout
}

// delegateAgentType resolves the delegate call's agent type. It returns the
// profile to resolve: the type's own, which an explicit profile must match.
// Unknown names and tools outside the profile fail before any reservation.
func (c *Config) delegateAgentType(name, profile string, writable bool) (*subagents.Type, string, error) {
	name = strings.TrimSpace(name)
	if name == "" {
		return nil, profile, nil
	}
	t, ok := subagents.Find(c.SubagentTypes, name)
	if !ok {
		if len(c.SubagentTypes) == 0 {
			return nil, "", fmt.Errorf("unknown agent type %q: none are defined", name)
		}
		return nil, "", fmt.Errorf("unknown agent type %q (available: %s)", name, strings.Join(subagents.Names(c.SubagentTypes), ", "))
	}
	if p := strings.TrimSpace(profile); p != "" && p != t.Profile {
		return nil, "", fmt.Errorf("agent type %q uses the %s profile; omit profile or pass %q", name, t.Profile, t.Profile)
	}
	if t.Profile == delegateProfileCoder && !writable {
		return nil, "", fmt.Errorf("agent type %q uses the coder profile and requires writable=true", name)
	}
	if _, err := narrowAgentTools(nil, t.Profile, writable, t.Tools); err != nil {
		return nil, "", fmt.Errorf("agent type %q: %w", name, err)
	}
	return &t, t.Profile, nil
}
