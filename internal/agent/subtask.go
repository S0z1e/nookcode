package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync/atomic"
	"time"

	"nook/internal/llm"
	"nook/internal/plugins"
	"nook/internal/session"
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

	// DefaultSubtaskMaxDepth allows the main agent to delegate one level when subtaskMaxDepth is unset or 0.
	DefaultSubtaskMaxDepth = 1
	// MaxSubtaskMaxDepth caps nested delegation depth at 8 levels below the main agent.
	MaxSubtaskMaxDepth = 8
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

func formatSubtaskPrompt(scope string, defs []llm.ToolDef) string {
	if len(defs) == 0 {
		return scope + "\nNo tools are available. Answer from the supplied context."
	}
	names := make([]string, len(defs))
	for i, def := range defs {
		names[i] = def.Function.Name
	}
	return scope + "\nThe available tools are " + strings.Join(names, ", ") + "."
}

func investigationPrompt(defs []llm.ToolDef) string {
	return formatSubtaskPrompt("Conduct a read-only investigation within the parent's workspace. Follow applicable project guidance and approval requirements. Return concise findings to the parent, separating confirmed facts (with file paths and symbols), unconfirmed items, and any suggested edits (do not modify files).", defs)
}

func investigationTools(offered []llm.ToolDef) []llm.ToolDef {
	var defs []llm.ToolDef
	for _, def := range offered {
		switch def.Function.Name {
		case "read", "grep", "glob", tools.GuidanceTool, tools.GitStatusTool:
			defs = append(defs, def)
		}
	}
	return defs
}

func writableSubtaskPrompt(defs []llm.ToolDef, worktreeEnabled ...bool) string {
	wt := len(worktreeEnabled) == 0 || worktreeEnabled[0]
	if !wt {
		return formatSubtaskPrompt("Complete the delegated coding task. This subtask runs in the main working directory and edits files directly; keep_worktree is ignored. You may read, write, edit files, and run shell commands to verify your changes. Changes are written straight into the shared main workspace and no automatic worktree diff summary is produced, so list exact edited paths in your report. End with a concise report covering: (1) changes made (files and behavior), (2) verification run (exact commands and results), (3) what was not verified and why, and (4) remaining risks or open items.", defs)
	}
	return formatSubtaskPrompt("Complete the delegated coding task inside an isolated temporary git worktree. You may read, write, edit files, and run shell commands to verify your changes. The parent working tree is untouched; changed files and diff are summarized back to the parent automatically. End with a concise report covering: (1) changes made (files and behavior), (2) verification run (exact commands and results), (3) what was not verified and why, and (4) remaining risks or open items.", defs)
}

// SubtaskWorktreeEnabled reports whether writable subtasks run in isolated worktrees.
func (c *Config) SubtaskWorktreeEnabled() bool {
	return c == nil || c.SubtaskWorktree == nil || *c.SubtaskWorktree
}

// ApplySubtaskWorktreeToolDescription returns a copy of defs whose delegate
// description matches the configured worktree mode.
func ApplySubtaskWorktreeToolDescription(defs []llm.ToolDef, worktreeEnabled bool) []llm.ToolDef {
	out := slices.Clone(defs)
	for i := range out {
		if out[i].Function.Name == tools.DelegateTool {
			out[i].Function.Description = tools.DelegateToolDescription(worktreeEnabled)
		}
	}
	return out
}

func writableSubtaskTools(offered []llm.ToolDef) []llm.ToolDef {
	var defs []llm.ToolDef
	for _, def := range offered {
		switch def.Function.Name {
		case "read", "write", "edit", "apply_patch", "bash", "grep", "glob", "lsp", "memory", tools.GuidanceTool, tools.GitStatusTool:
			defs = append(defs, def)
		}
	}
	return defs
}

func reviewerPrompt(defs []llm.ToolDef) string {
	return formatSubtaskPrompt("Conduct a read-only code review within the parent's workspace. Follow applicable project guidance and approval requirements. Focus on concrete bugs, regressions, edge cases, and missing tests. Cite exact file paths, line numbers, and symbols. Do not modify files; separate confirmed issues from open questions.", defs)
}

func reviewerTools(offered []llm.ToolDef) []llm.ToolDef {
	var defs []llm.ToolDef
	for _, def := range offered {
		switch def.Function.Name {
		case "read", "grep", "glob", "lsp", tools.GuidanceTool, tools.GitStatusTool:
			defs = append(defs, def)
		}
	}
	return defs
}

func appendDelegateTool(defs, offered []llm.ToolDef, allowDelegate bool) []llm.ToolDef {
	if !allowDelegate || toolOffered(defs, tools.DelegateTool) || !toolOffered(offered, tools.DelegateTool) {
		return defs
	}
	for _, def := range offered {
		if def.Function.Name == tools.DelegateTool {
			return append(defs, def)
		}
	}
	return defs
}

func subtaskToolsAndPrompt(profile string, writable bool, offered []llm.ToolDef, allowDelegate bool, worktreeEnabled ...bool) ([]llm.ToolDef, string, int) {
	wt := len(worktreeEnabled) == 0 || worktreeEnabled[0]
	switch {
	case writable || profile == delegateProfileCoder:
		defs := appendDelegateTool(writableSubtaskTools(offered), offered, allowDelegate)
		defs = ApplySubtaskWorktreeToolDescription(defs, wt)
		return defs, writableSubtaskPrompt(defs, wt), maxWritableSubtaskSteps
	case profile == delegateProfileReviewer:
		defs := appendDelegateTool(reviewerTools(offered), offered, allowDelegate)
		return defs, reviewerPrompt(defs), maxReviewerSubtaskSteps
	default:
		defs := appendDelegateTool(investigationTools(offered), offered, allowDelegate)
		return defs, investigationPrompt(defs), maxSubtaskSteps
	}
}

func subtaskCacheKey(parentKey, childID string) string {
	parentKey = strings.TrimSpace(parentKey)
	childID = strings.TrimSpace(childID)
	if parentKey == "" {
		return ""
	}
	if childID == "" {
		return parentKey + ":subtask"
	}
	return parentKey + ":" + childID
}

func (c *Config) investigationSpec(store *session.Store, inv llm.ToolInvocation, history []llm.Message, intent approvalIntent, wt *worktreeHandle, profile string, pluginHooks plugins.InvestigationHooks, hooksErr error) (*investigationSpec, error) {
	if c.Session == nil {
		return nil, errors.New("investigation requires a parent session")
	}
	if c.Client == nil {
		return nil, errors.New("investigation requires a configured provider")
	}
	writable := profile == delegateProfileCoder
	childRemaining := c.remainingSubtaskDepth() - 1
	offeredTools, _, steps := subtaskToolsAndPrompt(profile, writable, c.Tools, childRemaining > 0, c.SubtaskWorktreeEnabled())
	if limit, limited := c.EffectiveMaxSteps(); limited {
		steps = min(steps, limit)
	}
	childClient := c.Client.CloneWithCacheKey(subtaskCacheKey(c.Client.PromptCacheKey, store.ID))
	reviewerClient := c.Client.CloneWithCacheKey(approvalReviewCacheKey(c.Client.PromptCacheKey))
	s := &investigationSpec{
		Family: c.Session.OutputID(), TranscriptID: store.ID, Root: c.Exec.Root,
		Writable: writable, Profile: profile, SandboxBin: c.Exec.BwrapPath,
		Sandbox: c.Exec.Sandbox, Untrusted: c.Exec.UntrustedWorkspace, ImageInput: c.Exec.ImageInput,
		Client: childClient, Reviewer: reviewerClient, Tools: offeredTools, History: history, Invocation: inv, Intent: intent,
		MaxSteps: steps, ContextLimit: c.ContextLimit, Attempts: c.MaxLLMAttempts,
		SubtaskDepth: c.SubtaskDepth + 1, SubtaskMaxDepth: c.effectiveSubtaskMaxDepth(),
		MaxBackgroundSubtasks: c.backgroundLimit(),
		SubtaskWorktree:       c.SubtaskWorktree,
		Trace:                 c.TraceRequests,
		Headless:              c.Headless, Deny: c.DenyInsteadOfPrompt, Doom: c.DoomLoopThreshold,
		HasContinuation: c.ConfirmContinuation != nil,
	}
	if wt != nil {
		s.WorktreeRoot = wt.root
	}
	if c.Exec.Guidance != nil {
		s.GuidanceID = c.Exec.Guidance.FileID()
	}
	s.ShellHooks = c.Exec.Hooks.ToolHooks()
	s.BashEnv, s.BashTimeout = c.Exec.BashEnv, c.Exec.BashTimeout
	s.BashInline, s.BashHead, s.BashTail = c.Exec.BashOutputInlineMaxBytes, c.Exec.BashOutputHeadLines, c.Exec.BashOutputTailLines
	if h := c.Client.HTTP; h != nil {
		timeout := h.Timeout
		s.HTTPTimeout = &timeout
		reviewTimeout := h.Timeout
		s.ReviewTimeout = &reviewTimeout
	}
	if hooksErr != nil {
		return nil, hooksErr
	}
	s.Hooks = pluginHooks
	return s, nil
}

// A prepared background investigation starts only after the parent has committed
// the launch acknowledgement. Foreground callers still wait for the report.
type delegation struct {
	parent       *Config
	store        *session.Store
	spec         *investigationSpec
	specErr      error
	model        *Config
	posts        chan struct{}
	nextPosts    atomic.Pointer[chan struct{}] // set when promoted to the background lane
	inv          llm.ToolInvocation
	ctx          context.Context
	wt           *worktreeHandle
	keepWorktree bool
	taskID       string
	taskPrev     *session.TeamTask // task before StartTeamTask; restored if the run does not complete it
	member       string
	profile      string
}

func isWritableDelegateArgs(argsJSON string) bool {
	var args struct {
		Writable bool `json:"writable"`
	}
	return json.Unmarshal([]byte(argsJSON), &args) == nil && args.Writable
}

var foregroundSteerPoll = 250 * time.Millisecond

func (c *Config) waitForeground(ctx context.Context, d *delegation) (subtaskCompletion, bool) {
	doneCh := make(chan subtaskCompletion, 1)
	go func() { doneCh <- d.run() }()
	if c.HasPendingSteering == nil {
		return <-doneCh, false
	}
	tick := time.NewTicker(foregroundSteerPoll)
	defer tick.Stop()
	for {
		select {
		case done := <-doneCh:
			return done, false
		case <-tick.C:
			if ctx.Err() != nil || !c.HasPendingSteering() {
				continue
			}
			// Prefer settling directly if the child already finished.
			select {
			case done := <-doneCh:
				return done, false
			default:
			}
			if c.promoteRunningSubtask(d, doneCh) {
				return subtaskCompletion{}, true
			}
		}
	}
}

func (c *Config) delegate(ctx context.Context, inv llm.ToolInvocation, argsJSON string, intent approvalIntent, total *llm.Usage) (res tools.ToolResult, background *delegation, promoted bool, stopParent, toolErr error) {
	if c.remainingSubtaskDepth() <= 0 {
		return res, nil, false, nil, fmt.Errorf("delegate is not available: subtask maximum depth %d reached", c.effectiveSubtaskMaxDepth())
	}
	if c.Session == nil || c.Exec == nil {
		return res, nil, false, nil, errors.New("delegation requires a workspace and a parent session")
	}
	var args struct {
		Task         string `json:"task"`
		Context      string `json:"context"`
		Profile      string `json:"profile"`
		Background   bool   `json:"background"`
		Writable     bool   `json:"writable"`
		KeepWorktree bool   `json:"keep_worktree"`
		Resume       string `json:"resume"`
		TaskID       string `json:"task_id"`
		Member       string `json:"member"`
	}
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
		return res, nil, false, nil, err
	}
	if strings.TrimSpace(args.Task) == "" {
		return res, nil, false, nil, errors.New("delegate requires a non-empty task")
	}
	profile, err := resolveDelegateProfile(args.Profile, args.Writable)
	if err != nil {
		return res, nil, false, nil, err
	}
	if c.SubtaskDepth > 0 && !c.SubtaskWritable && args.Writable {
		return res, nil, false, nil, errors.New("writable delegation is not available from a read-only subtask")
	}
	member := strings.TrimSpace(args.Member)
	if member != "" {
		if err := session.ValidateTeamMemberName(member); err != nil {
			return res, nil, false, nil, err
		}
		if !toolOffered(c.Tools, tools.TeamSendTool) {
			return res, nil, false, nil, errors.New("member requires team mode; omit member or turn team mode on")
		}
		if member == teamLead {
			return res, nil, false, nil, fmt.Errorf("member name %q is reserved for the lead", teamLead)
		}
	}
	if strings.TrimSpace(args.TaskID) != "" && !toolOffered(c.Tools, tools.TeamTaskTool) {
		return res, nil, false, nil, errors.New("task_id requires team mode; omit task_id or turn team mode on")
	}
	if args.KeepWorktree && !args.Writable && c.SubtaskWorktreeEnabled() {
		return res, nil, false, nil, errors.New("keep_worktree requires writable=true")
	}
	if args.Writable && (c.ActiveToolMode() == ToolModePlan || (!toolOffered(c.Tools, "write") && !toolOffered(c.Tools, "edit") && !toolOffered(c.Tools, "bash"))) {
		return res, nil, false, nil, errors.New("writable delegation is not available in read-only mode")
	}
	if args.Writable && c.Exec.UntrustedWorkspace {
		// Creating the worktree runs the repository's Git hooks and configured
		// programs on the host, like any Git command in that repository.
		return res, nil, false, nil, errors.New("writable delegation runs Git in the repository and is not available in an untrusted workspace")
	}
	if args.Background && c.background != nil && c.background.pending >= c.backgroundLimit() {
		return res, nil, false, nil, fmt.Errorf("all %d background investigation slots are occupied", c.backgroundLimit())
	}
	// Validate everything that does not hold a reservation before claiming a
	// team task or creating a worktree.
	var history []llm.Message
	if ref := strings.TrimSpace(args.Resume); ref != "" {
		prior, err := c.Session.LoadSubtaskHistory(ref)
		if err != nil {
			return res, nil, false, nil, fmt.Errorf("resume subtask: %w", err)
		}
		if c.activeSubtasks.runningTranscript(ref) {
			return res, nil, false, nil, fmt.Errorf("resume subtask: %s is still running; wait for its result first", ref)
		}
		history = append(history, prior...)
	}
	choice, resolveErr := c.resolveInvestigation()
	unavailable := resolveErr != nil || choice.reason != ""
	pluginHooks, hooksErr := c.investigationPluginHooks()
	taskID := strings.TrimSpace(args.TaskID)
	if taskID != "" {
		task, ok, err := c.Session.GetTeamTask(taskID)
		if err != nil {
			return res, nil, false, nil, fmt.Errorf("check team task %q: %w", taskID, err)
		}
		if !ok {
			return res, nil, false, nil, fmt.Errorf("team task %q not found", taskID)
		}
		if task.Status == session.TeamTaskAccepted || task.Status == session.TeamTaskDiscarded {
			return res, nil, false, nil, fmt.Errorf("team task %q is already settled (%s)", taskID, task.Status)
		}
	}
	if member != "" {
		if err := c.teamRuns.reserveMember(member, inv.ID); err != nil {
			return res, nil, false, nil, err
		}
	}
	if taskID != "" {
		if err := c.teamRuns.reserveTask(taskID, inv.ID); err != nil {
			if member != "" {
				c.teamRuns.releaseMember(member, inv.ID)
			}
			return res, nil, false, nil, err
		}
	}
	var wt *worktreeHandle
	var claimedPrev *session.TeamTask
	cleanupOnEarlyExit := true
	defer func() {
		if !cleanupOnEarlyExit {
			return
		}
		if wt != nil {
			wt.keep = false
			wt.cleanup()
		}
		if claimedPrev != nil {
			_ = c.Session.RestoreTeamTask(*claimedPrev)
		}
		if taskID != "" {
			c.teamRuns.releaseTask(taskID, inv.ID)
		}
		if member != "" {
			c.teamRuns.releaseMember(member, inv.ID)
		}
	}()
	if taskID != "" {
		owner := member
		if owner == "" {
			owner = inv.ID
		}
		prev, _, err := c.Session.StartTeamTask(taskID, owner)
		if err != nil {
			return res, nil, false, nil, fmt.Errorf("start team task %q: %w", taskID, err)
		}
		claimedPrev = &prev
	}
	// Create the worktree only once the investigation can actually run.
	if args.Writable && !unavailable && hooksErr == nil && c.SubtaskWorktreeEnabled() {
		var err error
		wt, err = createWorktree(ctx, c.Exec.Root, args.KeepWorktree || taskID != "")
		if err != nil {
			return res, nil, false, nil, err
		}
	}
	store, err := c.Session.NewSubtask()
	if err != nil {
		err = fmt.Errorf("create subtask transcript: %w", err)
		return res, nil, false, err, err
	}
	history = append(history, llm.Message{Role: "user", Kind: "task", Content: args.Task})
	if args.Context != "" {
		history = append(history, llm.Message{Role: "user", Kind: "subtask_context", Content: args.Context})
	}
	for _, m := range history {
		if err := store.Append(m); err != nil {
			return res, nil, false, errors.Join(err, store.Close()), fmt.Errorf("save subtask input: %w", err)
		}
	}
	if unavailable {
		res, stop, toolErr := c.finishUnavailable(ctx, store, inv, argsJSON, choice, resolveErr)
		return res, nil, false, stop, toolErr
	}
	spec, specErr := c.investigationSpec(store, inv, history, intent, wt, profile, pluginHooks, hooksErr)
	if spec != nil && member != "" {
		spec.Member = member // team mode is on: give the member its mailbox tools
	}
	model := c
	if spec != nil {
		model = applyInvestigation(spec, c, choice)
	}
	// A worker's own Client.HTTP points back at its supervisor pipe; a nested
	// worker must relay grandchild provider posts over direct HTTP instead.
	if spec != nil && c.worker != nil && model != nil && model.Client != nil && model.Client.HTTP != nil {
		directClient := model.Client.Clone()
		httpCopy := *directClient.HTTP
		httpCopy.Transport = nil
		directClient.HTTP = &httpCopy
		// The investigation host only reads model.Client; construct a fresh wrapper
		// instead of shallow-copying Config (which would copy sync.Mutex locks).
		model = &Config{Client: directClient}
	}
	d := &delegation{parent: c, store: store, ctx: ctx, inv: inv, spec: spec, specErr: specErr, model: model, wt: wt, keepWorktree: args.KeepWorktree, taskID: taskID, taskPrev: claimedPrev, member: member, profile: profile}
	if args.Background {
		cleanupOnEarlyExit = false
		report := session.SubtaskResult{Status: "running", InvocationID: inv.ID, Transcript: store.Path}
		return tools.ToolResult{Status: tools.ResultBackground, Text: report.Text(), OutputFile: store.Path}, d, false, nil, nil
	}
	if err := c.Session.RecordSubtaskStart(inv, store.Path); err != nil {
		return res, nil, false, errors.Join(err, store.Close()), fmt.Errorf("save subtask reference: %w", err)
	}
	cleanupOnEarlyExit = false
	d.start(false)
	done, wasPromoted := c.waitForeground(ctx, d)
	if wasPromoted {
		report := session.SubtaskResult{Status: "running", InvocationID: inv.ID, Transcript: store.Path}
		return tools.ToolResult{Status: tools.ResultBackground, Text: report.Text(), OutputFile: store.Path}, nil, true, nil, nil
	}
	c.activeSubtasks.remove(inv.ID)
	c.addObservedUsage(total, done.usage)
	c.addNestedUsage(done.usage)
	report := done.report
	if !done.finalized {
		c.emit(Event{Kind: EventSubtaskDone, Text: "failed", ToolName: inv.ToolName, ToolCallID: inv.ToolCallID,
			InvocationID: inv.ID, ToolOutputFile: report.Transcript, Background: false})
		c.noteStorageErr(done.err)
		return tools.ToolResult{OutputFile: report.Transcript}, nil, false, done.err, done.err
	}
	c.emit(Event{Kind: EventSubtaskDone, Text: report.Status, ToolName: inv.ToolName, ToolCallID: inv.ToolCallID,
		InvocationID: inv.ID, ToolOutput: report.Text(), ToolOutputFile: report.Transcript,
		ToolTruncated: report.Truncated, Background: false})
	return tools.ToolResult{Text: report.Text(), OutputFile: report.Transcript, Truncated: report.Truncated}, nil, false, done.err, nil
}

func (d *delegation) start(background bool) {
	inv := d.inv
	if d.spec != nil && d.spec.HTTPTimeout != nil {
		d.posts = d.parent.providerRelays.slots(background, d.parent.backgroundLimit())
	}
	deadline := time.Time{}
	if parentDeadline, ok := d.ctx.Deadline(); ok {
		deadline = parentDeadline
	}
	d.ctx = d.parent.activeSubtasks.start(d.ctx, SubtaskStatus{InvocationID: inv.ID, ToolCallID: inv.ToolCallID,
		Transcript: d.store.Path, Background: background}, deadline)
	if d.member != "" && d.parent != nil && d.parent.Session != nil {
		_ = d.parent.Session.UpsertTeamMember(session.TeamMember{
			Name:         d.member,
			Profile:      d.profile,
			InvocationID: inv.ID,
			Transcript:   d.store.Path,
			State:        session.TeamMemberRunning,
		})
	}
	d.parent.emit(Event{Kind: EventSubtaskStarted, ToolName: inv.ToolName, ToolCallID: inv.ToolCallID,
		InvocationID: inv.ID, ToolOutputFile: d.store.Path, Background: background})
}

func (d *delegation) run() subtaskCompletion {
	defer d.wt.cleanup()
	inv := d.inv
	model := d.model
	if model == nil {
		model = d.parent
	}
	host := investigationHost{
		parent:    d.parent,
		model:     model,
		posts:     d.posts,
		nextPosts: &d.nextPosts,
		timeout:   subtaskTimeout,
		invID:     inv.ID,
		steer:     d.parent.activeSubtasks.steerChannel(inv.ID),
	}
	if d.spec != nil && d.spec.Member != "" {
		host.member = d.member
	}
	var result investigationResult
	if d.specErr != nil {
		result = failedInvestigation("error", d.specErr)
	} else {
		result = host.run(d.ctx, d.spec)
	}
	if d.parent != nil {
		d.parent.addObservedUsage(&host.spent, result.NestedUsage)
	}
	cancelErr := d.parent.activeSubtasks.finish(inv.ID)
	report := result.Report
	report.InvocationID, report.Transcript = inv.ID, d.store.Path
	switch {
	case report.Reason == "forced_stop", report.Reason == "approval_detached":
	case host.expired.Load():
		report.Status, report.Reason = "failed", "child_deadline"
	case errors.Is(cancelErr, context.Canceled):
		report.Status, report.Reason = "cancelled", string(TerminalAbort)
	case errors.Is(cancelErr, context.DeadlineExceeded):
		report.Status, report.Reason = "failed", "child_deadline"
	}
	baseResult, baseTruncated := report.Result, report.Truncated
	withWorktreeSummary := func() (string, bool) {
		if d.wt == nil {
			return baseResult, baseTruncated
		}
		merged, truncated := mergeWorktreeSummary(baseResult, d.wt.summary(context.Background()), session.MaxSubtaskResultBytes)
		return merged, baseTruncated || truncated
	}
	// A completed team task stores the summary that names the kept worktree.
	taskDone := false
	if d.taskID != "" && report.Status == "completed" && d.parent != nil && d.parent.Session != nil {
		report.Result, report.Truncated = withWorktreeSummary()
		owner := d.member
		if owner == "" {
			owner = inv.ID
		}
		taskDone = d.completeTeamTask(owner, report.Result)
	}
	d.releaseTeamTask(taskDone)
	if d.wt != nil && !taskDone {
		// No task holds the changes (there is none, the run did not complete
		// it, or the lead settled it mid-run). Keep the worktree only when
		// asked, save the full change set where the parent can read it, and
		// track a kept worktree so it is removed with the session.
		if d.taskID != "" && !d.keepWorktree {
			d.wt.keep = false
		}
		if d.parent != nil && d.parent.Exec != nil {
			d.wt.savePatch(context.Background(), d.parent.Exec.OutputDir)
		}
		if d.wt.keep && d.parent != nil {
			d.parent.keptWorktrees.register(d.wt)
		}
		report.Result, report.Truncated = withWorktreeSummary()
	}
	var wtID string
	if d.wt != nil && d.wt.keep {
		wtID = d.wt.id
	}
	if d.member != "" && d.parent != nil && d.parent.Session != nil {
		state := session.TeamMemberDone
		if report.Status == "cancelled" || report.Status == "failed" {
			state = session.TeamMemberStopped
		}
		_ = d.parent.Session.UpdateTeamMemberIf(inv.ID, session.TeamMember{
			Name:         d.member,
			Profile:      d.profile,
			InvocationID: inv.ID,
			Transcript:   d.store.Path,
			WorktreeID:   wtID,
			State:        state,
		})
	}
	d.releaseMember()
	var stopParent error
	if result.StorageError != "" {
		stopParent = errors.New(result.StorageError)
	}
	finalErr := d.store.FinalizeSubtask(report)
	if finalErr != nil {
		stopParent = errors.Join(stopParent, fmt.Errorf("finalize subtask: %w", finalErr))
	}
	if err := d.store.Close(); err != nil {
		stopParent = errors.Join(stopParent, fmt.Errorf("close subtask transcript: %w", err))
	}
	return subtaskCompletion{callID: inv.ToolCallID, report: report, finalized: finalErr == nil, usage: host.spent, err: stopParent}
}

// releaseTeamTask ends this delegation's hold on its team task. A run that did
// not complete the task puts back the status and owner it had before the claim.
func (d *delegation) releaseTeamTask(completed bool) {
	if d.taskID == "" || d.parent == nil {
		return
	}
	if !completed && d.taskPrev != nil && d.parent.Session != nil {
		_ = d.parent.Session.RestoreTeamTask(*d.taskPrev)
	}
	d.taskPrev = nil
	d.parent.teamRuns.releaseTask(d.taskID, d.inv.ID)
}

// abandon releases everything a prepared background delegation holds when the
// parent cannot commit its launch acknowledgement.
func (d *delegation) abandon() {
	if d.wt != nil {
		d.wt.keep = false
		d.wt.cleanup()
	}
	d.releaseTeamTask(false)
	d.releaseMember()
}

func (d *delegation) releaseMember() {
	if d.member != "" && d.parent != nil {
		d.parent.teamRuns.releaseMember(d.member, d.inv.ID)
	}
}

// completeTeamTask records a completed run on its team task, attaching the
// kept worktree and cleaning up any worktree from an earlier attempt that it
// replaces. It reports whether the task accepted the completion.
func (d *delegation) completeTeamTask(owner, summary string) bool {
	var wtID, wtDir string
	if d.wt != nil && d.wt.keep {
		wtID, wtDir = d.wt.id, d.wt.dir
	}
	_, replacedID, replacedDir, err := d.parent.Session.CompleteTeamTaskReplace(d.taskID, owner, summary, wtID, wtDir)
	if err != nil {
		return false
	}
	if d.wt != nil && d.wt.keep {
		d.parent.worktrees.register(d.wt)
	}
	if (replacedID != "" && replacedID != wtID) || (replacedDir != "" && replacedDir != wtDir) {
		d.parent.cleanupWorktreeRef(replacedID, replacedDir)
	}
	return true
}
