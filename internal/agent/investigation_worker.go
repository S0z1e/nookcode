package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"

	"nook/internal/guidance"
	"nook/internal/hooks"
	"nook/internal/llm"
	"nook/internal/plugins"
	"nook/internal/session"
	"nook/internal/textutil"
	"nook/internal/tools"
	"nook/internal/workspace"
)

const investigationArg = "--internal-foreground-investigation"

// The bootstrap, including provider credentials, travels only on a private
// pipe. The child receives the parent's admitted tool list and no job store.
type investigationSpec struct {
	Family, TranscriptID, Root, GuidanceID string
	Writable                               bool   `json:",omitempty"`
	Profile                                string `json:",omitempty"`
	Member                                 string `json:",omitempty"` // team member name; enables member mailbox tools
	TaskID                                 string `json:",omitempty"` // claimed team task; asks for a status line
	AgentType                              string `json:",omitempty"` // named delegate agent type
	CacheID                                string `json:",omitempty"` // subtask whose prompt cache lineage a follow-up keeps
	AgentPrompt                            string `json:",omitempty"` // that type's standing instructions
	WorktreeRoot                           string `json:",omitempty"`
	SandboxBin                             string `json:",omitempty"`
	Untrusted, Sandbox, ImageInput         bool
	Headless, Deny, Trace                  bool
	HasContinuation                        bool
	MaxSteps, ContextLimit, Attempts, Doom int
	EmptyReplyRetries                      *int `json:",omitempty"` // nil = agent default, like the parent
	Client                                 *llm.Client
	Reviewer                               *llm.Client `json:",omitempty"` // parent model for automatic approvals
	SelectedModel                          bool        `json:",omitempty"` // foreground investigationModel override
	HTTPTimeout                            *time.Duration
	ReviewTimeout                          *time.Duration `json:",omitempty"`
	Tools                                  []llm.ToolDef
	Hooks                                  plugins.InvestigationHooks
	// The parent's per-tool shell hooks and bash settings, so a child
	// enforces the same PreToolUse policy and environment allowlist.
	ShellHooks                     hooks.Config  `json:",omitempty"`
	BashEnv                        []string      // nil = OS basics; empty = inherit none
	BashTimeout                    time.Duration `json:",omitempty"`
	BashInline, BashHead, BashTail int           `json:",omitempty"`
	History                        []llm.Message
	Intent                         approvalIntent
	Invocation                     llm.ToolInvocation
	// MCPTools are the MCP tools granted to a user-defined type.
	MCPTools []llm.ToolDef `json:",omitempty"`
}

type investigationRequest struct {
	Kind, ID, Operation string
	Attempt             int
	Count               int64
	Trace               *llm.RequestTrace    `json:",omitempty"`
	Event               *Event               `json:",omitempty"`
	StreamError         string               `json:",omitempty"`
	Approval            *ApprovalRequest     `json:",omitempty"`
	Continuation        *ContinuationRequest `json:",omitempty"`
	Result              *investigationResult `json:",omitempty"`
	Post                *providerPost        `json:",omitempty"`
	Team                *teamRelay           `json:",omitempty"`
	MCP                 *mcpCall             `json:",omitempty"`
}

// teamRelay carries a member's team_send or team_mailbox call to the
// supervisor, which owns the session and decides the sender.
type teamRelay struct {
	To, Body string `json:",omitempty"`
}

type investigationResult struct {
	Report       session.SubtaskResult
	StorageError string
	// FullAnswer is the answer when Report.Result had to be truncated, up to
	// maxSubtaskReportBytes; the supervisor saves it as the report file.
	FullAnswer string `json:",omitempty"`
	// Unfinished records a [partial] or [blocked] status line, read before
	// result hooks can rewrite the answer.
	Unfinished bool `json:",omitempty"`
}

type investigationReply struct {
	Cancel              bool           // asynchronous, never consumes the reply to a request
	Steer               *steerMessage  `json:",omitempty"` // asynchronous follow-up delivered at child step boundaries
	Steers              []steerMessage `json:",omitempty"` // not yet forwarded when the child asked to close intake
	Mode                string
	Approved            bool
	Decision            ContinuationDecision
	Error, StorageError string
	Detached, TimedOut  bool
	Provider            *providerFrame `json:",omitempty"`
	Text                string         `json:",omitempty"` // team relay result
}

func (r investigationReply) err() error {
	switch {
	case r.Detached:
		return ErrApprovalDetached
	case r.TimedOut:
		return ErrApprovalTimedOut
	case r.Error != "":
		return errors.New(r.Error)
	}
	return nil
}

const (
	maxWorkerPendingSteers     = subtaskSteerQueueSize
	maxWorkerPendingSteerBytes = maxSteerBacklogBytes
)

type investigationPeer struct {
	reviewer          *llm.Client // parent's model for automatic approvals
	out               *json.Encoder
	writeMu           sync.Mutex
	steerMu           sync.Mutex
	pendingSteers     []steerMessage
	pendingSteerBytes int
	exchanges         sync.Map // attempt ID to *providerExchange
	replies           <-chan investigationReply
}

func (p *investigationPeer) queueSteer(msg steerMessage) {
	p.steerMu.Lock()
	defer p.steerMu.Unlock()
	if len(p.pendingSteers) >= maxWorkerPendingSteers || p.pendingSteerBytes+len(msg.Text) > maxWorkerPendingSteerBytes {
		return
	}
	p.pendingSteers = append(p.pendingSteers, msg)
	p.pendingSteerBytes += len(msg.Text)
}

func (p *investigationPeer) takeSteers() []steerMessage {
	p.steerMu.Lock()
	defer p.steerMu.Unlock()
	if len(p.pendingSteers) == 0 {
		return nil
	}
	out := p.pendingSteers
	p.pendingSteers = nil
	p.pendingSteerBytes = 0
	return out
}

// receiveSteers delivers the supervisor's follow-ups into the child loop and
// acknowledges the ones that were saved. Before finishing it asks the
// supervisor for anything still queued, so an accepted message is not dropped.
func (p *investigationPeer) receiveSteers(c *Config) func(bool, func(string) bool) {
	return func(finishing bool, deliver func(string) bool) {
		var late []steerMessage
		if finishing {
			late = p.call(investigationRequest{Kind: "steer_close"}).Steers
		}
		// Frames sent before the reply are already queued, so they come first.
		saved := 0
		for _, m := range append(p.takeSteers(), late...) {
			c.relayedSteer = !m.User
			if !deliver(m.Text) {
				break
			}
			saved++
		}
		c.relayedSteer = false
		if saved > 0 {
			p.call(investigationRequest{Kind: "steer_ack", Count: int64(saved)})
		}
	}
}

// The serial child loop has at most one request outstanding. Losing the
// supervisor revokes the worker, including a callback stuck outside this loop.
func (p *investigationPeer) call(req investigationRequest) investigationReply {
	p.send(req)
	return <-p.replies
}

func (p *investigationPeer) send(req investigationRequest) {
	p.writeMu.Lock()
	defer p.writeMu.Unlock()
	if err := p.out.Encode(req); err != nil {
		tools.ExitOrphanedInvestigation()
	}
}

func init() {
	// Re-exec the running binary so CLI, TUI, RPC and embedded callers use
	// the same worker, including when running from a packaged installation.
	if len(os.Args) == 2 && os.Args[1] == investigationArg {
		os.Exit(serveInvestigation())
	}
}

func serveInvestigation() int {
	in := json.NewDecoder(os.Stdin)
	in.UseNumber()
	var spec investigationSpec
	if err := in.Decode(&spec); err != nil {
		return 1
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	replies := make(chan investigationReply)
	peer := &investigationPeer{out: json.NewEncoder(os.Stdout), replies: replies}
	go func() {
		for {
			var r investigationReply
			if err := in.Decode(&r); err != nil {
				tools.ExitOrphanedInvestigation()
				return
			}
			if r.Cancel {
				cancel()
			} else if r.Steer != nil {
				peer.queueSteer(*r.Steer)
			} else if r.Provider != nil {
				peer.receiveProviderFrame(r.Provider)
			} else {
				replies <- r
			}
		}
	}()
	result := peer.run(ctx, &spec)
	peer.send(investigationRequest{Kind: "finished", Result: &result})
	return 0
}

func failedInvestigation(reason string, err error) investigationResult {
	message := strings.ToValidUTF8(err.Error(), "\uFFFD")
	return investigationResult{Report: session.SubtaskResult{Status: "failed", Reason: reason, Result: textutil.Prefix(message, session.MaxSubtaskResultBytes), Truncated: len(message) > session.MaxSubtaskResultBytes}}
}

func (p *investigationPeer) run(ctx context.Context, s *investigationSpec) (result investigationResult) {
	store, err := session.OpenSubtaskWriter(s.Family, s.TranscriptID)
	if err != nil {
		result = failedInvestigation("error", err)
		result.StorageError = err.Error()
		return result
	}
	defer func() {
		if err := store.Close(); err != nil {
			result.StorageError = fmt.Sprintf("close subtask transcript: %v", err)
		}
	}()
	if err := store.CheckWorkspace(s.Root); err != nil {
		return failedInvestigation("error", err)
	}
	execRoot := s.Root
	if s.Writable && s.WorktreeRoot != "" {
		execRoot = s.WorktreeRoot
	}
	executor := &tools.Executor{InvestigationProcess: true, Root: execRoot, Sandbox: s.Sandbox, BwrapPath: s.SandboxBin, UntrustedWorkspace: s.Untrusted, ImageInput: s.ImageInput,
		BashEnv: s.BashEnv, BashTimeout: s.BashTimeout,
		BashOutputInlineMaxBytes: s.BashInline, BashOutputHeadLines: s.BashHead, BashOutputTailLines: s.BashTail}
	executor.SetAudit(func(e tools.AuditEntry) { _ = store.Audit(e) })
	if len(s.MCPTools) != 0 {
		executor.MCP = mcpRelay{peer: p, names: toolNames(s.MCPTools)}
	}
	if len(s.ShellHooks) != 0 {
		runner, err := hooks.NewRunner(execRoot, s.ShellHooks)
		if err != nil {
			return failedInvestigation("error", fmt.Errorf("compile shell hooks: %w", err))
		}
		executor.Hooks = runner
	}
	if s.GuidanceID != "" && !s.Untrusted {
		id, err := workspace.Identify(s.Root)
		if err != nil || id.FileID != s.GuidanceID {
			return failedInvestigation("error", errors.New("trusted workspace identity changed"))
		}
		executor.Guidance = guidance.ForWorkspace(id)
	}
	if !s.Untrusted && len(s.Hooks.Programs) != 0 {
		reg, err := s.Hooks.Open(ctx, execRoot)
		if err != nil {
			return failedInvestigation("error", err)
		}
		executor.SetPlugins(reg)
	}
	if s.HTTPTimeout != nil {
		s.Client.HTTP = &http.Client{Timeout: *s.HTTPTimeout, Transport: p}
	}
	if s.Reviewer != nil {
		p.reviewer = s.Reviewer.CloneWithCacheKey(approvalReviewCacheKey(s.Reviewer.PromptCacheKey))
		if s.ReviewTimeout != nil {
			p.reviewer.HTTP = &http.Client{Timeout: *s.ReviewTimeout, Transport: p}
		}
	} else {
		p.reviewer = s.Client.CloneWithCacheKey(approvalReviewCacheKey(s.Client.PromptCacheKey))
	}
	defs, _, _ := subtaskToolsAndPrompt(s.Profile, s.Writable, s.Tools)
	if s.Member != "" {
		defs = append(defs, tools.TeamMemberToolDefs()...)
	} else {
		defs = append(defs, tools.ChildToolDefs()...)
	}
	defs = append(defs, s.MCPTools...)
	prompt := subtaskPromptFor(s.Profile, s.Writable, defs)
	if s.AgentPrompt != "" {
		prompt += fmt.Sprintf("\n\nInstructions for agent type %q:\n%s", s.AgentType, s.AgentPrompt)
	}
	prompt += teamChildPrompt(s.Member, s.TaskID)
	c := &Config{
		worker: p, selectedModel: s.SelectedModel, Client: s.Client, Exec: executor, Session: store,
		Tools: defs, System: prompt,
		MaxSteps: s.MaxSteps, ContextLimit: s.ContextLimit, MaxLLMAttempts: s.Attempts,
		EmptyReplyRetries: s.EmptyReplyRetries,
		Headless:          s.Headless, DenyInsteadOfPrompt: s.Deny, DoomLoopThreshold: s.Doom,
		TraceRequests: s.Trace,
		OnEvent: func(e Event) {
			switch e.Kind {
			case EventStepUsage, EventLLMRequest, EventApproval, EventApprovalReview:
				e.SubtaskID = s.Invocation.ID
				p.call(investigationRequest{Kind: "event", Event: &e})
			case EventThinkingEnd:
				if e.Text != "" {
					_ = store.AppendThinking(e.Text)
				}
				e.SubtaskID = s.Invocation.ID
				e.Err, e.ToolErr = nil, nil
				p.send(investigationRequest{Kind: "stream_event", Event: &e})
			case EventThinkingDelta, EventTextDelta, EventToolStart, EventToolEnd, EventStepRetry, EventStepDiscard:
				e.SubtaskID = s.Invocation.ID
				var streamErr string
				if e.ToolErr != nil {
					streamErr = e.ToolErr.Error()
					e.ToolErr = nil
				}
				e.Err = nil
				p.send(investigationRequest{Kind: "stream_event", Event: &e, StreamError: streamErr})
			}
		},
		Ask: func(req ApprovalRequest) (bool, error) {
			req.SubtaskID = s.Invocation.ID
			reply := p.call(investigationRequest{Kind: "ask", Approval: &req})
			return reply.Approved, reply.err()
		},
	}
	c.ReceiveSteering = p.receiveSteers(c)
	if s.HasContinuation {
		c.ConfirmContinuation = func(req ContinuationRequest) (ContinuationDecision, error) {
			req.SubtaskID = s.Invocation.ID
			reply := p.call(investigationRequest{Kind: "continue", Continuation: &req})
			return reply.Decision, reply.err()
		}
	}
	answer, _, runErr := c.runTask(ctx, s.History, s.Intent)
	result.Report = session.SubtaskResult{Status: "completed", Reason: string(c.LastTerminalReason)}
	if errors.Is(runErr, ErrApprovalDetached) {
		result.Report.Status, result.Report.Reason = "cancelled", "approval_detached"
	} else if errors.Is(runErr, errSubtaskApprovalUnavailable) {
		result.Report.Status, result.Report.Reason = "cancelled", "approval_unavailable"
	} else if ctx.Err() != nil {
		result.Report.Status, result.Report.Reason = "cancelled", string(TerminalAbort)
	} else if runErr != nil {
		result.Report.Status = "failed"
		if s.SelectedModel && modelRejected(runErr) {
			result.Report.Reason = reasonModelUnavailable
			if s.Client != nil {
				result.Report.Provider, result.Report.Model = s.Client.Provider, s.Client.Model
			}
		}
		if answer == "" {
			answer = runErr.Error()
		}
	}
	result.Unfinished = unfinishedReport(answer)
	if plugins := executor.PluginsSnapshot(); plugins != nil && ctx.Err() == nil {
		answer = plugins.RunToolResultHooks(ctx, s.Invocation.ToolName, s.Invocation.Arguments, answer, runErr)
	}
	answer = strings.ToValidUTF8(answer, "\uFFFD")
	result.Report.Result = textutil.Prefix(answer, session.MaxSubtaskResultBytes)
	result.Report.Truncated = len(result.Report.Result) < len(answer)
	if result.Report.Truncated {
		result.FullAnswer = textutil.Prefix(answer, maxSubtaskReportBytes)
	}
	if c.persistErr != nil {
		result.StorageError = c.persistErr.Error()
	}
	return result
}
