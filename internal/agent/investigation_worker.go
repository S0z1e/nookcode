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
	"sync/atomic"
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
	WorktreeRoot                           string `json:",omitempty"`
	SandboxBin                             string `json:",omitempty"`
	Untrusted, Sandbox, ImageInput         bool
	Headless, Deny, Trace                  bool
	HasContinuation                        bool
	MaxSteps, ContextLimit, Attempts, Doom int
	SubtaskDepth, SubtaskMaxDepth          int
	MaxBackgroundSubtasks                  int
	SubtaskWorktree                        *bool `json:",omitempty"`
	Client                                 *llm.Client
	Reviewer                               *llm.Client `json:",omitempty"` // parent model for automatic approvals
	SelectedModel                          bool        `json:",omitempty"` // foreground investigationModel override
	Background                             bool        `json:",omitempty"` // inherited relay lane from the supervisor
	SlotPath                               []string    `json:",omitempty"` // slot pipe ownership from this worker to the root host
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
	Depth               int                  `json:",omitempty"` // child nesting depth for slot acquire/release
	SlotID              string               `json:",omitempty"` // async slot RPC correlation, bypasses callMu
	TargetSlotID        string               `json:",omitempty"` // subtask_slot_cancel: the acquire SlotID to withdraw
	Owner               string               `json:",omitempty"` // pipe owner of a slot token (sender's upstream pipe)
	Ancestors           []string             `json:",omitempty"` // owner chain from the immediate parent pipe to the root host
}

// teamRelay carries a member's team_send or team_mailbox call to the
// supervisor, which owns the session and decides the sender.
type teamRelay struct {
	To, Body string `json:",omitempty"`
}

type investigationResult struct {
	Report       session.SubtaskResult
	StorageError string
}

type investigationReply struct {
	Cancel              bool   // asynchronous, never consumes the reply to a request
	Steer               string `json:",omitempty"` // asynchronous follow-up delivered at child step boundaries
	Mode                string
	Approved            bool
	Decision            ContinuationDecision
	Error, StorageError string
	Detached, TimedOut  bool
	Provider            *providerFrame `json:",omitempty"`
	SlotID              string         `json:",omitempty"` // reply to an async slot RPC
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
	maxWorkerPendingSteerBytes = 256 * 1024
)

type investigationPeer struct {
	reviewer          *llm.Client // parent's model for automatic approvals
	out               *json.Encoder
	writeMu           sync.Mutex
	steerMu           sync.Mutex
	pendingSteers     []string
	pendingSteerBytes int
	exchanges         sync.Map // attempt ID to *providerExchange
	replies           <-chan investigationReply
	// callMu serializes blocking request/reply round-trips so concurrent callers
	// never read each other's reply off the single replies channel. Holding it
	// across a blocking ask (approval dialog) is intentional: while a prompt is
	// open, this worker's begin/usage/event peer.call frames wait until the dialog
	// closes. Streaming, fire-and-forget frames (stream_event, provider_post,
	// provider_relay, relay_usage) and async slot RPCs use send plus their own
	// exchange/reply routing and never wait on callMu, so a slot request blocked
	// on a nested child can neither stall nor deadlock reply delivery.
	callMu sync.Mutex
	// slotSeq/slotMu/slotWaiters implement async slot RPC replies keyed by
	// SlotID, independent of callMu and the single replies channel.
	slotSeq     atomic.Uint64
	slotMu      sync.Mutex
	slotWaiters map[string]*slotWaiter
	// slotPath is the upstream pipe-owner chain assigned by the supervisor.
	// inheritedBackground is the effective relay lane of this worker's parent.
	slotPath            []string
	inheritedBackground bool
}

type slotWaiter struct {
	ch       chan investigationReply
	req      investigationRequest
	canceled bool
}

func (p *investigationPeer) queueSteer(text string) {
	p.steerMu.Lock()
	defer p.steerMu.Unlock()
	if len(p.pendingSteers) >= maxWorkerPendingSteers || p.pendingSteerBytes+len(text) > maxWorkerPendingSteerBytes {
		return
	}
	p.pendingSteers = append(p.pendingSteers, text)
	p.pendingSteerBytes += len(text)
}

func (p *investigationPeer) takeSteers() []string {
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

// The serial child loop has at most one call request outstanding; callMu keeps
// each reply paired with its caller (see the callMu field comment for the dialog
// blocking trade-off). Losing the supervisor revokes the worker, including a
// callback stuck outside this loop.
func (p *investigationPeer) call(req investigationRequest) investigationReply {
	p.callMu.Lock()
	defer p.callMu.Unlock()
	p.send(req)
	return <-p.replies
}

// slotCall sends an async slot RPC and waits for its SlotID-matched reply
// without taking callMu. This lets a nested worker release a descendant slot
// while an intermediate slot acquire is blocked on another pipe.
func (p *investigationPeer) slotCall(ctx context.Context, req investigationRequest) (investigationReply, error) {
	if err := ctx.Err(); err != nil {
		return investigationReply{}, err
	}
	if (req.Kind == "subtask_slot_acquire" || req.Kind == "subtask_slot_release") && req.Owner == "" && len(p.slotPath) > 0 {
		req.Owner = p.slotPath[0]
		req.Ancestors = append([]string(nil), p.slotPath[1:]...)
	}
	id := fmt.Sprintf("slot-%d", p.slotSeq.Add(1))
	req.SlotID = id
	ch := make(chan investigationReply, 1)
	waiter := &slotWaiter{ch: ch, req: req}
	p.slotMu.Lock()
	if p.slotWaiters == nil {
		p.slotWaiters = make(map[string]*slotWaiter)
	}
	p.slotWaiters[id] = waiter
	p.slotMu.Unlock()
	p.send(req)
	select {
	case reply := <-ch:
		return reply, nil
	case <-ctx.Done():
		p.slotMu.Lock()
		if cur := p.slotWaiters[id]; cur != nil {
			// Keep the waiter registered so a racing grant is released
			// explicitly by deliverSlotReply instead of leaking a token.
			cur.canceled = true
			p.slotMu.Unlock()
			p.send(investigationRequest{Kind: "subtask_slot_cancel", TargetSlotID: id})
			return investigationReply{}, ctx.Err()
		}
		p.slotMu.Unlock()
		// The reply won the race and is already buffered in ch.
		return <-ch, nil
	}
}

func (p *investigationPeer) deliverSlotReply(r investigationReply) {
	p.slotMu.Lock()
	waiter := p.slotWaiters[r.SlotID]
	if waiter != nil {
		delete(p.slotWaiters, r.SlotID)
	}
	p.slotMu.Unlock()
	if waiter == nil {
		return
	}
	if waiter.canceled {
		if waiter.req.Kind == "subtask_slot_acquire" && r.Error == "" {
			// The pool granted the slot after the caller was canceled. Nobody
			// owns it now, so return it to the broker exactly once.
			go func() {
				_, _ = p.slotCall(context.Background(), investigationRequest{Kind: "subtask_slot_release", Depth: waiter.req.Depth, Owner: waiter.req.Owner, Ancestors: waiter.req.Ancestors})
			}()
		}
		return
	}
	waiter.ch <- r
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
			} else if r.Steer != "" {
				peer.queueSteer(r.Steer)
			} else if r.Provider != nil {
				peer.receiveProviderFrame(r.Provider)
			} else if r.SlotID != "" {
				peer.deliverSlotReply(r)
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
	p.slotPath = append([]string(nil), s.SlotPath...)
	p.inheritedBackground = s.Background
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
		executor.Plugins = reg
	}
	// All worker LLM HTTP traffic goes over the supervisor pipe transport.
	httpTimeout := s.Client.Timeout
	if s.HTTPTimeout != nil {
		httpTimeout = *s.HTTPTimeout
	}
	if httpTimeout <= 0 {
		httpTimeout = llm.DefaultTotalTimeout
	}
	s.Client.HTTP = &http.Client{Timeout: httpTimeout, Transport: p}
	if s.Reviewer != nil {
		p.reviewer = s.Reviewer.CloneWithCacheKey(approvalReviewCacheKey(s.Reviewer.PromptCacheKey))
	} else {
		p.reviewer = s.Client.CloneWithCacheKey(approvalReviewCacheKey(s.Client.PromptCacheKey))
	}
	reviewTimeout := p.reviewer.Timeout
	if s.ReviewTimeout != nil {
		reviewTimeout = *s.ReviewTimeout
	}
	if reviewTimeout <= 0 {
		reviewTimeout = llm.DefaultTotalTimeout
	}
	p.reviewer.HTTP = &http.Client{Timeout: reviewTimeout, Transport: p}
	c := &Config{
		worker: p, selectedModel: s.SelectedModel, Client: s.Client, Exec: executor, Session: store,
		MaxSteps: s.MaxSteps, ContextLimit: s.ContextLimit, MaxLLMAttempts: s.Attempts,
		MaxBackgroundSubtasks: s.MaxBackgroundSubtasks, SubtaskWorktree: s.SubtaskWorktree,
		SubtaskMaxDepth: s.SubtaskMaxDepth, SubtaskDepth: s.SubtaskDepth, SubtaskWritable: s.Writable,
		Headless: s.Headless, DenyInsteadOfPrompt: s.Deny, DoomLoopThreshold: s.Doom,
		TraceRequests: s.Trace,
		ReceiveSteering: func(finishing bool, deliver func(string) bool) {
			if finishing {
				p.takeSteers()
				return
			}
			for _, text := range p.takeSteers() {
				if !deliver(text) {
					return
				}
			}
		},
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
			case EventThinkingDelta, EventTextDelta, EventToolStart, EventToolEnd, EventStepRetry, EventStepDiscard, EventSubtaskStarted, EventSubtaskDone:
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
	defs, prompt, _ := subtaskToolsAndPrompt(s.Profile, s.Writable, s.Tools, c.remainingSubtaskDepth() > 0, subtaskWorktreeSettingEnabled(s.SubtaskWorktree))
	if s.Member != "" {
		defs = append(defs, tools.TeamMemberToolDefs()...)
		prompt += fmt.Sprintf("\nYou are team member %q. Use team_send to message the lead (to \"lead\") or another teammate, and team_mailbox to read messages sent to you.", s.Member)
	}
	c.Tools, c.System = defs, prompt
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
	if executor.Plugins != nil && ctx.Err() == nil {
		answer = executor.Plugins.RunToolResultHooks(ctx, s.Invocation.ToolName, s.Invocation.Arguments, answer, runErr)
	}
	answer = strings.ToValidUTF8(answer, "\uFFFD")
	result.Report.Result = textutil.Prefix(answer, session.MaxSubtaskResultBytes)
	result.Report.Truncated = len(result.Report.Result) < len(answer)
	if c.persistErr != nil {
		result.StorageError = c.persistErr.Error()
	}
	return result
}
