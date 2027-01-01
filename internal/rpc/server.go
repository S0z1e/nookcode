// Package rpc's server: one harness process speaking JSONL over stdio.
//
// Concurrency is deliberately boring: a reader goroutine decodes stdin
// and answers read-only queries (get_state, status, help, usage, jobs)
// immediately; everything that touches history or the session goes through
// one work queue, and a single agent goroutine runs one item at a time. The
// reader resolves dialogs, cancels turns, and handles queue edits
// immediately, even while the agent goroutine is busy.
//
// stdout carries protocol data only; diagnostics go to stderr.
package rpc

import (
	"bufio"
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"nook/internal/agent"
	"nook/internal/app"
	"nook/internal/llm"
	"nook/internal/plugins"
	"nook/internal/session"
)

const (
	protocolVersion    = 1
	maxQueue           = 64
	maxToolOutputChars = 32 * 1024
	defaultDetachGrace = 5 * time.Second
	// deltaCoalesceAt is the ordinary-queue fill at which streaming deltas
	// start merging.
	deltaCoalesceAt = 0.5
)

// observeRPCServer, when set by tests, receives the server Run is about to
// serve. Production leaves it nil.
var observeRPCServer func(*Server)

var (
	errAborted  = errors.New("turn aborted")
	errShutdown = errors.New("rpc server is shutting down")
)

// serverState is the read-only snapshot a GUI polls with get_state/status.
// It is refreshed by the agent goroutine after every work item, so the
// reader goroutine can answer without touching runner state.
type serverState struct {
	workspaceTrusted         bool
	streaming                bool
	turns                    int
	sessionUsage             llm.Usage
	runUsage                 llm.Usage
	messages                 int
	sessionID                string
	model, api, mode, root   string
	contextWindow, maxTokens int
	autoCompactTokens        int
	contextTokens            int
	contextTokensEstimated   bool
	maxSteps                 int
	toolMode                 string
	teamMode                 bool
	plugins                  *plugins.Registry
	store                    *session.Store
	status                   app.StatusSnapshot
	effort                   effortState
}

// Server owns one harness process's RPC conversation.
type Server struct {
	app    *app.App
	runner *app.Runner
	in     io.Reader
	out    io.Writer

	mu           sync.Mutex // guards state, never output I/O
	writeMu      sync.Mutex // orders frames, independent from state
	output       *protocolOutput
	outputFailed bool
	sequence     uint64
	connectionID string
	inputErr     error
	state        serverState
	meta         atomic.Pointer[turnMeta]

	// Coalesce high-frequency streaming deltas only when output is under backpressure.
	deltaPending bool
	deltaEvent   Event
	deltaBuf     strings.Builder
	deltaTimer   *time.Timer
	// gap is the omitted streaming run waiting for its output_gap marker.
	gap *outputGap
	// detachCancels is read without the server lock. The default keeps a
	// detached turn running.
	detachCancels atomic.Bool

	workMu        sync.Mutex // guards the work queue and its state
	work          workRing
	workReady     *sync.Cond
	promptRunning bool // from dequeue until the turn settles
	closed        bool
	detached      bool // true when output failed and an active turn is finishing in grace window
	steeringTurn  string
	steeringQueue []string // selected prompt IDs, in selection order
	steeringClaim string   // currently being saved to the active turn

	done     chan struct{}
	doneOnce sync.Once

	approvals       dialogBroker[agent.ApprovalRequest, bool]
	continuations   dialogBroker[struct{}, agent.ContinuationDecision]
	questions       dialogBroker[struct{}, agent.QuestionAnswers]
	approvalTimeout time.Duration

	turnMu        sync.Mutex
	metaSession   string
	turnCtx       context.Context
	turnCancel    context.CancelFunc
	turnAborted   bool
	turnID        string
	turnRequestID string
	stepID        string

	// turnUsage / turnOutcome / backgroundOrigins are agent-goroutine-only.
	turnUsage         llm.Usage
	turnOutcome       *turnOutcome
	backgroundOrigins map[string]eventOrigin
}

// Run serves RPC on in/out until the GUI quits or closes stdin. It
// returns nil on an orderly shutdown.
func Run(a *app.App, runner *app.Runner, in io.Reader, out io.Writer) error {
	s := &Server{
		app:    a,
		runner: runner,
		in:     in,
		out:    out,
		done:   make(chan struct{}),
	}
	s.workReady = sync.NewCond(&s.workMu)
	return s.run()
}

func (s *Server) onOutputFailure() {
	s.mu.Lock()
	already := s.outputFailed
	s.outputFailed = true
	s.mu.Unlock()
	if already {
		return
	}
	s.detach()
	if c, ok := s.in.(io.Closer); ok {
		_ = c.Close()
	}
}

func (s *Server) run() error {
	defer handleStdoutBrokenPipe(s.out)()
	startupNotices := applyApprovalTimeout(s)
	s.detachCancels.Store(rpcDetachCancels())
	s.connectionID = rand.Text()
	s.output = newProtocolOutputWithPolicy(s.out, s.onOutputFailure, rpcOutputPolicy())
	if observeRPCServer != nil {
		observeRPCServer(s)
	}
	s.app.Cfg.Ask = s.ask
	s.app.Cfg.ConfirmContinuation = s.confirmContinuation
	s.app.Cfg.AskQuestion = s.askQuestion
	s.app.Cfg.ReceiveSteering = s.receiveSteering
	s.app.Cfg.HasPendingSteering = s.hasPendingSteering
	s.runner.OnCompact = func(messages, summaryTokens int) {
		ev := Event{Type: "compacted", Messages: messages, SummaryTokens: summaryTokens}
		if s.app != nil && s.app.Cfg != nil && s.app.Cfg.LastCompactStats != nil {
			st := s.app.Cfg.LastCompactStats
			ev.Reason = st.Reason
			ev.CompactMode = st.Mode
			ev.BeforeTokens = st.BeforeTokens
			ev.AfterTokens = st.AfterTokens
			ev.PrunedOutputs = st.PrunedOutputs
			ev.Steps = st.Steps
			ev.DurationMS = st.DurationMS
			ev.SummaryText = st.SummaryText
			ev.SummaryTrunc = st.SummaryTrunc
			ev.BeforeParts = st.BeforeParts
			ev.AfterParts = st.AfterParts
			ev.RetainedCount = st.RetainedCount
			ev.Archive = st.Archive
		}
		s.writeEvent(ev)
	}
	s.refreshState()
	fmt.Fprintf(os.Stderr, "nookcode rpc ready: session %s (stdin/stdout JSONL)\n", s.app.Store.ID)
	readyMaxSteps := s.state.maxSteps
	s.writeEvent(Event{
		Type: "ready", Protocol: protocolVersion,
		Session: s.app.Store.ID, Model: s.app.Cfg.Client.Model, API: s.app.Cfg.Client.API,
		Mode: s.app.Cfg.ApprovalMode(), Root: s.app.Root,
		MaxSteps: &readyMaxSteps,
		Resumed:  s.app.ResumedMessage != "", Messages: len(s.app.History),
		ResumedMessage: s.app.ResumedMessage,
	})
	for _, msg := range startupNotices {
		s.writeEvent(Event{Type: "notice", Text: msg})
	}
	// Register OnEvent AFTER ready + startup notices so no asynchronous notice
	// can race ahead of the ready frame.
	s.app.SetOnEvent(s.onEvent)
	go s.readLoop()
	s.agentLoop()
	s.writeMu.Lock()
	// Flush coalesced deltas FIRST so any dropped coalesced delta is folded
	// into the final output_gap committed immediately after.
	s.flushDeltaLocked()
	if s.gap != nil {
		s.commitGapLocked()
	}
	s.writeMu.Unlock()
	s.doneOnce.Do(func() { close(s.done) })
	if c, ok := s.in.(io.Closer); ok {
		_ = c.Close()
	}
	closeErr := s.app.Close()
	outputErr := s.output.finish()
	s.mu.Lock()
	inputErr := s.inputErr
	s.mu.Unlock()
	return errors.Join(closeErr, outputErr, inputErr)
}

// readLoop decodes stdin lines (LF only) until EOF, then shuts down.
func (s *Server) readLoop() {
	sc := bufio.NewScanner(s.in)
	sc.Buffer(make([]byte, 64<<10), 4<<20)
	for sc.Scan() {
		if s.isDone() {
			return
		}
		s.handleLine(sc.Text())
	}
	if err := sc.Err(); err != nil && !s.isDone() && !s.isDetached() {
		s.mu.Lock()
		s.inputErr = fmt.Errorf("read rpc request: %w", err)
		s.mu.Unlock()
		s.writeEvent(Event{Type: "error", Error: "rpc request exceeds the size limit or input failed"})
	}
	if s.isDetached() {
		<-s.done
		return
	}
	s.shutdown()
}

func (s *Server) handleLine(line string) {
	if strings.TrimSpace(line) == "" {
		return
	}
	req, err := decodeRequest(line)
	if err != nil {
		s.writeEvent(Event{Type: "error", Error: fmt.Sprintf("invalid request: %v", err)})
		return
	}
	switch req.Type {
	case "approval_response":
		s.handleApprovalResponse(req)
	case "continuation_response":
		s.handleContinuationResponse(req)
	case "question_response":
		s.handleQuestionResponse(req)
	case "abort":
		s.handleAbort(req)
	case "subtasks":
		s.respond(req, subtasksResponse{Subtasks: s.app.Cfg.Subtasks()}, nil)
	case "cancel_subtask":
		if req.InvocationID == "" {
			s.respond(req, nil, fmt.Errorf("cancel_subtask requires invocation_id"))
			return
		}
		s.respond(req, cancelSubResponse{Cancelled: s.app.Cfg.CancelSubtask(req.InvocationID)}, nil)
	case "steer_subtask":
		if req.InvocationID == "" || strings.TrimSpace(req.Message) == "" {
			s.respond(req, nil, fmt.Errorf("steer_subtask requires invocation_id and message"))
			return
		}
		s.respond(req, steerSubResponse{Steered: s.app.Cfg.SteerSubtask(req.InvocationID, req.Message)}, nil)
	case "get_state", "status", "help", "usage", "jobs", "todos", "team_status", "list_sessions", "search_sessions", "list_trash", "list_plugins", "list_models", "list_skills", "history":
		s.handleQuery(req)
	case "prompt":
		s.handlePrompt(req)
	case "clear_queue":
		s.handleClearQueue(req)
	case "steer_prompt":
		s.handleSteerPrompt(req)
	case "set_approval_mode":
		s.handleSetApprovalMode(req)
	case "compact":
		// With a follow-up message, compaction is the start of a turn.
		if msg := strings.TrimSpace(req.Message); msg != "" {
			req.Message = "/compact " + msg
			s.enqueueTurn(req)
			return
		}
		s.enqueue(req, workControl)
	case "clear", "new_session", "skill", "quit", "attach_image", "list_pending_images", "attach_file", "list_pending_files", "attach_document", "list_pending_documents", "clear_pending_attachments", "set_model", "set_effort", "set_context_window", "rename_session", "resume_session", "delete_session", "restore_trash", "purge_trash", "purge_expired_trash", "set_tool_mode", "set_team_mode", "undo", "rollback", "prune_artifacts", "stop_job", "export", "command", "reload_plugins":
		s.enqueue(req, workControl)
	default:
		s.respond(req, nil, fmt.Errorf("unknown request type %q", req.Type))
	}
}

// enqueue acknowledges prompts immediately. Control requests receive their
// response from the agent goroutine, after the control has run.
func (s *Server) enqueue(req Request, kind workKind) {
	s.workMu.Lock()
	if s.closed {
		s.workMu.Unlock()
		s.respond(req, nil, errShutdown)
		return
	}
	if s.work.len() == maxQueue {
		s.workMu.Unlock()
		s.respond(req, nil, errors.New("prompt queue is full"))
		return
	}
	disposition := "started"
	if s.promptRunning || s.work.len() > 0 {
		disposition = "queued"
	}
	s.work.push(workItem{kind: kind, req: req})
	s.workReady.Signal()
	s.workMu.Unlock()
	if kind == workPrompt {
		s.respond(req, promptAcceptResponse{Disposition: disposition, TurnID: req.TurnID}, nil)
	}
}

// agentLoop runs one work item at a time until shutdown.
func (s *Server) agentLoop() {
	for {
		item, ok := s.takeWork()
		if !ok {
			return
		}
		if item.req.accepted != nil {
			// Publish the acceptance frame before events for this turn.
			<-item.req.accepted
		}
		if s.isDone() {
			return
		}
		switch item.kind {
		case workPrompt:
			s.runTurn(item.req)
		case workControl:
			s.doControl(item.req)
		}
		s.refreshState()
	}
}

func (s *Server) takeWork() (workItem, bool) {
	s.workMu.Lock()
	defer s.workMu.Unlock()
	for s.work.len() == 0 && !s.closed {
		s.workReady.Wait()
	}
	if s.closed {
		return workItem{}, false
	}
	item, _ := s.work.pop()
	s.promptRunning = item.kind == workPrompt
	return item, true
}

func (s *Server) finishPrompt() {
	s.workMu.Lock()
	s.promptRunning = false
	s.workMu.Unlock()
}

func (s *Server) refreshState() {
	status := s.app.StatusSnapshot()
	stepsLimit, stepsLimited := s.app.EffectiveMaxSteps()
	if !stepsLimited {
		stepsLimit = 0
	}
	sid := ""
	if s.app.Store != nil {
		sid = s.app.Store.ID
	}
	contextTokens := 0
	contextTokensEstimated := true
	if s.app.Cfg != nil {
		contextTokens, contextTokensEstimated = s.app.Cfg.ContextTokens(s.app.History)
	}
	s.mu.Lock()
	s.state.messages = len(s.app.History)
	s.state.sessionID = sid
	s.state.store = s.app.Store
	s.state.status = status
	s.state.turns = s.runner.Turns
	s.state.sessionUsage = s.runner.SessionUsage
	s.state.runUsage = s.runner.RunUsage
	s.state.toolMode = string(s.runner.App.ToolMode())
	s.state.teamMode = s.runner.App.TeamMode()
	s.state.plugins = s.runner.App.Plugins
	s.state.model, s.state.api = s.app.Cfg.Client.Model, s.app.Cfg.Client.API
	s.state.mode, s.state.root = s.app.Cfg.ApprovalMode(), s.app.Root
	s.state.workspaceTrusted = s.app.WorkspaceTrusted
	s.state.contextWindow, s.state.maxTokens = s.app.ContextLimit, s.app.Cfg.Client.MaxTokens
	s.state.maxSteps = stepsLimit
	s.state.autoCompactTokens = s.app.Cfg.AutoCompactTokens()
	s.state.contextTokens = contextTokens
	s.state.contextTokensEstimated = contextTokensEstimated
	s.state.effort = s.currentEffort()
	s.mu.Unlock()

	s.turnMu.Lock()
	s.metaSession = sid
	s.publishMetaLocked()
	s.turnMu.Unlock()
}

func (s *Server) setStreaming(v bool) {
	s.mu.Lock()
	s.state.streaming = v
	s.mu.Unlock()
}

func rpcDetachGrace() time.Duration {
	if raw := strings.TrimSpace(os.Getenv("NOOK_RPC_DETACH_GRACE_SECONDS")); raw != "" {
		if secs, err := strconv.Atoi(raw); err == nil && secs >= 0 {
			return time.Duration(secs) * time.Second
		}
	}
	return defaultDetachGrace
}

func rpcOutputPolicy() string {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("NOOK_RPC_OUTPUT_POLICY"))) {
	case outputPolicyDisconnect, "fail", "detach":
		return outputPolicyDisconnect
	default:
		return outputPolicyDrop
	}
}

func rpcDetachCancels() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("NOOK_RPC_DETACH_CANCEL"))) {
	case "1", "true", "yes":
		return true
	default:
		return false
	}
}

func (s *Server) isDetached() bool {
	s.workMu.Lock()
	d := s.detached
	s.workMu.Unlock()
	return d
}

func (s *Server) closeWorkQueueLocked() {
	if !s.closed {
		s.closed = true
		s.work.clear()
		s.steeringTurn = ""
		s.steeringQueue = nil
		if s.workReady != nil {
			s.workReady.Signal()
		}
	}
}

func (s *Server) detach() {
	s.workMu.Lock()
	s.detached = true
	s.closeWorkQueueLocked()
	s.workMu.Unlock()
	if s.detachCancels.Load() {
		s.turnMu.Lock()
		active := s.turnCancel != nil
		s.turnMu.Unlock()
		grace := rpcDetachGrace()
		if !active || grace <= 0 {
			s.shutdown()
			return
		}
		time.AfterFunc(grace, func() {
			if !s.isDone() {
				s.shutdown()
			}
		})
	}
	s.failAllDialogs(agent.ErrApprovalDetached)
}

func (s *Server) shutdown() {
	s.turnMu.Lock()
	if s.turnCancel != nil {
		s.turnAborted = true
		s.turnCancel()
	}
	s.doneOnce.Do(func() {
		if s.done != nil {
			close(s.done)
		}
	})
	s.turnMu.Unlock()
	s.workMu.Lock()
	s.closeWorkQueueLocked()
	s.workMu.Unlock()
	if s.isDetached() {
		s.failAllDialogs(agent.ErrApprovalDetached)
		return
	}
	s.failAllDialogs(errShutdown)
}

func (s *Server) isDone() bool {
	if s.done == nil {
		return false
	}
	select {
	case <-s.done:
		return true
	default:
		return false
	}
}
