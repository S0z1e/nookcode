package rpc

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"nook/internal/agent"
	"nook/internal/approvalmode"
	"nook/internal/config"
)

type dialogResult[Ans any] struct {
	ans Ans
	err error
}

type dialogEntry[Meta, Ans any] struct {
	ch   chan dialogResult[Ans]
	meta Meta
}

// dialogBroker manages one interactive RPC dialog channel (approvals,
// continuations, or ask_user questions) with connection-scoped IDs and
// deterministic teardown on abort, detach, or shutdown.
type dialogBroker[Meta, Ans any] struct {
	mu      sync.Mutex
	seq     int
	pending map[string]dialogEntry[Meta, Ans]
}

func (b *dialogBroker[Meta, Ans]) open(s *Server, ctx context.Context, prefix string, meta Meta) (string, chan dialogResult[Ans], error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if s.isDetached() {
		return "", nil, agent.ErrApprovalDetached
	}
	if s.isDone() {
		return "", nil, errShutdown
	}
	if err := ctx.Err(); err != nil {
		return "", nil, err
	}
	b.seq++
	id := s.scopedRequestID(prefix, b.seq)
	ch := make(chan dialogResult[Ans], 1)
	if b.pending == nil {
		b.pending = map[string]dialogEntry[Meta, Ans]{}
	}
	b.pending[id] = dialogEntry[Meta, Ans]{ch: ch, meta: meta}
	return id, ch, nil
}

func (b *dialogBroker[Meta, Ans]) remove(id string) {
	b.mu.Lock()
	delete(b.pending, id)
	b.mu.Unlock()
}

func (b *dialogBroker[Meta, Ans]) resolve(id string, ans Ans) bool {
	b.mu.Lock()
	entry, ok := b.pending[id]
	if ok {
		delete(b.pending, id)
	}
	b.mu.Unlock()
	if !ok {
		return false
	}
	select {
	case entry.ch <- dialogResult[Ans]{ans: ans}:
	default:
	}
	return true
}

func (b *dialogBroker[Meta, Ans]) failAll(err error) {
	b.mu.Lock()
	pending := b.pending
	b.pending = nil
	b.mu.Unlock()
	for _, entry := range pending {
		select {
		case entry.ch <- dialogResult[Ans]{err: err}:
		default:
		}
	}
}

func waitDialog[Meta, Ans any](s *Server, b *dialogBroker[Meta, Ans], ctx context.Context, kind, id string, ch <-chan dialogResult[Ans], fallback Ans) (Ans, error) {
	defer b.remove(id)
	var timeoutCh <-chan time.Time
	if s.approvalTimeout > 0 {
		timer := time.NewTimer(s.approvalTimeout)
		defer timer.Stop()
		timeoutCh = timer.C
	}
	select {
	case res := <-ch:
		if res.err != nil {
			return fallback, res.err
		}
		return res.ans, nil
	case <-timeoutCh:
	case <-ctx.Done():
	case <-s.done:
	}
	if s.isDetached() {
		return fallback, agent.ErrApprovalDetached
	}
	if ctx.Err() != nil {
		return fallback, ctx.Err()
	}
	if s.isDone() {
		return fallback, errShutdown
	}
	return fallback, fmt.Errorf("%w: %s request %s after %s", agent.ErrApprovalTimedOut, kind, id, s.approvalTimeout)
}

func (s *Server) scopedRequestID(prefix string, seq int) string {
	scope := s.connectionID
	if scope == "" {
		scope = rand.Text()
	}
	return fmt.Sprintf("%s-%s-%d", prefix, scope, seq)
}

func (s *Server) checkResponseConnection(req Request, kind, id string) error {
	if req.ConnectionID != "" && req.ConnectionID != s.connectionID {
		return fmt.Errorf("%s id %q belongs to connection %q, not current connection %q", kind, id, req.ConnectionID, s.connectionID)
	}
	return nil
}

// ask is Config.Ask for RPC mode: it emits approval_request (with the id the
// GUI must echo) and blocks until the GUI answers, the turn is aborted, or the
// server shuts down.
func (s *Server) ask(req agent.ApprovalRequest) (bool, error) {
	ctx := req.Context
	if ctx == nil {
		ctx = context.Background()
	}
	s.approvals.mu.Lock()
	mode := s.app.Cfg.ApprovalMode()
	if (mode == approvalmode.FullAccess || mode == approvalmode.Auto) && !s.app.Cfg.ApprovalRequired(mode, req) {
		s.approvals.mu.Unlock()
		err := ctx.Err()
		return err == nil, err
	}
	if s.isDetached() {
		s.approvals.mu.Unlock()
		return false, agent.ErrApprovalDetached
	}
	if s.isDone() {
		s.approvals.mu.Unlock()
		return false, errShutdown
	}
	if err := ctx.Err(); err != nil {
		s.approvals.mu.Unlock()
		return false, err
	}
	s.approvals.seq++
	id := s.scopedRequestID("appr", s.approvals.seq)
	ch := make(chan dialogResult[bool], 1)
	if s.approvals.pending == nil {
		s.approvals.pending = map[string]dialogEntry[agent.ApprovalRequest, bool]{}
	}
	s.approvals.pending[id] = dialogEntry[agent.ApprovalRequest, bool]{ch: ch, meta: req}
	s.approvals.mu.Unlock()

	s.writeEvent(Event{
		Type: "approval_request", ID: id, Tool: req.ToolName,
		ToolCallID: req.ToolCallID, InvocationID: req.InvocationID,
		SubtaskID: req.SubtaskID, StepID: req.StepID,
		TargetPath: req.TargetPath, Args: parseToolArgs(req.Arguments),
		Prompt: req.Prompt(),
	})
	return waitDialog(s, &s.approvals, ctx, "approval", id, ch, false)
}

func (s *Server) handleApprovalResponse(req Request) {
	if err := s.checkResponseConnection(req, "approval", req.ApprovalID); err != nil {
		s.respond(req, nil, err)
		return
	}
	if !s.approvals.resolve(req.ApprovalID, req.Approved) {
		s.respond(req, nil, fmt.Errorf("unknown approval id %q", req.ApprovalID))
		return
	}
	s.respond(req, okResponse{OK: true}, nil)
}

// handleSetApprovalMode runs on the reader goroutine so mode switches take
// effect immediately without waiting behind a running turn or blocked dialog.
func (s *Server) handleSetApprovalMode(req Request) {
	s.approvals.mu.Lock()
	if err := s.app.SetApprovalMode(req.Mode); err != nil {
		s.approvals.mu.Unlock()
		s.respond(req, nil, err)
		return
	}
	s.mu.Lock()
	s.state.mode = req.Mode
	s.state.status.ApprovalMode = req.Mode
	s.mu.Unlock()
	if req.Mode == approvalmode.FullAccess || req.Mode == approvalmode.Auto {
		for id, entry := range s.approvals.pending {
			if !s.app.Cfg.ApprovalRequired(req.Mode, entry.meta) {
				delete(s.approvals.pending, id)
				select {
				case entry.ch <- dialogResult[bool]{ans: true}:
				default:
				}
			}
		}
	}
	s.approvals.mu.Unlock()
	s.respond(req, modeResponse{Mode: req.Mode}, nil)
}

// confirmContinuation is Config.ConfirmContinuation for RPC mode.
func (s *Server) confirmContinuation(req agent.ContinuationRequest) (agent.ContinuationDecision, error) {
	s.turnMu.Lock()
	ctx := s.turnCtx
	s.turnMu.Unlock()
	if req.Context != nil {
		ctx = req.Context
	}
	if ctx == nil {
		ctx = context.Background()
	}
	deny := agent.ContinuationDecision{Outcome: agent.ContinuationDeny}
	id, ch, err := s.continuations.open(s, ctx, "cont", struct{}{})
	if err != nil {
		return deny, err
	}
	s.writeEvent(Event{
		Type: "continuation_request", ID: id, Tool: req.ToolName,
		SubtaskID: req.SubtaskID, StepID: req.StepID,
		Prompt: req.InputPreview, RepeatCount: req.RepeatCount, Threshold: req.Threshold,
	})
	return waitDialog(s, &s.continuations, ctx, "continuation", id, ch, deny)
}

func (s *Server) handleContinuationResponse(req Request) {
	if err := s.checkResponseConnection(req, "continuation", req.ContinuationID); err != nil {
		s.respond(req, nil, err)
		return
	}
	dec := agent.ContinuationDecision{Outcome: agent.ContinuationOutcome(req.Decision), UpdatedArgs: req.UpdatedArgs}
	switch dec.Outcome {
	case agent.ContinuationOnce, agent.ContinuationSession, agent.ContinuationDeny:
	default:
		s.respond(req, nil, fmt.Errorf("unknown continuation decision %q", req.Decision))
		return
	}
	if dec.UpdatedArgs != "" {
		var args map[string]json.RawMessage
		if err := json.Unmarshal([]byte(dec.UpdatedArgs), &args); err != nil || args == nil {
			s.respond(req, nil, fmt.Errorf("updated_args must be a JSON object"))
			return
		}
	}
	if !s.continuations.resolve(req.ContinuationID, dec) {
		s.respond(req, nil, fmt.Errorf("unknown continuation id %q", req.ContinuationID))
		return
	}
	s.respond(req, okResponse{OK: true}, nil)
}

// askQuestion is Config.AskQuestion for RPC mode.
func (s *Server) askQuestion(req agent.QuestionRequest) (agent.QuestionAnswers, error) {
	ctx := req.Context
	if ctx == nil {
		ctx = context.Background()
	}
	id, ch, err := s.questions.open(s, ctx, "quest", struct{}{})
	if err != nil {
		return agent.QuestionAnswers{}, err
	}
	s.writeEvent(Event{Type: "question_request", ID: id, Questions: req.Questions})
	return waitDialog(s, &s.questions, ctx, "question", id, ch, agent.QuestionAnswers{})
}

func (s *Server) handleQuestionResponse(req Request) {
	if err := s.checkResponseConnection(req, "question", req.QuestionID); err != nil {
		s.respond(req, nil, err)
		return
	}
	if !s.questions.resolve(req.QuestionID, agent.QuestionAnswers{Answers: req.Answers}) {
		s.respond(req, nil, fmt.Errorf("unknown question id %q", req.QuestionID))
		return
	}
	s.respond(req, okResponse{OK: true}, nil)
}

func (s *Server) failAllDialogs(err error) {
	s.approvals.failAll(err)
	s.continuations.failAll(err)
	s.questions.failAll(err)
}

func applyApprovalTimeout(s *Server) []string {
	var notices []string
	s.approvalTimeout = time.Duration(config.DefaultApprovalTimeoutSeconds) * time.Second
	if s.app != nil && s.app.Config != nil && s.app.Config.ApprovalTimeoutSeconds != nil {
		secs := int64(*s.app.Config.ApprovalTimeoutSeconds)
		if secs >= 0 && secs <= config.MaxApprovalTimeoutSeconds {
			s.approvalTimeout = time.Duration(secs) * time.Second
		} else {
			msg := fmt.Sprintf("invalid approvalTimeoutSeconds %d (must be between 0 and %d); using %s", secs, config.MaxApprovalTimeoutSeconds, s.approvalTimeout)
			fmt.Fprintf(os.Stderr, "warning: %s\n", msg)
			notices = append(notices, msg)
		}
	}
	if raw := strings.TrimSpace(os.Getenv("NOOK_APPROVAL_TIMEOUT_SECONDS")); raw != "" {
		secs, err := strconv.ParseInt(raw, 10, 64)
		if err != nil || secs < 0 || secs > config.MaxApprovalTimeoutSeconds {
			msg := fmt.Sprintf("invalid NOOK_APPROVAL_TIMEOUT_SECONDS %q (must be an integer between 0 and %d); using %s", raw, config.MaxApprovalTimeoutSeconds, s.approvalTimeout)
			fmt.Fprintf(os.Stderr, "warning: %s\n", msg)
			notices = append(notices, msg)
			return notices
		}
		s.approvalTimeout = time.Duration(secs) * time.Second
	}
	return notices
}
