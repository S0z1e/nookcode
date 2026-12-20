package rpc

import (
	"context"
	"crypto/rand"
	"unicode/utf8"

	"nook/internal/agent"
	"nook/internal/llm"
	"nook/internal/tools"
)

type turnMeta struct {
	session   string
	turnID    string
	requestID string
	stepID    string
}

type eventOrigin struct{ turnID, requestID, stepID string }

type turnOutcome struct {
	text    string
	usage   llm.Usage
	err     error
	reason  agent.TerminalReason
	outcome agent.TaskOutcome
}

func (s *Server) publishMetaLocked() {
	s.meta.Store(&turnMeta{
		session:   s.metaSession,
		turnID:    s.turnID,
		requestID: s.turnRequestID,
		stepID:    s.stepID,
	})
}

// onEvent translates the loop's event stream into RPC events. It runs
// serially for parent and child steps, so turnUsage and turnOutcome need
// no locking. A child step must not change the current parent step ID.
func (s *Server) onEvent(ev agent.Event) {
	if ev.Kind == agent.EventNotice {
		e := Event{Type: "notice", Session: ev.SessionID, Text: ev.Text, Job: ev.JobID, Status: ev.NoticeLevel}
		if ev.Err != nil {
			e.Error = ev.Err.Error()
		}
		s.writeEvent(e)
		return
	}

	if ev.SubtaskID == "" {
		if meta := s.meta.Load(); meta == nil || meta.stepID != ev.StepID {
			s.turnMu.Lock()
			s.stepID = ev.StepID
			s.publishMetaLocked()
			s.turnMu.Unlock()
		}
	}

	switch ev.Kind {
	case agent.EventTextDelta:
		s.writeEvent(Event{Type: "text_delta", Text: ev.Text})
	case agent.EventThinkingDelta:
		s.writeEvent(Event{Type: "thinking_delta", Text: ev.Text})
	case agent.EventThinkingEnd:
		s.writeEvent(Event{Type: "thinking_end", Text: ev.Text})
	case agent.EventStepUsage:
		if s.turnUsage.CanAdd(ev.Usage) {
			s.turnUsage.Add(ev.Usage)
		}
		s.writeEvent(Event{Type: "step_usage", StepID: ev.StepID, SubtaskID: ev.SubtaskID, Usage: usageJSON(ev.Usage)})
	case agent.EventLLMRequest:
		s.writeEvent(Event{Type: "llm_request", StepID: ev.StepID, SubtaskID: ev.SubtaskID, Request: ev.Request, Operation: ev.Operation, Attempt: ev.Attempt})
	case agent.EventToolStart:
		s.writeEvent(Event{Type: "tool_start", Tool: ev.ToolName, ToolCallID: ev.ToolCallID, InvocationID: ev.InvocationID, Args: parseToolArgs(ev.ToolArgs)})
	case agent.EventSubtaskStarted:
		s.writeEvent(Event{Type: "subtask_started", Tool: ev.ToolName, ToolCallID: ev.ToolCallID, InvocationID: ev.InvocationID, OutputFile: ev.ToolOutputFile, Background: ev.Background})
	case agent.EventSubtaskDone:
		s.writeEvent(Event{
			Type: "subtask_done", Tool: ev.ToolName, ToolCallID: ev.ToolCallID, InvocationID: ev.InvocationID,
			Status: ev.Text, OutputFile: ev.ToolOutputFile, Output: ev.ToolOutput, Truncated: ev.ToolTruncated, Background: true,
		})
	case agent.EventToolEnd:
		out, trunc := capOutput(ev.ToolOutput, maxToolOutputChars)
		e := Event{
			Type: "tool_end", Tool: ev.ToolName, ToolCallID: ev.ToolCallID, InvocationID: ev.InvocationID,
			Output: out, Truncated: trunc || ev.ToolTruncated, CountLowerBound: ev.ToolCountLowerBound,
			Status: string(ev.ToolStatus), ExitCode: ev.ToolExitCode, OutputFile: ev.ToolOutputFile,
		}
		if ev.ToolErr != nil {
			e.Error = ev.ToolErr.Error()
		}
		if ev.ToolDetail != "" {
			e.Detail = ev.ToolDetail
		}
		if ev.ToolName == "grep" || ev.ToolName == "glob" {
			e.Count = ev.ToolCount
		}
		s.writeEvent(e)
	case agent.EventToolBackgrounded:
		if s.backgroundOrigins == nil {
			s.backgroundOrigins = map[string]eventOrigin{}
		}
		s.turnMu.Lock()
		origin := eventOrigin{s.turnID, s.turnRequestID, ev.StepID}
		s.turnMu.Unlock()
		s.backgroundOrigins[ev.InvocationID] = origin
		s.writeEvent(Event{Type: "tool_backgrounded", Tool: ev.ToolName, ToolCallID: ev.ToolCallID, InvocationID: ev.InvocationID, Args: parseToolArgs(ev.ToolArgs), Job: ev.JobID})
	case agent.EventBackgroundWait:
		s.writeEvent(Event{Type: "background_wait", Jobs: ev.Text})
	case agent.EventToolBackgroundDone:
		origin := s.backgroundOrigins[ev.InvocationID]
		delete(s.backgroundOrigins, ev.InvocationID)
		out, trunc := capOutput(ev.ToolOutput, maxToolOutputChars)
		e := Event{
			OriginTurnID: origin.turnID, OriginRequestID: origin.requestID, OriginStepID: origin.stepID,
			Type: "tool_background_done", Job: ev.JobID, ToolCallID: ev.ToolCallID, InvocationID: ev.InvocationID,
			Output: out, Truncated: trunc, Status: string(ev.ToolStatus), ExitCode: ev.ToolExitCode, OutputFile: ev.ToolOutputFile,
		}
		if ev.ToolErr != nil {
			e.Error = ev.ToolErr.Error()
		}
		s.writeEvent(e)
	case agent.EventApproval:
		// Ignored: ask() emits approval_request itself, with the id.
	case agent.EventApprovalReview:
		s.writeEvent(Event{Type: "approval_review", StepID: ev.StepID, SubtaskID: ev.SubtaskID, Tool: ev.ToolName, ToolCallID: ev.ToolCallID, InvocationID: ev.InvocationID, Decision: ev.Decision, Text: ev.Text})
	case agent.EventDone:
		s.turnOutcome = &turnOutcome{text: ev.Text, usage: ev.Usage, reason: ev.TerminalReason, outcome: ev.TaskOutcome}
	case agent.EventError:
		// The text survives an error-ended turn: on a step cap it is the grace
		// summary, otherwise the model's last message.
		s.turnOutcome = &turnOutcome{text: ev.Text, err: ev.Err, reason: ev.TerminalReason, outcome: ev.TaskOutcome}
	case agent.EventStopBlocked:
		s.writeEvent(Event{Type: "stop_blocked", Text: ev.Text})
	case agent.EventStepRetry:
		s.writeEvent(Event{Type: "step_retry", Text: ev.Text})
	case agent.EventStepDiscard:
		s.writeEvent(Event{Type: "step_discard", Text: ev.Text})
	}
}

// runTurn runs one task and ends it with exactly one agent_settled event,
// whatever happened: done, error, or aborted.
func (s *Server) runTurn(req Request) {
	s.setStreaming(true)
	s.turnUsage = llm.Usage{}
	s.turnOutcome = nil
	s.turnMu.Lock()
	s.turnAborted = false
	s.turnID = req.TurnID
	if s.turnID == "" {
		s.turnID = rand.Text()
	}
	s.turnRequestID = req.ID
	s.stepID = ""
	s.publishMetaLocked()
	ctx, cancel := context.WithCancel(context.Background())
	s.turnCtx = ctx
	s.turnCancel = cancel
	s.workMu.Lock()
	if s.isDone() {
		cancel()
	} else {
		s.steeringTurn = s.turnID
	}
	s.workMu.Unlock()
	s.turnMu.Unlock()

	s.writeEvent(Event{Type: "turn_started", Text: truncateRunes(req.Message, 200)})
	s.runner.Handle(ctx, req.Message)

	s.turnMu.Lock()
	s.closeSteering()
	s.turnCancel = nil
	s.turnCtx = nil
	aborted := s.turnAborted
	s.turnMu.Unlock()
	cancel()

	usage := s.turnUsage
	var text string
	var err error
	reason := agent.TerminalReason("")
	outcome := agent.TaskOutcome("")
	if out := s.turnOutcome; out != nil {
		text = out.text
		reason = out.reason
		outcome = out.outcome
		if out.err == nil {
			usage = out.usage
		}
	}
	if s.runner.LastErr != nil {
		err = s.runner.LastErr
	}
	if aborted {
		err = nil
		reason = agent.TerminalAbort
		outcome = agent.OutcomeAborted
	} else if reason == "" {
		if err != nil {
			reason = agent.TerminalError
		} else {
			reason = agent.TerminalEndTurn
		}
	}
	if outcome == "" {
		outcome = agent.TaskOutcomeForReason(reason)
	}
	s.setStreaming(false)
	s.refreshState()

	s.mu.Lock()
	st := s.state
	s.mu.Unlock()
	settled := Event{
		Type: "agent_settled", Text: text, Usage: usageJSON(usage),
		SessionUsage: usageJSON(st.sessionUsage), RunUsage: usageJSON(st.runUsage),
		Aborted: aborted, Reason: string(reason), Outcome: string(outcome), ToolMode: st.toolMode,
	}
	if err != nil {
		settled.Error = err.Error()
	}
	// Emit agent_settled BEFORE clearing turn metadata and marking promptRunning=false
	// so a newly arriving prompt cannot observe disposition="started" ahead of agent_settled.
	s.writeEvent(settled)
	s.turnMu.Lock()
	s.turnID = ""
	s.turnRequestID = ""
	s.stepID = ""
	s.publishMetaLocked()
	s.turnMu.Unlock()
	s.finishPrompt()
}

// doControl runs one control request on the agent goroutine.
func (s *Server) doControl(req Request) {
	s.turnMu.Lock()
	s.turnID = rand.Text()
	s.turnRequestID = req.ID
	s.stepID = ""
	s.publishMetaLocked()
	s.turnAborted = false
	ctx, cancel := context.WithCancel(context.Background())
	s.turnCtx, s.turnCancel = ctx, cancel
	if s.isDone() {
		cancel()
	}
	s.turnMu.Unlock()
	defer func() {
		cancel()
		s.turnMu.Lock()
		s.turnID, s.turnRequestID, s.stepID = "", "", ""
		s.turnCtx, s.turnCancel = nil, nil
		s.publishMetaLocked()
		s.turnMu.Unlock()
	}()
	data, refresh, err := s.execControl(ctx, req)
	if refresh {
		s.refreshState()
	}
	s.respond(req, data, err)
	if req.Type == "quit" && err == nil {
		s.shutdown()
	}
}

// handleAbort cancels the running turn (if any) and fails pending dialogs.
func (s *Server) handleAbort(req Request) {
	var execRef *tools.Executor
	if s.app != nil && s.app.Cfg != nil {
		execRef = s.app.Cfg.Exec
	}
	s.turnMu.Lock()
	cancel := s.turnCancel
	if cancel != nil {
		s.turnAborted = true
		s.closeSteering()
		cancel()
	}
	s.failAllDialogs(errAborted)
	var stopJobs func()
	if execRef != nil {
		// Advance the abort generation and snapshot currently active jobs while
		// holding turnMu so a queued turn starting immediately after Unlock cannot
		// have its newly registered background work cancelled.
		stopJobs = execRef.PrepareSessionCancel()
	}
	// Keep the next queued runTurn from registering new waiters until every
	// waiter owned by the cancelled turn has been detached.
	s.turnMu.Unlock()
	if stopJobs != nil {
		stopJobs()
	}
	s.respond(req, abortResponse{Aborted: cancel != nil}, nil)
}

// handleClearQueue drops queued prompts at once, from the reader goroutine.
func (s *Server) handleClearQueue(req Request) {
	s.workMu.Lock()
	cleared := s.work.deleteAllPrompts()
	s.steeringQueue = nil
	s.workMu.Unlock()
	s.respond(req, clearQueueResponse{Cleared: cleared}, nil)
}

func usageJSON(u llm.Usage) *UsageJSON {
	return &UsageJSON{
		Prompt: u.PromptTokens, Cached: u.CachedTokens,
		Completion: u.CompletionTokens, Total: u.TotalTokens,
		Reasoning: u.ReasoningTokens, CacheUsageReported: u.CacheUsageReported,
		CacheUsageSource:          u.CacheUsageSource,
		CacheReportedPromptTokens: u.CacheReportedPromptTokens,
	}
}

func truncateRunes(s string, n int) string {
	if n <= 0 {
		return ""
	}
	if len(s) <= n {
		return s
	}
	count := 0
	cut := 0
	for i := 0; i < len(s); {
		if count == n-1 {
			cut = i
		}
		_, size := utf8.DecodeRuneInString(s[i:])
		i += size
		count++
		if count > n {
			return s[:cut] + "…"
		}
	}
	return s
}
