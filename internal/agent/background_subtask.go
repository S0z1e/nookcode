package agent

import (
	"cmp"
	"context"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

// The two background slots are independent of the existing foreground call.
const (
	maxBackgroundSubtasks = 2
)

type SubtaskStatus struct {
	InvocationID   string    `json:"invocation_id"`
	ToolCallID     string    `json:"tool_call_id"`
	Transcript     string    `json:"transcript"`
	Background     bool      `json:"background"`
	Status         string    `json:"status"`
	LastActivityAt time.Time `json:"last_activity_at,omitzero"`
}

type liveSubtask struct {
	SubtaskStatus
	ctx          context.Context
	cancel       context.CancelFunc
	steerCh      chan steerMessage
	unacked      []steerMessage // sent but not yet saved by the child
	steerClosed  bool
	lastActivity atomic.Int64
}

type activeSubtasks struct {
	mu   sync.Mutex
	byID map[string]*liveSubtask
}

func (s *activeSubtasks) start(parent context.Context, status SubtaskStatus, deadline time.Time) context.Context {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.byID == nil {
		s.byID = make(map[string]*liveSubtask)
	}
	var ctx context.Context
	var cancel context.CancelFunc
	if deadline.IsZero() {
		ctx, cancel = context.WithCancel(parent)
	} else {
		ctx, cancel = context.WithDeadline(parent, deadline)
	}
	status.Status = "running"
	child := &liveSubtask{
		SubtaskStatus: status,
		ctx:           ctx,
		cancel:        cancel,
		steerCh:       make(chan steerMessage, subtaskSteerQueueSize),
	}
	child.lastActivity.Store(time.Now().UnixNano())
	s.byID[status.InvocationID] = child
	return ctx
}

func (s *activeSubtasks) touch(id string) {
	if id == "" {
		return
	}
	s.mu.Lock()
	child := s.byID[id]
	s.mu.Unlock()
	if child != nil {
		child.lastActivity.Store(time.Now().UnixNano())
	}
}

func (s *activeSubtasks) markBackground(id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	child := s.byID[id]
	if child == nil || child.cancel == nil || child.ctx.Err() != nil {
		return false
	}
	child.Background = true
	return true
}

// finish and CancelSubtask choose the winner of a cancellation/result race
// under the same lock. Keep the ID visible until its receipt is published.
func (s *activeSubtasks) finish(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	child := s.byID[id]
	if child == nil {
		return nil
	}
	err := child.ctx.Err()
	if child.cancel != nil {
		child.cancel()
		child.cancel = nil
	}
	child.Status = "settling"
	return err
}

// runningTranscript reports whether a live child writes the subtask
// transcript named by ref (a subtask ID or transcript path).
func (s *activeSubtasks) runningTranscript(ref string) bool {
	name := strings.TrimSuffix(filepath.Base(ref), ".jsonl")
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, child := range s.byID {
		if strings.TrimSuffix(filepath.Base(child.Transcript), ".jsonl") == name {
			return true
		}
	}
	return false
}

func (s *activeSubtasks) remove(id string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.byID, id)
}

// CancelSubtask affects only the named investigation. A settled ID cannot
// cancel another child, even if the provider reuses its tool-call ID.
func (c *Config) CancelSubtask(id string) bool {
	s := &c.activeSubtasks
	s.mu.Lock()
	defer s.mu.Unlock()
	child := s.byID[id]
	if child == nil || child.cancel == nil || child.ctx.Err() != nil {
		return false
	}
	child.Status = "cancelling"
	child.cancel()
	return true
}

func (c *Config) Subtasks() []SubtaskStatus {
	s := &c.activeSubtasks
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]SubtaskStatus, 0, len(s.byID))
	for _, child := range s.byID {
		st := child.SubtaskStatus
		if ns := child.lastActivity.Load(); ns > 0 {
			st.LastActivityAt = time.Unix(0, ns).UTC()
		}
		out = append(out, st)
	}
	slices.SortFunc(out, func(a, b SubtaskStatus) int { return cmp.Compare(a.InvocationID, b.InvocationID) })
	return out
}

type subtaskCompletion struct {
	finalized bool
	callID    string
	report    session.SubtaskResult
	usage     llm.Usage
	err       error // parent storage/accounting failure
}

type backgroundSubtasks struct {
	// Only child workers send here. The parent alone owns pending, usage,
	// its conversation, and the order of receipts relative to checkpoints.
	done    chan subtaskCompletion
	pending int
	usage   llm.Usage
}

func (c *Config) backgroundPending() int {
	if c.background == nil {
		return 0
	}
	return c.background.pending
}

func (c *Config) backgroundLimit() int {
	if c != nil && c.MaxBackgroundSubtasks > 0 {
		return c.MaxBackgroundSubtasks
	}
	return maxBackgroundSubtasks
}

func (c *Config) startBackground(d *delegation) {
	if c.background == nil {
		c.background = &backgroundSubtasks{done: make(chan subtaskCompletion, c.backgroundLimit())}
	}
	b := c.background
	b.pending++
	d.start(true)
	go func() { b.done <- d.run() }()
}

var foregroundSteerPoll = 250 * time.Millisecond

// waitForeground waits for a foreground child. A queued user follow-up or a
// member's message moves the child to the background, if a slot is free, so the
// parent can act on it.
func (c *Config) waitForeground(ctx context.Context, d *delegation) (subtaskCompletion, bool) {
	doneCh := make(chan subtaskCompletion, 1)
	go func() { doneCh <- d.run() }()
	var poll <-chan time.Time
	if c.HasPendingSteering != nil {
		tick := time.NewTicker(foregroundSteerPoll)
		defer tick.Stop()
		poll = tick.C
	}
	messages := c.childMsgs.readyCh()
	if c.childMsgs.pending() {
		if c.promoteRunningSubtask(d, doneCh, "a message from a subtask") {
			return subtaskCompletion{}, true
		}
	}
	for {
		reason := "pending steering"
		select {
		case done := <-doneCh:
			return done, false
		case <-poll:
			if !c.HasPendingSteering() {
				continue
			}
		case <-messages:
			if !c.childMsgs.pending() {
				continue
			}
			reason = "a message from a subtask"
		}
		if ctx.Err() != nil {
			continue
		}
		// Prefer settling directly if the child already finished.
		select {
		case done := <-doneCh:
			return done, false
		default:
		}
		if c.promoteRunningSubtask(d, doneCh, reason) {
			return subtaskCompletion{}, true
		}
	}
}

// promoteRunningSubtask transfers an already-running foreground delegation to
// the background lane so the parent turn can handle pending steering without
// cancelling or blocking behind it. Returns false when the background slots
// are full or the child is already finishing/cancelled.
func (c *Config) promoteRunningSubtask(d *delegation, doneCh <-chan subtaskCompletion, reason string) bool {
	limit := c.backgroundLimit()
	if c.backgroundPending() >= limit {
		return false
	}
	if !c.activeSubtasks.markBackground(d.inv.ID) {
		return false
	}
	if d.posts != nil {
		lane := c.providerRelays.slots(true, limit)
		d.nextPosts.Store(&lane)
	}
	if c.background == nil {
		c.background = &backgroundSubtasks{done: make(chan subtaskCompletion, limit)}
	}
	b := c.background
	b.pending++
	go func() { b.done <- <-doneCh }()
	c.emit(Event{
		Kind:        EventNotice,
		NoticeLevel: "info",
		Text:        "Foreground subtask " + d.inv.ID + " promoted to background to handle " + reason + ".",
	})
	return true
}

func (c *Config) deliverSubtask(msgs []llm.Message, done subtaskCompletion) []llm.Message {
	b := c.background
	b.pending--
	c.addObservedUsage(&b.usage, done.usage)
	defer c.activeSubtasks.remove(done.report.InvocationID)
	if !done.finalized {
		c.noteStorageErr(done.err)
		return msgs
	}
	done.report.TeamHint = c.teamWaitingHint(done.report.InvocationID)
	m := done.report.BackgroundDelivery()
	if c.persist(m) {
		c.emit(Event{Kind: EventSubtaskDone, Text: done.report.Status, ToolName: tools.DelegateTool, ToolCallID: done.callID,
			InvocationID: done.report.InvocationID, ToolOutput: m.Content, ToolOutputFile: done.report.Transcript,
			ToolTruncated: done.report.Truncated, Background: true})
		msgs = append(msgs, m)
	}
	c.notePersistErr(done.err)
	return msgs
}

func (c *Config) collectBackgroundSubtasks(msgs []llm.Message) []llm.Message {
	for c.background != nil && c.background.pending > 0 {
		select {
		case done := <-c.background.done:
			msgs = c.deliverSubtask(msgs, done)
		default:
			return msgs
		}
	}
	return msgs
}

// Every exit from the turn joins the workers before its budget, session or
// callbacks can be reused. A normal final answer first waits for findings in
// the model loop. On abort, failure or a step cap, cancel the remaining work.
func (c *Config) settleBackgroundSubtasks(msgs []llm.Message) []llm.Message {
	if c.background == nil || c.background.pending == 0 {
		return msgs
	}
	for _, child := range c.Subtasks() {
		if child.Background {
			c.CancelSubtask(child.InvocationID)
		}
	}
	for c.background.pending > 0 {
		msgs = c.deliverSubtask(msgs, <-c.background.done)
	}
	return msgs
}
