package agent

import (
	"errors"
	"strings"
	"time"

	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/textutil"
)

const (
	subtaskSteerQueueSize = 16
	maxSteerBacklogBytes  = 256 * 1024
	// agentMessageKind marks a message written by another agent. It is never
	// treated as something the user said.
	agentMessageKind = SubtaskMessageKind
)

// steerMessage is a follow-up for a running child. User records who wrote it:
// only the user's own messages may inform automatic approvals.
type steerMessage struct {
	Text string
	User bool `json:",omitempty"`
}

// SteerSubtask queues a follow-up message from the user for a running
// investigation without cancelling its current step. A true result means the
// message is delivered, or listed as undelivered in the child's result. It
// returns false if the subtask is unknown or finishing, the message is empty,
// or too many messages are still waiting.
func (c *Config) SteerSubtask(id, text string) bool {
	return c.activeSubtasks.steer(id, text, true)
}

// steerFromAgent queues a follow-up written by a model.
func (c *Config) steerFromAgent(id, text string) bool {
	return c.activeSubtasks.steer(id, text, false)
}

func (s *activeSubtasks) steer(id, text string, user bool) bool {
	text = strings.TrimSpace(text)
	if text == "" {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	child := s.byID[id]
	if child == nil || child.cancel == nil || child.ctx.Err() != nil || child.steerCh == nil || child.steerClosed {
		return false
	}
	size := len(text)
	for _, m := range child.unacked {
		size += len(m.Text)
	}
	if len(child.unacked) >= subtaskSteerQueueSize || size > maxSteerBacklogBytes {
		return false
	}
	msg := steerMessage{Text: text, User: user}
	select {
	case child.steerCh <- msg:
		child.unacked = append(child.unacked, msg)
		child.lastActivity.Store(time.Now().UnixNano())
		return true
	default:
		return false
	}
}

func (s *activeSubtasks) steerChannel(id string) <-chan steerMessage {
	s.mu.Lock()
	defer s.mu.Unlock()
	if child := s.byID[id]; child != nil {
		return child.steerCh
	}
	return nil
}

// ackSteers drops the n oldest messages the child has saved.
func (s *activeSubtasks) ackSteers(id string, n int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if child := s.byID[id]; child != nil && n > 0 {
		child.unacked = child.unacked[min(n, len(child.unacked)):]
	}
}

// closeSteers answers a child that is about to finish. Messages not yet
// forwarded are returned to it. Intake closes only when nothing is outstanding.
func (s *activeSubtasks) closeSteers(id string) (pending []steerMessage, closed bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	child := s.byID[id]
	if child == nil {
		return nil, true
	}
	for {
		select {
		case m := <-child.steerCh:
			pending = append(pending, m)
		default:
			child.steerClosed = len(pending) == 0 && len(child.unacked) == 0
			return pending, child.steerClosed
		}
	}
}

// undelivered closes intake and returns the messages the child never saved.
func (s *activeSubtasks) undelivered(id string) []steerMessage {
	s.mu.Lock()
	defer s.mu.Unlock()
	child := s.byID[id]
	if child == nil {
		return nil
	}
	child.steerClosed = true
	left := child.unacked
	child.unacked = nil
	return left
}

// appendUndelivered lists undelivered messages after the child's report,
// keeping the report's first line and the result cap.
func appendUndelivered(result string, left []steerMessage) (string, bool) {
	if len(left) == 0 {
		return result, false
	}
	var b strings.Builder
	b.WriteString("\n\n[not delivered to the subtask before it ended]")
	for _, m := range left {
		b.WriteString("\n- " + textutil.Prefix(m.Text, 200))
	}
	note := textutil.Prefix(b.String(), session.MaxSubtaskResultBytes/2)
	head := textutil.Prefix(result, session.MaxSubtaskResultBytes-len(note))
	return head + note, len(head) < len(result) || len(note) < b.Len()
}

// receiveSteering appends queued follow-ups at a step or tool boundary. Calls
// still waiting in the batch are rejected so the model can reconsider them.
func (t *taskRun) receiveSteering(finishing bool, remainingCalls []llm.ToolCall, startedInvocation ...string) bool {
	if t.c.ReceiveSteering == nil || t.ctx.Err() != nil {
		return false
	}
	received := false
	t.c.ReceiveSteering(finishing, func(text string) bool {
		if t.ctx.Err() != nil {
			return false
		}
		kind, reason := "steering", "the user updated the task before these calls ran"
		if t.c.relayedSteer {
			kind, reason = agentMessageKind, "a new message arrived before these calls ran"
		}
		if len(remainingCalls) > 0 {
			results := t.c.rejectSkippedTools(remainingCalls, errors.New(reason), startedInvocation...)
			t.msgs = append(t.msgs, results...)
			remainingCalls = nil
		}
		msg := llm.Message{Role: "user", Kind: kind, Content: text}
		t.c.persist(msg)
		if t.c.persistErr != nil {
			return false
		}
		t.msgs = append(t.msgs, msg)
		if kind == "steering" {
			t.reviewIntent.Updates = append(t.reviewIntent.Updates, text)
		}
		received = true
		return true
	})
	return received
}
