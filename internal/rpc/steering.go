package rpc

import (
	"crypto/rand"
	"errors"
	"fmt"
	"slices"
	"strings"
)

type workKind int

const (
	workPrompt workKind = iota
	workControl
)

type workItem struct {
	kind workKind
	req  Request
}

// workRing is a fixed-capacity FIFO ring buffer of workItem so takeWork
// pops in O(1) without shifting the remaining queue elements.
type workRing struct {
	buf   [maxQueue]workItem
	head  int
	count int
}

func (q *workRing) len() int { return q.count }

func (q *workRing) push(item workItem) bool {
	if q.count == maxQueue {
		return false
	}
	q.buf[(q.head+q.count)%maxQueue] = item
	q.count++
	return true
}

func (q *workRing) pop() (workItem, bool) {
	if q.count == 0 {
		return workItem{}, false
	}
	item := q.buf[q.head]
	q.buf[q.head] = workItem{}
	q.head = (q.head + 1) % maxQueue
	q.count--
	return item, true
}

func (q *workRing) clear() {
	for i := range q.count {
		q.buf[(q.head+i)%maxQueue] = workItem{}
	}
	q.head = 0
	q.count = 0
}

func (q *workRing) containsPrompt(turnID string) bool {
	_, ok := q.findPrompt(turnID)
	return ok
}

func (q *workRing) findPrompt(turnID string) (Request, bool) {
	for i := range q.count {
		item := q.buf[(q.head+i)%maxQueue]
		if item.kind == workPrompt && item.req.TurnID == turnID {
			return item.req, true
		}
	}
	return Request{}, false
}

func (q *workRing) deletePrompt(turnID string) bool {
	return q.deleteWhere(func(item workItem) bool {
		return item.kind == workPrompt && item.req.TurnID == turnID
	}) > 0
}

func (q *workRing) deleteAllPrompts() int {
	return q.deleteWhere(func(item workItem) bool { return item.kind == workPrompt })
}

func (q *workRing) deleteWhere(drop func(workItem) bool) int {
	removed := 0
	kept := 0
	for i := range q.count {
		item := q.buf[(q.head+i)%maxQueue]
		if drop(item) {
			removed++
			continue
		}
		if kept != i {
			q.buf[(q.head+kept)%maxQueue] = item
		}
		kept++
	}
	for i := kept; i < q.count; i++ {
		q.buf[(q.head+i)%maxQueue] = workItem{}
	}
	q.count = kept
	if q.count == 0 {
		q.head = 0
	}
	return removed
}

func (q *workRing) items() []workItem {
	out := make([]workItem, q.count)
	for i := range q.count {
		out[i] = q.buf[(q.head+i)%maxQueue]
	}
	return out
}

func (s *Server) handleSteerPrompt(req Request) {
	// Support single-step inline steering ({"type":"steer_prompt","message":"..."})
	// to avoid the two-step prompt -> takeWork() -> steer_prompt race window.
	if req.TurnID == "" && strings.TrimSpace(req.Message) != "" {
		accepted := make(chan struct{})
		req.accepted = accepted
		defer close(accepted)
		turnID, activeTurnID, disposition, err := s.scheduleInlineSteering(req)
		if err != nil {
			s.respond(req, nil, err)
			return
		}
		s.respond(req, steerPromptResponse{
			TurnID:       turnID,
			ActiveTurnID: activeTurnID,
			Disposition:  disposition,
		}, nil)
		return
	}
	if req.TurnID == "" || req.ActiveTurnID == "" {
		s.respond(req, nil, errors.New("steer_prompt needs turn_id and active_turn_id (or message)"))
		return
	}
	if err := s.scheduleSteering(req.TurnID, req.ActiveTurnID); err != nil {
		s.respond(req, nil, err)
		return
	}
	s.respond(req, steerPromptResponse{TurnID: req.TurnID, ActiveTurnID: req.ActiveTurnID}, nil)
}

func (s *Server) scheduleInlineSteering(req Request) (turnID, activeTurnID, disposition string, err error) {
	msg := strings.TrimSpace(req.Message)
	s.workMu.Lock()
	defer s.workMu.Unlock()
	if s.closed {
		return "", "", "", errShutdown
	}
	if s.work.len() == maxQueue {
		return "", "", "", errors.New("prompt queue is full")
	}
	turnID = rand.Text()
	itemReq := Request{ID: req.ID, Type: "prompt", Message: msg, TurnID: turnID, accepted: req.accepted}
	s.work.push(workItem{kind: workPrompt, req: itemReq})
	if s.steeringTurn != "" && (req.ActiveTurnID == "" || s.steeringTurn == req.ActiveTurnID) {
		active := s.steeringTurn
		s.steeringQueue = append(s.steeringQueue, turnID)
		s.workReady.Signal()
		return turnID, active, "steered", nil
	}
	s.workReady.Signal()
	return turnID, req.ActiveTurnID, "queued", nil
}

func (s *Server) scheduleSteering(queued, active string) error {
	s.workMu.Lock()
	defer s.workMu.Unlock()
	if s.steeringTurn != active {
		return fmt.Errorf("turn %q is no longer accepting steering", active)
	}
	if !s.work.containsPrompt(queued) {
		return fmt.Errorf("turn %q is not queued", queued)
	}
	if s.steeringClaim != queued && !slices.Contains(s.steeringQueue, queued) {
		s.steeringQueue = append(s.steeringQueue, queued)
	}
	return nil
}

// receiveSteering is called by the agent goroutine. Keep each prompt's place
// in the queue until its message is saved, so a turn that ends early or a
// failed save leaves the remaining prompts available for standalone turns.
func (s *Server) receiveSteering(finishing bool, deliver func(string) bool) {
	for range maxQueue {
		s.workMu.Lock()
		if len(s.steeringQueue) == 0 {
			if finishing {
				s.steeringTurn = ""
			}
			s.workMu.Unlock()
			return
		}
		turnID := s.steeringQueue[0]
		s.steeringQueue = s.steeringQueue[1:]
		req, ok := s.work.findPrompt(turnID)
		if !ok {
			s.workMu.Unlock()
			continue
		}
		s.steeringClaim = turnID
		s.workMu.Unlock()
		if req.accepted != nil {
			<-req.accepted
		}

		saved := deliver(req.Message)
		s.workMu.Lock()
		if saved {
			s.work.deletePrompt(turnID)
		} else if finishing {
			s.steeringTurn = ""
		}
		s.steeringClaim = ""
		s.workMu.Unlock()
		if !saved {
			return
		}
		s.writeEvent(Event{Type: "prompt_steered", OriginTurnID: turnID, OriginRequestID: req.ID})
		finishing = false
	}
}

func (s *Server) closeSteering() {
	s.workMu.Lock()
	s.steeringTurn = ""
	s.steeringQueue = nil
	s.workMu.Unlock()
}
