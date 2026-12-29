package agent

import (
	"nook/internal/llm"
	"nook/internal/session"
)

func (p *promptViewCache) invalidate() {
	p.valid = false
	p.srcLen = 0
	p.lastBoundarySrc = 0
	p.lastBoundaryView = 0
	p.hasAnchored = false
	p.hasSubtaskStart = false
	p.view = nil
}

func isRepairBoundary(m llm.Message) bool {
	return m.Role == "assistant" || (m.Role == "user" && session.IsTurnStart(m))
}

func (p *promptViewCache) rebuild(c *Config, msgs []llm.Message, guidanceEnabled bool) []llm.Message {
	p.hasAnchored = false
	p.hasSubtaskStart = false
	lastSrc := 0
	for i := range msgs {
		m := msgs[i]
		if m.Kind == "job" && m.Observation != nil && m.Observation.BeforeInvocationID != "" {
			p.hasAnchored = true
		}
		if m.Role == "__subtask_start__" {
			p.hasSubtaskStart = true
		}
		if isRepairBoundary(m) {
			lastSrc = i
		}
	}
	p.view = c.promptView(msgs)
	lastView := 0
	for i := len(p.view) - 1; i >= 0; i-- {
		if isRepairBoundary(p.view[i]) {
			lastView = i
			break
		}
	}
	p.srcLen = len(msgs)
	p.lastBoundarySrc = lastSrc
	p.lastBoundaryView = lastView
	p.guidanceEnabled = guidanceEnabled
	p.valid = true
	return p.view
}

func (p *promptViewCache) render(c *Config, msgs []llm.Message) []llm.Message {
	guidanceEnabled := c.Exec.GuidanceEnabled()
	if !p.valid || p.guidanceEnabled != guidanceEnabled || len(msgs) < p.srcLen || p.hasAnchored || p.hasSubtaskStart {
		return p.rebuild(c, msgs, guidanceEnabled)
	}
	if len(msgs) == p.srcLen {
		return p.view
	}
	if c.toolOutputPruningEnabled() {
		// Protection windows and the 8000-char batch threshold depend on the
		// whole history tail, so re-render from scratch whenever new messages
		// arrive. pruneDailyToolOutputs is deterministic on original content,
		// so already-replaced placeholders never get re-wrapped.
		return p.rebuild(c, msgs, guidanceEnabled)
	}
	added := msgs[p.srcLen:]
	for i := range added {
		m := &added[i]
		if (m.Kind == "job" && m.Observation != nil && m.Observation.BeforeInvocationID != "") || m.Role == "__subtask_start__" || m.Kind == "checkpoint" {
			return p.rebuild(c, msgs, guidanceEnabled)
		}
	}
	fromSrc := p.lastBoundarySrc
	fromView := p.lastBoundaryView
	if isRepairBoundary(added[0]) {
		fromSrc = p.srcLen
		fromView = len(p.view)
	}
	tail := c.promptView(msgs[fromSrc:])
	p.view = append(p.view[:fromView], tail...)
	for i := len(msgs) - 1; i >= fromSrc; i-- {
		if isRepairBoundary(msgs[i]) {
			p.lastBoundarySrc = i
			break
		}
	}
	for i := len(tail) - 1; i >= 0; i-- {
		if isRepairBoundary(tail[i]) {
			p.lastBoundaryView = fromView + i
			break
		}
	}
	p.srcLen = len(msgs)
	return p.view
}
