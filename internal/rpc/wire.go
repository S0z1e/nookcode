package rpc

import (
	"fmt"
	"os"
	"strconv"
	"time"
	"unicode/utf8"
)

type outputGap struct {
	dropped    int
	turn       string
	request    string
	step       string
	session    string
	connection string
}

func (s *Server) writeEvent(ev Event) {
	meta := s.meta.Load()
	if ev.Session == "" && meta != nil {
		ev.Session = meta.session
	}
	// Notices are asynchronous job/session diagnostics; never stamp them with
	// whichever turn/request/step happens to be active when they fire.
	if ev.Type != "ready" && ev.Type != "error" && ev.Type != "notice" && meta != nil {
		if ev.TurnID == "" {
			ev.TurnID = meta.turnID
		}
		if ev.RequestID == "" {
			ev.RequestID = meta.requestID
		}
		if ev.StepID == "" {
			ev.StepID = meta.stepID
		}
	}
	ev.ConnectionID = s.connectionID
	if ev.Type == "text_delta" || ev.Type == "thinking_delta" {
		if s.output != nil && !s.output.usable() {
			return
		}
		s.writeMu.Lock()
		if s.output != nil && s.output.isUnderPressure() {
			if s.shouldDropDeltaLocked(ev) {
				s.flushDeltaLocked()
				s.noteDeltaDropLocked(len(ev.Text), ev)
				s.writeMu.Unlock()
				return
			}
			s.coalesceDeltaLocked(ev)
			s.writeMu.Unlock()
			return
		}
		if s.deltaPending {
			s.flushDeltaLocked()
		}
		s.writeDeltaLocked(&ev)
		s.writeMu.Unlock()
		return
	}
	s.writeJSON(ev)
}

func (s *Server) coalesceDeltaLocked(ev Event) {
	if s.deltaPending && (s.deltaEvent.Type != ev.Type || s.deltaEvent.TurnID != ev.TurnID || s.deltaEvent.StepID != ev.StepID) {
		s.flushDeltaLocked()
	}
	if !s.deltaPending {
		s.deltaPending = true
		s.deltaEvent = ev
		s.deltaEvent.Text = ""
		s.deltaBuf.Reset()
	}
	s.deltaBuf.WriteString(ev.Text)
	if s.deltaBuf.Len() >= 32<<10 {
		s.flushDeltaLocked()
		return
	}
	if s.deltaTimer == nil {
		s.deltaTimer = time.AfterFunc(25*time.Millisecond, s.flushDelta)
	}
}

func (s *Server) flushDelta() {
	s.writeMu.Lock()
	s.flushDeltaLocked()
	s.writeMu.Unlock()
}

func (s *Server) flushDeltaLocked() {
	if s.deltaTimer != nil {
		s.deltaTimer.Stop()
		s.deltaTimer = nil
	}
	if !s.deltaPending {
		return
	}
	ev := s.deltaEvent
	ev.Text = s.deltaBuf.String()
	s.deltaBuf.Reset()
	s.deltaPending = false
	s.writeDeltaLocked(&ev)
}

// shouldDropDeltaLocked reports whether a delta must be omitted instead of
// queued. Disconnect mode does not drop: the enqueue applies that policy and
// fails the connection.
func (s *Server) shouldDropDeltaLocked(ev Event) bool {
	if !isStreamingDelta(ev) {
		return false
	}
	if s.output == nil || !s.output.usable() || s.output.disconnectOnSaturation() {
		return false
	}
	return !s.output.canAdmit(deltaWireSize(ev), false)
}

func deltaWireSize(ev Event) int {
	if len(ev.Text) > maxOutputFrameBytes {
		return maxOutputFrameBytes + 1
	}
	n := len(ev.Text)*6 + 512
	if n > maxOutputFrameBytes {
		return maxOutputFrameBytes + 1
	}
	return n
}

func (s *Server) noteDeltaDropLocked(n int, ev Event) {
	if n <= 0 {
		return
	}
	if s.gap == nil {
		s.gap = &outputGap{
			turn:       ev.TurnID,
			request:    ev.RequestID,
			step:       ev.StepID,
			session:    ev.Session,
			connection: ev.ConnectionID,
		}
	}
	s.gap.dropped += n
}

func (s *Server) respond(req Request, data any, err error) {
	resp := Response{ID: req.ID, Type: "response", Data: data}
	if err != nil {
		resp.Type = "error"
		resp.Error = err.Error()
		resp.Data = nil
	}
	s.writeJSON(resp)
}

// writeJSON serializes frames without holding the read-only state lock.
func (s *Server) writeJSON(v any) {
	s.writeMu.Lock()
	s.flushDeltaLocked()
	s.writeFrameLocked(v)
	s.writeMu.Unlock()
}

func isStreamingDelta(v any) bool {
	ev, ok := v.(Event)
	return ok && (ev.Type == "text_delta" || ev.Type == "thinking_delta")
}

func gapEvent(g outputGap) Event {
	return Event{
		Type:         "output_gap",
		Session:      g.session,
		ConnectionID: g.connection,
		TurnID:       g.turn,
		RequestID:    g.request,
		StepID:       g.step,
		Count:        g.dropped,
	}
}

func (s *Server) commitGapLocked() bool {
	if s.gap == nil {
		return true
	}
	g := *s.gap
	if !s.sendFrameLocked(gapEvent(g), true) {
		return false
	}
	s.gap = nil
	return true
}

func (s *Server) writeDeltaLocked(delta *Event) bool {
	if (s.gap != nil || (s.output != nil && (s.output.isUnderPressure() || deltaWireSize(*delta) > maxOutputFrameBytes))) && s.shouldDropDeltaLocked(*delta) {
		s.noteDeltaDropLocked(len(delta.Text), *delta)
		return false
	}
	if s.gap != nil && !s.commitGapLocked() {
		s.noteDeltaDropLocked(len(delta.Text), *delta)
		return false
	}
	nextSeq := s.sequence + 1
	line := encodeDeltaLine(delta, nextSeq)
	if s.output == nil {
		if s.out == nil {
			return false
		}
		if _, err := s.out.Write(line); err != nil {
			return false
		}
		s.sequence = nextSeq
		return true
	}
	if s.output.enqueueNormal(line) {
		s.sequence = nextSeq
		return true
	}
	if s.output.usable() && !s.output.disconnectOnSaturation() {
		s.noteDeltaDropLocked(len(delta.Text), *delta)
	}
	return false
}

// encodeDeltaLine serializes a streaming text_delta / thinking_delta Event into
// one LF-terminated JSON line with a single allocation, matching encoding/json
// HTML-safe escaping byte-for-byte without boxing or reflecting on Event.
func encodeDeltaLine(ev *Event, seq uint64) []byte {
	b := make([]byte, 0, len(ev.Text)+192)
	b = append(b, `{"sequence":`...)
	b = strconv.AppendUint(b, seq, 10)
	if ev.ConnectionID != "" {
		b = append(b, `,"connection_id":`...)
		b = appendJSONString(b, ev.ConnectionID)
	}
	if ev.TurnID != "" {
		b = append(b, `,"turn_id":`...)
		b = appendJSONString(b, ev.TurnID)
	}
	if ev.RequestID != "" {
		b = append(b, `,"request_id":`...)
		b = appendJSONString(b, ev.RequestID)
	}
	if ev.StepID != "" {
		b = append(b, `,"step_id":`...)
		b = appendJSONString(b, ev.StepID)
	}
	b = append(b, `,"type":`...)
	b = appendJSONString(b, ev.Type)
	if ev.Session != "" {
		b = append(b, `,"session":`...)
		b = appendJSONString(b, ev.Session)
	}
	if ev.Text != "" {
		b = append(b, `,"text":`...)
		b = appendJSONString(b, ev.Text)
	}
	return append(b, '}', '\n')
}

const hexDigits = "0123456789abcdef"

func appendJSONString(b []byte, s string) []byte {
	b = append(b, '"')
	start := 0
	for i := 0; i < len(s); {
		if c := s[i]; c < utf8.RuneSelf {
			if c >= 0x20 && c != '\\' && c != '"' && c != '<' && c != '>' && c != '&' {
				i++
				continue
			}
			b = append(b, s[start:i]...)
			switch c {
			case '\\', '"':
				b = append(b, '\\', c)
			case '\b':
				b = append(b, '\\', 'b')
			case '\f':
				b = append(b, '\\', 'f')
			case '\n':
				b = append(b, '\\', 'n')
			case '\r':
				b = append(b, '\\', 'r')
			case '\t':
				b = append(b, '\\', 't')
			default:
				b = append(b, '\\', 'u', '0', '0', hexDigits[c>>4], hexDigits[c&0xf])
			}
			i++
			start = i
			continue
		}
		r, size := utf8.DecodeRuneInString(s[i:])
		if r == utf8.RuneError && size == 1 {
			b = append(b, s[start:i]...)
			b = append(b, "\ufffd"...)
			i++
			start = i
			continue
		}
		if r == '\u2028' || r == '\u2029' {
			b = append(b, s[start:i]...)
			b = append(b, `\u202`...)
			b = append(b, hexDigits[r&0xf])
			i += size
			start = i
			continue
		}
		i += size
	}
	b = append(b, s[start:]...)
	return append(b, '"')
}

func (s *Server) writeFrameLocked(v any) bool {
	if delta, ok := v.(Event); ok && (delta.Type == "text_delta" || delta.Type == "thinking_delta") {
		return s.writeDeltaLocked(&delta)
	}
	if s.gap != nil && !s.commitGapLocked() {
		return false
	}
	return s.sendFrameLocked(v, true)
}

func (s *Server) sendFrameLocked(v any, critical bool) bool {
	nextSeq := s.sequence + 1
	switch x := v.(type) {
	case Event:
		x.Sequence = nextSeq
		v = x
	case Response:
		x.Sequence = nextSeq
		v = x
	}
	line, err := encodeLine(v)
	if err != nil {
		fmt.Fprintf(os.Stderr, "nookcode rpc encode error: %v\n", err)
		return false
	}
	if critical && s.output != nil && len(line) > maxOutputFrameBytes {
		if resp, ok := v.(Response); ok {
			compact := Response{
				ID:       resp.ID,
				Type:     "error",
				Sequence: nextSeq,
				Error:    "response exceeds the output frame limit",
			}
			line, err = encodeLine(compact)
			if err != nil {
				fmt.Fprintf(os.Stderr, "nookcode rpc encode error: %v\n", err)
				return false
			}
		}
	}
	if s.output == nil {
		if s.out == nil {
			return false
		}
		if _, err := s.out.Write(line); err != nil {
			return false
		}
		s.sequence = nextSeq
		return true
	}
	var accepted bool
	if critical {
		accepted = s.output.enqueueCritical(line)
		if !accepted && s.output.usable() {
			// Never silently drop a critical frame with a permanent sequence
			// skip: fail-fast so the client disconnects cleanly.
			s.output.fail(errOutputBackpressure)
		}
	} else {
		accepted = s.output.enqueueNormal(line)
	}
	if accepted {
		s.sequence = nextSeq
	}
	return accepted
}
