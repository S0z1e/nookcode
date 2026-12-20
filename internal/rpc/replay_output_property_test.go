package rpc

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math/rand"
	"strings"
	"testing"
	"time"
)

// TestPropertyProtocolOutputBudgetReserveAndFIFO verifies:
//   - pending bytes NEVER exceed maxOutputBytes (16 MiB).
//   - normal delta traffic NEVER exhausts the critical reserve.
//   - delivered wire frames exit in strict FIFO order.
func TestPropertyProtocolOutputBudgetReserveAndFIFO(t *testing.T) {
	var out bytes.Buffer
	po := newProtocolOutput(&out, nil)
	rng := rand.New(rand.NewSource(505))

	var sentOrder []int
	for i := 1; i <= 500; i++ {
		critical := rng.Intn(4) == 0
		payload := []byte(fmt.Sprintf("%d\n", i))
		var ok bool
		if critical {
			ok = po.enqueueCritical(payload)
		} else {
			ok = po.enqueueNormal(payload)
		}
		if ok {
			sentOrder = append(sentOrder, i)
		}
		if pb := po.pendingBytes(); pb > maxOutputBytes {
			t.Fatalf("pending bytes %d exceeded cap %d", pb, maxOutputBytes)
		}
	}
	po.finish()

	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != len(sentOrder) {
		t.Fatalf("delivered %d frames, want %d", len(lines), len(sentOrder))
	}
	for i, want := range sentOrder {
		if lines[i] != fmt.Sprintf("%d", want) {
			t.Fatalf("FIFO violation at index %d: got %q want %d", i, lines[i], want)
		}
	}
}

// TestPropertyOutputWireMonotonicityAndGapOrder verifies:
//  1. Delivered wire frames have strictly contiguous sequence numbers 1..K (zero skips).
//  2. output_gap NEVER lags a subsequent delta (even when the queue recovers between deltas).
//  3. JSON escape expansion (<>&"\n) never causes a silent drop without output_gap or a sequence gap.
//  4. Byte conservation: deliveredDeltaBytes + outputGapBytes == totalDeltaBytes when usable.
//  5. Oversized Response (> maxOutputFrameBytes) degrades cleanly to a compact error Response.
//  6. Critical reserve saturation fails-fast (disconnects) instead of silently dropping with sequence gaps.
func TestPropertyOutputWireMonotonicityAndGapOrder(t *testing.T) {
	t.Run("randomized_backpressure_gap_order_and_conservation", func(t *testing.T) {
		w := newSlowCaptureWriter()
		s := &Server{
			out:          w,
			output:       newProtocolOutput(w, nil),
			connectionID: "conn-prop",
		}
		rng := rand.New(rand.NewSource(9001))
		specials := []string{
			`<tag attr="val">&amp;</tag>\n`,
			strings.Repeat(`<>&"`, 4096),
			"plain ascii token ",
			"多字节中文与<script>&\"quoted\"\n",
		}

		var totalDeltaBytes int
		// Pause writer to build backpressure and force delta drops.
		w.pause()
		// Emit enough ordinary deltas to fill the ordinary queue and trigger drops.
		bigChunk := strings.Repeat(`<>&"`, 16*1024) // 64 KiB raw -> ~384 KiB escaped!
		for i := 0; i < 60; i++ {
			totalDeltaBytes += len(bigChunk)
			s.writeEvent(Event{Type: "text_delta", Text: bigChunk})
		}
		// Unblock and drain so queue recovers while s.gap is non-nil!
		w.unblock()
		deadline := time.Now().Add(5 * time.Second)
		for s.output.pendingBytes() > 0 && time.Now().Before(deadline) {
			time.Sleep(time.Millisecond)
		}

		// Now emit a streaming delta right after queue recovery: output_gap MUST precede it!
		postGapDelta := "after-recovery-<>&\"\n"
		totalDeltaBytes += len(postGapDelta)
		s.writeEvent(Event{Type: "text_delta", Text: postGapDelta})

		// Interleave random deltas, critical events, and pauses/unblocks.
		for step := 0; step < 80; step++ {
			switch rng.Intn(4) {
			case 0, 1:
				txt := specials[rng.Intn(len(specials))]
				evType := "text_delta"
				if rng.Intn(2) == 0 {
					evType = "thinking_delta"
				}
				totalDeltaBytes += len(txt)
				s.writeEvent(Event{Type: evType, Text: txt})
			case 2:
				s.writeEvent(Event{Type: "tool_end", Tool: "read", Output: "ok"})
			case 3:
				s.respond(Request{ID: fmt.Sprintf("r-%d", step)}, okResponse{OK: true}, nil)
			}
		}

		// Shutdown flush order: flushDeltaLocked BEFORE commitGapLocked.
		s.writeMu.Lock()
		s.flushDeltaLocked()
		if s.gap != nil {
			s.commitGapLocked()
		}
		s.writeMu.Unlock()
		if err := s.output.finish(); err != nil {
			t.Fatalf("output finish error: %v", err)
		}

		frames := w.frames()
		var (
			wantSeq          uint64 = 1
			deliveredDelta   int
			gapBytes         int
			sawGap           bool
			postGapDeltaSeen bool
		)
		for i, raw := range frames {
			var rec map[string]any
			if err := json.Unmarshal(raw, &rec); err != nil {
				t.Fatalf("frame %d invalid JSON: %v", i, err)
			}
			seq := uint64(rec["sequence"].(float64))
			if seq != wantSeq {
				t.Fatalf("frame %d sequence gap: got %d, want %d (frame=%s)", i, seq, wantSeq, raw)
			}
			wantSeq++
			typ, _ := rec["type"].(string)
			switch typ {
			case "output_gap":
				sawGap = true
				if postGapDeltaSeen {
					t.Fatalf("output_gap at seq %d lagged behind post-recovery delta!", seq)
				}
				gapBytes += int(rec["count"].(float64))
			case "text_delta", "thinking_delta":
				txt, _ := rec["text"].(string)
				deliveredDelta += len(txt)
				if strings.Contains(txt, "after-recovery-") {
					postGapDeltaSeen = true
					if !sawGap {
						t.Fatalf("post-recovery delta at seq %d arrived BEFORE output_gap!", seq)
					}
				}
			}
		}
		if !sawGap {
			t.Fatal("expected at least one output_gap under backpressure")
		}
		if deliveredDelta+gapBytes != totalDeltaBytes {
			t.Fatalf("byte conservation violated: delivered(%d) + gap(%d) = %d != total(%d)",
				deliveredDelta, gapBytes, deliveredDelta+gapBytes, totalDeltaBytes)
		}
	})

	t.Run("oversized_response_degrades_to_compact_error_without_seq_gap", func(t *testing.T) {
		var buf bytes.Buffer
		s := &Server{
			out:          &buf,
			output:       newProtocolOutput(&buf, nil),
			connectionID: "conn-big",
		}
		s.writeEvent(Event{Type: "ready", Protocol: 1})
		huge := strings.Repeat("x", maxOutputFrameBytes+1024)
		s.respond(Request{ID: "huge-1"}, map[string]string{"blob": huge}, nil)
		s.writeEvent(Event{Type: "notice", Text: "after"})
		if err := s.output.finish(); err != nil {
			t.Fatalf("finish: %v", err)
		}
		lines := strings.Split(strings.TrimSpace(buf.String()), "\n")
		if len(lines) != 3 {
			t.Fatalf("got %d lines, want 3", len(lines))
		}
		for i, line := range lines {
			var rec map[string]any
			if err := json.Unmarshal([]byte(line), &rec); err != nil {
				t.Fatalf("line %d: %v", i, err)
			}
			if uint64(rec["sequence"].(float64)) != uint64(i+1) {
				t.Fatalf("line %d seq = %v, want %d", i, rec["sequence"], i+1)
			}
			if i == 1 {
				if rec["type"] != "error" || rec["id"] != "huge-1" || !strings.Contains(fmt.Sprint(rec["error"]), "output frame limit") {
					t.Fatalf("oversized response = %v, want compact frame-limit error", rec)
				}
			}
		}
	})

	t.Run("critical_reserve_saturation_fails_fast_with_no_sequence_skip", func(t *testing.T) {
		w := newBlockedProtocolWriter()
		s := &Server{
			out:          w,
			output:       newProtocolOutput(w, nil),
			connectionID: "conn-crit",
		}
		// Send first critical frame and wait until writer blocks inside Write.
		s.writeEvent(Event{Type: "notice", Text: "first"})
		<-w.started
		// Exhaust the 64-frame critical reserve plus one more frame.
		for i := 0; i < maxCriticalFrames+5; i++ {
			s.writeEvent(Event{Type: "notice", Text: fmt.Sprintf("crit-%d", i)})
		}
		if s.output.usable() {
			t.Fatal("critical reserve saturation silently dropped frames instead of failing output")
		}
		// Sequence must equal exact number of frames admitted (1 inflight + maxCriticalFrames queued).
		s.writeMu.Lock()
		gotSeq := s.sequence
		s.writeMu.Unlock()
		if gotSeq != uint64(1+maxCriticalFrames) {
			t.Fatalf("sequence = %d, want %d (no skipped sequence numbers)", gotSeq, 1+maxCriticalFrames)
		}
		_ = s.output.finish()
	})
}
