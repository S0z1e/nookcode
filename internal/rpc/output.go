package rpc

import (
	"errors"
	"fmt"
	"io"
	"sync"
	"sync/atomic"
	"time"
)

const maxOutputFrames = 1024
const maxOutputBytes = 16 << 20
const maxOutputFrameBytes = 8 << 20
const outputWriteTimeout = 5 * time.Second

// maxCriticalFrames and maxCriticalBytes are reserved for lifecycle events
// and for responses. Ordinary frames, including deltas, cannot take them, so
// a burst of text cannot block a tool_end or a replay error. The reserve is
// admission capacity only: every accepted frame still leaves in sequence order.
const maxCriticalFrames = 64
const maxCriticalBytes = 8 << 20

// defaultOutputPolicy keeps a slow but still-connected client attached.
// Deltas are coalesced or dropped, with an output_gap marker, before the
// connection fails. A real write error still detaches. Set
// NOOK_RPC_OUTPUT_POLICY=disconnect to fail the connection on sustained
// delta backpressure instead of dropping. Either way, detach does not cancel
// the active turn (see NOOK_RPC_DETACH_CANCEL).
const (
	outputPolicyDrop       = "drop"
	outputPolicyDisconnect = "disconnect"
)

var errOutputBackpressure = errors.New("rpc client is not consuming output")

// outputTimeoutOverride is a test hook read when an output is created, before
// its writer goroutine starts. Production leaves it nil.
var outputTimeoutOverride atomic.Value

// outputClass says which budget a frame draws from. Critical frames may use
// the reserve. Normal frames may not. The writer does not reorder by class.
type outputClass int

const (
	outputNormal outputClass = iota
	outputCritical
)

type outputFrame struct {
	data  []byte
	class outputClass
}

// protocolOutput owns the single writer. Producers never wait behind stdout.
// Frames share one queue and leave in the order they were accepted, which is
// the order their sequence numbers were assigned. Critical frames have
// reserved slots and reserved bytes inside that queue. While the connection
// is usable, a frame that does not fit is refused instead of closing stdout,
// so the caller can drop a delta and keep the turn running. A write error or
// write timeout still disconnects. A closable writer (stdio and pipes) is
// closed on that failure to interrupt an in-flight write. Custom io.Writers
// must make Close interrupt Write too.
type protocolOutput struct {
	mu             sync.Mutex
	writer         io.Writer
	queue          chan outputFrame
	wake           chan struct{}
	pending        int
	normalBytes    int
	criticalBytes  int
	normalFrames   int
	criticalFrames int
	inflight       int // 1 while a frame is inside Write
	inflightBytes  int
	inflightClass  outputClass
	closed         bool
	err            error
	failed         chan struct{}
	done           chan struct{}
	failOnce       sync.Once
	onFailure      func()
	timeout        time.Duration
	policy         string
	underPressure  atomic.Bool
	closedOrFailed atomic.Bool
}

func newProtocolOutput(w io.Writer, onFailure func()) *protocolOutput {
	return newProtocolOutputWithPolicy(w, onFailure, outputPolicyDrop)
}

func newProtocolOutputWithPolicy(w io.Writer, onFailure func(), policy string) *protocolOutput {
	if policy != outputPolicyDisconnect {
		policy = outputPolicyDrop
	}
	p := &protocolOutput{
		writer:    w,
		queue:     make(chan outputFrame, maxOutputFrames),
		wake:      make(chan struct{}, 1),
		failed:    make(chan struct{}),
		done:      make(chan struct{}),
		onFailure: onFailure,
		timeout:   outputWriteTimeout,
		policy:    policy,
	}
	if d := outputTimeoutOverride.Load(); d != nil {
		if timeout, ok := d.(time.Duration); ok && timeout > 0 {
			p.timeout = timeout
		}
	}
	go p.run()
	return p
}

func (p *protocolOutput) fail(err error) {
	p.failOnce.Do(func() {
		p.mu.Lock()
		p.err = err
		p.closedOrFailed.Store(true)
		close(p.failed)
		p.mu.Unlock()
		if p.onFailure != nil {
			p.onFailure()
		}
		if c, ok := p.writer.(io.Closer); ok {
			_ = c.Close()
		}
	})
}

func (p *protocolOutput) pendingBytes() int {
	if p == nil {
		return 0
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.pending
}

func (p *protocolOutput) failure() error {
	if p == nil {
		return nil
	}
	select {
	case <-p.failed:
	default:
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.err
}

// pressure reports how full the ordinary budget is, from 0 to 1. The
// critical reserve is not part of this signal, and a frame blocked inside
// Write still counts: the client has not consumed it.
func (p *protocolOutput) pressure() float64 {
	if p == nil {
		return 0
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.ordinaryPressureLocked()
}

func (p *protocolOutput) ordinaryPressureLocked() float64 {
	frames := p.normalFrames
	bytes := p.normalBytes
	if p.inflight > 0 && p.inflightClass == outputNormal {
		frames++
		bytes += p.inflightBytes
	}
	ordinaryFrames := maxOutputFrames - maxCriticalFrames
	ordinaryBytes := maxOutputBytes - maxCriticalBytes
	byFrames := float64(frames) / float64(ordinaryFrames)
	byBytes := float64(bytes) / float64(ordinaryBytes)
	if byBytes > byFrames {
		return byBytes
	}
	return byFrames
}

func (p *protocolOutput) isUnderPressure() bool {
	return p != nil && p.underPressure.Load()
}

func (p *protocolOutput) updatePressureAtomicLocked() {
	p.underPressure.Store(p.ordinaryPressureLocked() >= deltaCoalesceAt)
}

// usable reports whether a producer can still send a frame. After a write
// failure the connection is closed, but durable replay remains readable on
// the next process. Refusing one frame because the queue is full does not
// make the connection unusable.
func (p *protocolOutput) usable() bool {
	if p == nil {
		return true
	}
	return !p.closedOrFailed.Load()
}

// disconnectOnSaturation reports whether a frame that cannot be queued should
// fail the connection. The default policy leaves the connection up.
func (p *protocolOutput) disconnectOnSaturation() bool {
	return p != nil && p.policy == outputPolicyDisconnect
}

// canAdmit reports whether a frame of n bytes would be accepted on the
// chosen class without changing the queue.
func (p *protocolOutput) canAdmit(n int, critical bool) bool {
	if p == nil {
		return true
	}
	class := outputNormal
	if critical {
		class = outputCritical
	}
	// One lock acquisition. usable also takes p.mu, so calling it first and
	// then locking again can deadlock a caller that already holds a lock the
	// failure callback needs.
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.usableLocked() && p.fitsLocked(n, class, 0)
}

func (p *protocolOutput) usableLocked() bool {
	select {
	case <-p.failed:
		return false
	default:
	}
	return !p.closed && p.err == nil
}

// fitsLocked reports whether n bytes of class fit. extra is the number of
// frames already reserved by this admission but not yet on the queue, so a
// pair of frames cannot both pass a one-slot check. p.pending includes the
// frame currently inside Write until that write returns.
func (p *protocolOutput) fitsLocked(n int, class outputClass, extra int) bool {
	if p.closed || p.err != nil || n <= 0 || n > maxOutputFrameBytes || n > maxOutputBytes-p.pending {
		return false
	}
	if len(p.queue)+extra >= cap(p.queue) {
		return false
	}
	if class == outputCritical {
		// The reserve counts frames waiting in the queue. A critical frame
		// already inside Write keeps its bytes in pending, but not in the
		// reserve, so the next lifecycle frame can use those slots.
		return p.criticalFrames < maxCriticalFrames && p.criticalBytes+n <= maxCriticalBytes
	}
	ordinaryFrames := maxOutputFrames - maxCriticalFrames
	ordinaryBytes := maxOutputBytes - maxCriticalBytes
	frames := p.normalFrames
	bytes := p.normalBytes
	if p.inflight > 0 && p.inflightClass == outputNormal {
		frames++
		bytes += p.inflightBytes
	}
	return frames < ordinaryFrames && bytes+n <= ordinaryBytes
}

// enqueueCritical queues a lifecycle frame or a response. It may use the
// reserved slots and bytes. It returns false when the frame cannot be
// accepted. Refusing one does not fail the connection; the caller keeps the
// durable record and retries stdout.
func (p *protocolOutput) enqueueCritical(b []byte) bool {
	return p.enqueue(b, outputCritical)
}

// enqueueNormal queues an ordinary frame. A full ordinary budget refuses it
// without taking the critical reserve.
func (p *protocolOutput) enqueueNormal(b []byte) bool {
	return p.enqueue(b, outputNormal)
}

func (p *protocolOutput) enqueue(b []byte, class outputClass) bool {
	// Transfer buffer ownership directly; callers pass a freshly encoded line
	// and io.Writer.Write never mutates the slice.
	frame := outputFrame{data: b, class: class}
	p.mu.Lock()
	if !p.fitsLocked(len(frame.data), class, 0) {
		policy := p.policy
		p.mu.Unlock()
		// Only ordinary traffic fails the connection here. Critical frame
		// saturation is handled by sendFrameLocked so the caller can decide
		// whether to compact/fail-fast without sequence gaps.
		if class == outputNormal && policy == outputPolicyDisconnect {
			p.fail(errOutputBackpressure)
		}
		return false
	}
	p.accountLocked(len(frame.data), class, 1)
	select {
	case p.queue <- frame:
		p.mu.Unlock()
		p.poke()
		return true
	default:
		// fitsLocked already checked the length. This is only a race with the
		// writer taking the last slot between the check and the send.
		p.accountLocked(len(frame.data), class, -1)
		policy := p.policy
		p.mu.Unlock()
		if class == outputNormal && policy == outputPolicyDisconnect {
			p.fail(errOutputBackpressure)
		}
		return false
	}
}

func (p *protocolOutput) accountLocked(n int, class outputClass, dir int) {
	p.pending += n * dir
	if p.pending < 0 {
		p.pending = 0
	}
	if class == outputCritical {
		p.criticalBytes += n * dir
		p.criticalFrames += dir
		if p.criticalBytes < 0 {
			p.criticalBytes = 0
		}
		if p.criticalFrames < 0 {
			p.criticalFrames = 0
		}
		return
	}
	p.normalBytes += n * dir
	p.normalFrames += dir
	if p.normalBytes < 0 {
		p.normalBytes = 0
	}
	if p.normalFrames < 0 {
		p.normalFrames = 0
	}
	p.updatePressureAtomicLocked()
}

// releaseClassLocked frees the queue reservation for a frame that is now
// inside Write. The bytes stay in pending.
func (p *protocolOutput) releaseClassLocked(n int, class outputClass) {
	if class == outputCritical {
		p.criticalBytes -= n
		p.criticalFrames--
		if p.criticalBytes < 0 {
			p.criticalBytes = 0
		}
		if p.criticalFrames < 0 {
			p.criticalFrames = 0
		}
		return
	}
	p.normalBytes -= n
	p.normalFrames--
	if p.normalBytes < 0 {
		p.normalBytes = 0
	}
	if p.normalFrames < 0 {
		p.normalFrames = 0
	}
	p.updatePressureAtomicLocked()
}

func (p *protocolOutput) poke() {
	select {
	case p.wake <- struct{}{}:
	default:
	}
}

func (p *protocolOutput) run() {
	defer close(p.done)
	timeoutErr := fmt.Errorf("rpc output write timed out: %w", errOutputBackpressure)
	failTimeout := func() { p.fail(timeoutErr) }
	var timer *time.Timer
	defer func() {
		if timer != nil {
			timer.Stop()
		}
	}()
	for {
		frame, ok := p.next()
		if !ok {
			return
		}
		select {
		case <-p.failed:
			return
		default:
		}
		p.mu.Lock()
		// Drop the class reservation once the frame leaves the queue, but keep
		// its bytes in pending until Write returns. Otherwise a blocked 8 MiB
		// write disappears from the 16 MiB total and another 8 MiB is admitted.
		p.inflight = 1
		p.inflightBytes = len(frame.data)
		p.inflightClass = frame.class
		p.releaseClassLocked(len(frame.data), frame.class)
		p.mu.Unlock()
		if timer == nil {
			timer = time.AfterFunc(p.timeout, failTimeout)
		} else {
			timer.Reset(p.timeout)
		}
		n, err := p.writer.Write(frame.data)
		timedOut := !timer.Stop()
		p.mu.Lock()
		p.inflight = 0
		p.inflightBytes = 0
		if p.pending >= len(frame.data) {
			p.pending -= len(frame.data)
		} else {
			p.pending = 0
		}
		p.updatePressureAtomicLocked()
		p.mu.Unlock()
		p.poke()
		if timedOut {
			p.fail(timeoutErr)
			return
		}
		if err == nil && n != len(frame.data) {
			err = io.ErrShortWrite
		}
		if err != nil {
			p.fail(fmt.Errorf("write rpc output: %w", err))
			return
		}
	}
}

// next returns the oldest accepted frame. It does not prefer a class: wire
// order is the sequence order. It returns false once the output is closed
// and drained or the writer has failed.
func (p *protocolOutput) next() (outputFrame, bool) {
	for {
		select {
		case <-p.failed:
			return outputFrame{}, false
		default:
		}
		p.mu.Lock()
		busy := p.inflight > 0
		closed := p.closed
		p.mu.Unlock()
		if busy {
			select {
			case <-p.failed:
				return outputFrame{}, false
			case <-p.wake:
			}
			continue
		}
		if closed && len(p.queue) == 0 {
			return outputFrame{}, false
		}
		select {
		case <-p.failed:
			return outputFrame{}, false
		case frame := <-p.queue:
			return frame, true
		case <-p.wake:
		}
	}
}

func (p *protocolOutput) finish() error {
	p.mu.Lock()
	if !p.closed {
		p.closed = true
		p.closedOrFailed.Store(true)
	}
	p.mu.Unlock()
	p.poke()
	select {
	case <-p.done:
	case <-p.failed:
	case <-time.After(p.timeout):
		p.fail(fmt.Errorf("rpc output flush timed out: %w", errOutputBackpressure))
	}
	p.mu.Lock()
	err := p.err
	p.mu.Unlock()
	if err != nil {
		for {
			select {
			case <-p.queue:
			default:
				return err
			}
		}
	}
	return err
}
