package agent

import (
	"context"
	"sync"
)

// nestedDepthSubtaskConcurrency is the global cap on live worker OS processes
// at every nesting depth >= 2. Together with the per-depth pools in
// subtaskSlotBroker it guarantees a finite total process count and, because a
// waiter at depth d only depends on processes at depth > d (deepest workers can
// never delegate further and always finish), a deadlock-free wait graph.
const nestedDepthSubtaskConcurrency = 4

// subtaskProcessCap returns the maximum number of live worker processes at one
// nesting depth. Depth 1 is the root's foreground child plus its background
// pool; deeper levels are sharply tightened so nested fan-out cannot multiply
// exponentially while still allowing a few concurrent grandchildren.
func subtaskProcessCap(depth, baseConcurrency int) int {
	if baseConcurrency <= 0 {
		baseConcurrency = maxBackgroundSubtasks
	}
	first := baseConcurrency + 1
	if depth <= 1 {
		return first
	}
	return min(first, nestedDepthSubtaskConcurrency)
}

// maxSubtaskProcesses is the worst-case number of live worker OS processes in
// the whole delegation tree (the root process is not counted):
//
//	sum_{d=1..maxDepth} subtaskProcessCap(d, base)
//
// For the maximum configuration (subtaskConcurrency=32, subtaskMaxDepth=8) it
// is 33 + 4*7 = 61; with the defaults (2, 1) it is 3.
func maxSubtaskProcesses(maxDepth, baseConcurrency int) int {
	if maxDepth < 0 {
		maxDepth = 0
	}
	total := 0
	for d := 1; d <= maxDepth; d++ {
		total += subtaskProcessCap(d, baseConcurrency)
	}
	return total
}

type subtaskPipeOwner struct {
	counts map[int]int
	closed bool
}

// subtaskSlotBroker lives only in the root supervisor process. Root memory
// channels cannot be shared with re-exec'd OS children, so workers acquire and
// release per-depth process slots over their peer pipes and the root host
// tracks outstanding pipe tokens per top-level child subtree to reclaim them on
// exit.
type subtaskSlotBroker struct {
	mu    sync.Mutex
	pools map[int]chan struct{} // depth -> occupied slot tokens
	owned map[*investigationHost]*subtaskPipeOwner
}

func (b *subtaskSlotBroker) initLocked(baseConcurrency int) {
	if b.pools == nil {
		b.pools = make(map[int]chan struct{})
	}
	if b.owned == nil {
		b.owned = make(map[*investigationHost]*subtaskPipeOwner)
	}
	_ = baseConcurrency
}

func (b *subtaskSlotBroker) poolLocked(depth, baseConcurrency int) chan struct{} {
	b.initLocked(baseConcurrency)
	if depth < 1 {
		depth = 1
	}
	pool := b.pools[depth]
	if pool == nil {
		pool = make(chan struct{}, subtaskProcessCap(depth, baseConcurrency))
		b.pools[depth] = pool
	}
	return pool
}

// acquireLocal reserves a depth-1 worker process slot inside the root process.
func (b *subtaskSlotBroker) acquireLocal(ctx context.Context, baseConcurrency int) (func(), error) {
	b.mu.Lock()
	pool := b.poolLocked(1, baseConcurrency)
	b.mu.Unlock()
	select {
	case pool <- struct{}{}:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	var once sync.Once
	return func() { once.Do(func() { <-pool }) }, nil
}

func (b *subtaskSlotBroker) acquirePipe(ctx context.Context, h *investigationHost, depth, baseConcurrency int) error {
	if depth < 1 {
		depth = 1
	}
	b.mu.Lock()
	pool := b.poolLocked(depth, baseConcurrency)
	st := b.owned[h]
	if st == nil {
		st = &subtaskPipeOwner{counts: make(map[int]int)}
		b.owned[h] = st
	}
	closed := st.closed
	b.mu.Unlock()
	if closed {
		return context.Canceled
	}
	select {
	case pool <- struct{}{}:
	case <-ctx.Done():
		return ctx.Err()
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if st.closed {
		<-pool
		return context.Canceled
	}
	st.counts[depth]++
	return nil
}

func (b *subtaskSlotBroker) releasePipe(h *investigationHost, depth int) {
	if depth < 1 {
		depth = 1
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	st := b.owned[h]
	if st == nil || st.counts[depth] <= 0 {
		return
	}
	st.counts[depth]--
	if pool := b.pools[depth]; pool != nil {
		select {
		case <-pool:
		default:
		}
	}
}

func (b *subtaskSlotBroker) closePipeOwner(h *investigationHost) {
	b.mu.Lock()
	defer b.mu.Unlock()
	st := b.owned[h]
	if st == nil {
		return
	}
	st.closed = true
	delete(b.owned, h)
	for depth, n := range st.counts {
		pool := b.pools[depth]
		for range n {
			select {
			case <-pool:
			default:
			}
		}
	}
	st.counts = nil
}

// acquireChildSlot reserves one worker-process slot before host.run spawns an
// OS child. The slot is keyed by the child's nesting depth. The returned
// release runs after cmd.Wait reaps the child.
func (h *investigationHost) acquireChildSlot(ctx context.Context) (func(), error) {
	if h.parent == nil {
		return func() {}, nil
	}
	if h.parent.worker != nil {
		peer := h.parent.worker
		depth := h.parent.SubtaskDepth + 1
		// Use a background context for the RPC itself so a canceled caller never
		// abandons a grant in flight; cancellation is checked below and a granted
		// slot is released immediately instead of leaking at the root broker.
		reply, err := peer.slotCall(context.Background(), investigationRequest{Kind: "subtask_slot_acquire", Depth: depth})
		if err != nil {
			return nil, err
		}
		if err := reply.err(); err != nil {
			return nil, err
		}
		release := func() {
			// Release always uses its own async RPC id so it cannot be stuck
			// behind a blocking callMu holder (e.g. an approval dialog).
			_, _ = peer.slotCall(context.Background(), investigationRequest{Kind: "subtask_slot_release", Depth: depth})
		}
		if err := ctx.Err(); err != nil {
			release()
			return nil, err
		}
		var once sync.Once
		return func() { once.Do(release) }, nil
	}
	return h.parent.subtaskSlots.acquireLocal(ctx, h.parent.backgroundLimit())
}

// handleSlotRequest serves a pipe slot request off the host serve loop so a
// full pool never blocks provider relay frames, dialogs, or cancellations. Only
// the caller of the matching peer.call is waiting on a non-Provider reply.
func (h *investigationHost) handleSlotRequest(ctx context.Context, req investigationRequest, write func(investigationReply) error) {
	go func() {
		r := investigationReply{SlotID: req.SlotID}
		err := h.forwardSlotRequest(ctx, req)
		if err != nil {
			r.Error = err.Error()
		}
		_ = write(r)
	}()
}

func (h *investigationHost) forwardSlotRequest(ctx context.Context, req investigationRequest) error {
	if h.parent == nil {
		return nil
	}
	if h.parent.worker == nil {
		if req.Kind == "subtask_slot_acquire" {
			return h.parent.subtaskSlots.acquirePipe(ctx, h, req.Depth, h.parent.backgroundLimit())
		}
		h.parent.subtaskSlots.releasePipe(h, req.Depth)
		return nil
	}
	// Inside an intermediate worker: forward up our own supervisor pipe with
	// the same async slot RPC (never callMu), preserving our own waiter key.
	// Forwarding is not canceled midway so a granted slot is never orphaned
	// between hops; the requesting worker releases it after checking its ctx.
	reply, err := h.parent.worker.slotCall(context.Background(), req)
	if err != nil {
		return err
	}
	return reply.err()
}
