package agent

import (
	"context"
	"errors"
	"sync"
)

// errSlotOwnerOutsideSubtree rejects slot frames whose pipe-owner chain does
// not terminate at the root host's own pipe owner.
var errSlotOwnerOutsideSubtree = errors.New("slot owner is outside this host subtree")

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
	parent   string
	children map[string]struct{}
	counts   map[int]int
	closed   bool
}

// subtaskSlotBroker lives only in the root supervisor process. Root memory
// channels cannot be shared with re-exec'd OS children, so workers acquire and
// release per-depth process slots over their peer pipes. Each token is owned by
// the pipe that carried the request (and records its owner ancestry), so closing
// any intermediate pipe reclaims every descendant token beneath it.
type subtaskSlotBroker struct {
	mu     sync.Mutex
	pools  map[int]chan struct{} // depth -> occupied slot tokens
	owners map[string]*subtaskPipeOwner
}

func (b *subtaskSlotBroker) initLocked() {
	if b.pools == nil {
		b.pools = make(map[int]chan struct{})
	}
	if b.owners == nil {
		b.owners = make(map[string]*subtaskPipeOwner)
	}
}

func (b *subtaskSlotBroker) poolLocked(depth, baseConcurrency int) chan struct{} {
	b.initLocked()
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

// ensureOwnerLocked registers an owner and its ancestry. A closed tombstone
// rejects a late request arriving after a pipe closed instead of creating a
// fresh unclosed owner that would hold a token forever. Top-level subtrees are
// pruned when their root-side pipe closes, which also deletes these tombstones.
func (b *subtaskSlotBroker) ensureOwnerLocked(owner string, ancestors []string) (*subtaskPipeOwner, error) {
	b.initLocked()
	ids := make([]string, 0, 1+len(ancestors))
	ids = append(ids, owner)
	ids = append(ids, ancestors...)
	for _, id := range ids {
		if id == "" {
			continue
		}
		if st := b.owners[id]; st != nil && st.closed {
			return nil, context.Canceled
		}
	}
	for i, id := range ids {
		if id == "" {
			continue
		}
		parent := ""
		if i+1 < len(ids) {
			parent = ids[i+1]
		}
		st := b.owners[id]
		if st == nil {
			st = &subtaskPipeOwner{parent: parent, counts: make(map[int]int)}
			b.owners[id] = st
		} else if st.parent == "" && parent != "" {
			st.parent = parent
		}
	}
	for _, id := range ids {
		if id == "" {
			continue
		}
		st := b.owners[id]
		if st.parent == "" {
			continue
		}
		parent := b.owners[st.parent]
		if parent == nil {
			continue
		}
		if parent.children == nil {
			parent.children = make(map[string]struct{})
		}
		parent.children[id] = struct{}{}
	}
	return b.owners[owner], nil
}

func (b *subtaskSlotBroker) acquirePipe(ctx context.Context, owner string, ancestors []string, depth, baseConcurrency int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if owner == "" {
		return context.Canceled
	}
	if depth < 1 {
		depth = 1
	}
	b.mu.Lock()
	pool := b.poolLocked(depth, baseConcurrency)
	st, err := b.ensureOwnerLocked(owner, ancestors)
	b.mu.Unlock()
	if err != nil {
		return err
	}
	select {
	case pool <- struct{}{}:
	case <-ctx.Done():
		return ctx.Err()
	}
	b.mu.Lock()
	if st.closed || ctx.Err() != nil {
		<-pool
		closed := st.closed
		b.mu.Unlock()
		if closed {
			return context.Canceled
		}
		return ctx.Err()
	}
	st.counts[depth]++
	b.mu.Unlock()
	return nil
}

func (b *subtaskSlotBroker) releasePipe(owner string, depth int) {
	if owner == "" || depth < 1 {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	st := b.owners[owner]
	if st == nil || st.closed || st.counts[depth] <= 0 {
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

// closePipeOwner marks an intermediate owner closed (retaining the tombstone
// until its top-level pipe closes) and returns every token held by it and by
// any nested pipe owner beneath it.
func (b *subtaskSlotBroker) closePipeOwner(owner string, ancestors []string) {
	if owner == "" {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.closeOwnerLocked(owner, ancestors)
}

func (b *subtaskSlotBroker) closeOwnerLocked(owner string, ancestors []string) {
	b.initLocked()
	if _, err := b.ensureOwnerLocked(owner, ancestors); err != nil {
		// An ancestor is already closed; its tombstone covers this subtree.
		return
	}
	st := b.owners[owner]
	if st.closed {
		return
	}
	b.markClosedLocked(st)
	b.closeChildrenLocked(st)
}

func (b *subtaskSlotBroker) markClosedLocked(st *subtaskPipeOwner) {
	st.closed = true
	for depth, n := range st.counts {
		pool := b.pools[depth]
		if pool == nil {
			continue
		}
		for range n {
			select {
			case <-pool:
			default:
			}
		}
	}
	st.counts = nil
}

func (b *subtaskSlotBroker) closeChildrenLocked(st *subtaskPipeOwner) {
	for id := range st.children {
		child := b.owners[id]
		if child == nil || child.closed {
			continue
		}
		b.markClosedLocked(child)
		b.closeChildrenLocked(child)
	}
}

// prunePipeOwner drops a closed top-level (root-side) pipe owner and its whole
// subtree, including tombstones, after returning every token they hold. Once
// the root-side pipe is closed no descendant can send frames anymore, so no
// tombstones are needed and the owner map cannot grow with every delegation.
func (b *subtaskSlotBroker) prunePipeOwner(owner string) {
	if owner == "" {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.initLocked()
	st := b.owners[owner]
	if st == nil {
		return
	}
	if st.parent != "" {
		if parent := b.owners[st.parent]; parent != nil {
			delete(parent.children, owner)
		}
	}
	b.dropOwnerLocked(owner)
}

func (b *subtaskSlotBroker) dropOwnerLocked(owner string) {
	st := b.owners[owner]
	if st == nil {
		return
	}
	children := make([]string, 0, len(st.children))
	for id := range st.children {
		children = append(children, id)
	}
	b.markClosedLocked(st)
	delete(b.owners, owner)
	for _, id := range children {
		b.dropOwnerLocked(id)
	}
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
		// The caller's context reaches the broker through slotCall's cancel
		// frame. A grant that races with cancellation is returned explicitly by
		// deliverSlotReply; a grant that arrives together with ctx.Err() here
		// is released by the normal release closure below.
		reply, err := peer.slotCall(ctx, investigationRequest{Kind: "subtask_slot_acquire", Depth: depth})
		if err != nil {
			return nil, err
		}
		if err := reply.err(); err != nil {
			return nil, err
		}
		release := func() {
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
// the caller of the matching peer.slotCall is waiting on a SlotID reply.
func (h *investigationHost) handleSlotRequest(ctx context.Context, req investigationRequest, write func(investigationReply) error) {
	reqCtx, cancel := context.WithCancel(ctx)
	if req.SlotID != "" {
		h.slotMu.Lock()
		if h.slotCancels == nil {
			h.slotCancels = make(map[string]context.CancelFunc)
		}
		h.slotCancels[req.SlotID] = cancel
		h.slotMu.Unlock()
	}
	go func() {
		defer cancel()
		r := investigationReply{SlotID: req.SlotID}
		err := h.forwardSlotRequest(reqCtx, req)
		if err != nil {
			r.Error = err.Error()
		}
		if req.SlotID != "" {
			h.slotMu.Lock()
			delete(h.slotCancels, req.SlotID)
			h.slotMu.Unlock()
		}
		_ = write(r)
	}()
}

// cancelSlotRequest withdraws a pending acquire/forward waiter promptly. The
// canceled broker waiter or upstream slotCall never consumes a token after
// cancellation; a racing grant is released by the grant recipient.
func (h *investigationHost) cancelSlotRequest(slotID string) {
	if slotID == "" {
		return
	}
	h.slotMu.Lock()
	cancel := h.slotCancels[slotID]
	h.slotMu.Unlock()
	if cancel != nil {
		cancel()
	}
}

func (h *investigationHost) forwardSlotRequest(ctx context.Context, req investigationRequest) error {
	if h.parent == nil {
		return nil
	}
	if h.slotClosed.Load() {
		return context.Canceled
	}
	if h.parent.worker == nil {
		if !h.slotChainOwned(req.Owner, req.Ancestors) {
			return errSlotOwnerOutsideSubtree
		}
		if req.Kind == "subtask_slot_acquire" {
			return h.parent.subtaskSlots.acquirePipe(ctx, req.Owner, req.Ancestors, req.Depth, h.parent.backgroundLimit())
		}
		h.parent.subtaskSlots.releasePipe(req.Owner, req.Depth)
		return nil
	}
	// Inside an intermediate worker: forward up our own supervisor pipe with
	// the same async slot RPC (never callMu). slotCall propagates this ctx as a
	// cancel frame so an abandoned nested wait is withdrawn at every hop.
	reply, err := h.parent.worker.slotCall(ctx, req)
	if err != nil {
		return err
	}
	return reply.err()
}
