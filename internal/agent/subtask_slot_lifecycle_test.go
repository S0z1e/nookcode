package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"testing"
	"time"
)

func waitBrokerOwner(t *testing.T, b *subtaskSlotBroker, owner string) {
	t.Helper()
	deadline := time.Now().Add(time.Second)
	for {
		b.mu.Lock()
		_, ok := b.owners[owner]
		b.mu.Unlock()
		if ok {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("broker never registered owner %q", owner)
		}
		time.Sleep(time.Millisecond)
	}
}

func TestSubtaskSlotBrokerCanceledWaiterReturnsPromptlyWithoutToken(t *testing.T) {
	b := &subtaskSlotBroker{}
	const base = 2 // depth-2 pool cap is 3
	ctx := context.Background()
	for i := 0; i < 3; i++ {
		if err := b.acquirePipe(ctx, "holder", nil, 2, base); err != nil {
			t.Fatalf("fill %d: %v", i, err)
		}
	}
	wctx, cancel := context.WithCancel(ctx)
	done := make(chan error, 1)
	go func() { done <- b.acquirePipe(wctx, "waiter", nil, 2, base) }()
	waitBrokerOwner(t, b, "waiter")
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("canceled waiter err = %v, want context.Canceled", err)
		}
	case <-time.After(time.Second):
		t.Fatal("canceled waiter did not return promptly")
	}
	b.releasePipe("holder", 2)
	short, stop := context.WithTimeout(ctx, 100*time.Millisecond)
	defer stop()
	if err := b.acquirePipe(short, "fresh", nil, 2, base); err != nil {
		t.Fatalf("released token was not reusable after waiter cancellation: %v", err)
	}
	short2, stop2 := context.WithTimeout(ctx, 50*time.Millisecond)
	defer stop2()
	if err := b.acquirePipe(short2, "overflow", nil, 2, base); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("pool holds an extra token after cancellation: %v", err)
	}
}

func TestSubtaskHostSlotCancelAbortsBrokerWaiter(t *testing.T) {
	cfg := &Config{}
	h := &investigationHost{parent: cfg, slotOwner: "root-pipe"}
	ctx := context.Background()
	for i := 0; i < 3; i++ {
		if err := cfg.subtaskSlots.acquirePipe(ctx, "holder", nil, 2, cfg.backgroundLimit()); err != nil {
			t.Fatalf("fill %d: %v", i, err)
		}
	}
	wrote := make(chan investigationReply, 1)
	h.handleSlotRequest(ctx, investigationRequest{Kind: "subtask_slot_acquire", SlotID: "slot-wait", Depth: 2, Owner: "worker-pipe", Ancestors: []string{"root-pipe"}}, func(r investigationReply) error {
		wrote <- r
		return nil
	})
	waitBrokerOwner(t, &cfg.subtaskSlots, "worker-pipe")
	h.cancelSlotRequest("slot-wait")
	select {
	case r := <-wrote:
		if !strings.Contains(r.Error, context.Canceled.Error()) {
			t.Fatalf("canceled slot request reply = %+v, want context canceled", r)
		}
	case <-time.After(time.Second):
		t.Fatal("host slot waiter did not abort after cancel")
	}
	cfg.subtaskSlots.releasePipe("holder", 2)
	short, stop := context.WithTimeout(ctx, 100*time.Millisecond)
	defer stop()
	if err := cfg.subtaskSlots.acquirePipe(short, "fresh", []string{"root-pipe"}, 2, cfg.backgroundLimit()); err != nil {
		t.Fatalf("released token unusable after host waiter cancel: %v", err)
	}
}

func TestSubtaskSlotBrokerClosedOwnerTombstoneRejectsLateAcquire(t *testing.T) {
	b := &subtaskSlotBroker{}
	const base = 2 // depth-2 cap is 3
	ctx := context.Background()
	if err := b.acquirePipe(ctx, "root-owner", nil, 2, base); err != nil {
		t.Fatal(err)
	}
	b.closePipeOwner("root-owner", nil)
	if err := b.acquirePipe(ctx, "root-owner", nil, 2, base); !errors.Is(err, context.Canceled) {
		t.Fatalf("late acquire for closed owner = %v, want context.Canceled", err)
	}
	if err := b.acquirePipe(ctx, "late-descendant", []string{"root-owner"}, 2, base); !errors.Is(err, context.Canceled) {
		t.Fatalf("late acquire under closed ancestor = %v, want context.Canceled", err)
	}
	for i := 0; i < 3; i++ {
		if err := b.acquirePipe(ctx, "fresh-"+string(rune('a'+i)), nil, 2, base); err != nil {
			t.Fatalf("closed owners leaked token %d: %v", i, err)
		}
	}
	short, stop := context.WithTimeout(ctx, 50*time.Millisecond)
	defer stop()
	if err := b.acquirePipe(short, "overflow", nil, 2, base); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("closed owner acquire consumed extra capacity: %v", err)
	}
}

func TestSubtaskSlotBrokerClosingOwnerReturnsRacingGrant(t *testing.T) {
	b := &subtaskSlotBroker{}
	const base = 2
	ctx := context.Background()
	for i := 0; i < 3; i++ {
		if err := b.acquirePipe(ctx, "inflight-holder", nil, 2, base); err != nil {
			t.Fatal(err)
		}
	}
	done := make(chan error, 1)
	go func() { done <- b.acquirePipe(ctx, "closing-owner", []string{"root-owner"}, 2, base) }()
	waitBrokerOwner(t, b, "closing-owner")
	// The pipe closes while handleSlotRequest is already blocked in the broker.
	b.closePipeOwner("closing-owner", []string{"root-owner"})
	b.releasePipe("inflight-holder", 2)
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("grant after owner close = %v, want context.Canceled", err)
		}
	case <-time.After(time.Second):
		t.Fatal("closed owner waiter hung")
	}
	short, stop := context.WithTimeout(ctx, 100*time.Millisecond)
	defer stop()
	if err := b.acquirePipe(short, "fresh", nil, 2, base); err != nil {
		t.Fatalf("token granted after close was not returned to pool: %v", err)
	}
}

func TestSubtaskSlotBrokerClosingIntermediatePipeReleasesDescendantTokens(t *testing.T) {
	b := &subtaskSlotBroker{}
	const base = 2 // caps at depths >= 2 are 3
	ctx := context.Background()
	if err := b.acquirePipe(ctx, "root-pipe", nil, 2, base); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 3; i++ {
		if err := b.acquirePipe(ctx, "mid-pipe", []string{"root-pipe"}, 3, base); err != nil {
			t.Fatalf("mid token %d: %v", i, err)
		}
		if err := b.acquirePipe(ctx, "deep-pipe", []string{"mid-pipe", "root-pipe"}, 4, base); err != nil {
			t.Fatalf("deep token %d: %v", i, err)
		}
	}
	// depth-2 worker behind mid-pipe is killed while its parent stays alive.
	b.closePipeOwner("mid-pipe", []string{"root-pipe"})
	for _, depth := range []int{3, 4} {
		for i := 0; i < 3; i++ {
			fresh := "fresh-" + string(rune('a'+depth)) + "-" + string(rune('a'+i))
			if err := b.acquirePipe(ctx, fresh, nil, depth, base); err != nil {
				t.Fatalf("depth-%d token %d still leaked after intermediate pipe close: %v", depth, i, err)
			}
		}
	}
	// The root host token stays held until the root pipe itself closes.
	if err := b.acquirePipe(ctx, "root-other", nil, 2, base); err != nil {
		t.Fatal(err)
	}
	if err := b.acquirePipe(ctx, "root-third", nil, 2, base); err != nil {
		t.Fatal(err)
	}
	short, stop := context.WithTimeout(ctx, 50*time.Millisecond)
	defer stop()
	if err := b.acquirePipe(short, "root-overflow", nil, 2, base); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("root token unexpectedly released: %v", err)
	}
	b.closePipeOwner("root-pipe", nil)
	short2, stop2 := context.WithTimeout(ctx, 100*time.Millisecond)
	defer stop2()
	if err := b.acquirePipe(short2, "after-root-close", nil, 2, base); err != nil {
		t.Fatalf("root close did not reclaim its own token: %v", err)
	}
	short3, stop3 := context.WithTimeout(ctx, 50*time.Millisecond)
	defer stop3()
	if err := b.acquirePipe(short3, "after-root-close-overflow", nil, 2, base); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("root close reclaimed unrelated tokens: %v", err)
	}
}

func TestSubtaskSlotPeerCancelWithdrawsAndReturnsLateGrant(t *testing.T) {
	pr, pw := io.Pipe()
	defer pw.Close()
	peer := &investigationPeer{out: json.NewEncoder(pw), replies: make(chan investigationReply, 1), slotPath: []string{"pipe-owner", "root-owner"}}
	requests := make(chan investigationRequest, 8)
	go func() {
		dec := json.NewDecoder(pr)
		for {
			var req investigationRequest
			if err := dec.Decode(&req); err != nil {
				return
			}
			requests <- req
		}
	}()
	next := func() investigationRequest {
		t.Helper()
		select {
		case req := <-requests:
			return req
		case <-time.After(time.Second):
			t.Fatal("timed out waiting for encoded slot request")
			return investigationRequest{}
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	type result struct {
		reply investigationReply
		err   error
	}
	resultCh := make(chan result, 1)
	go func() {
		reply, err := peer.slotCall(ctx, investigationRequest{Kind: "subtask_slot_acquire", Depth: 2})
		resultCh <- result{reply, err}
	}()
	acquire := next()
	if acquire.Kind != "subtask_slot_acquire" || acquire.Owner != "pipe-owner" || len(acquire.Ancestors) != 1 || acquire.Ancestors[0] != "root-owner" {
		t.Fatalf("acquire frame = %+v, want owner/ancestry stamped from worker slot path", acquire)
	}
	cancel()
	select {
	case res := <-resultCh:
		if !errors.Is(res.err, context.Canceled) {
			t.Fatalf("canceled slotCall err = %v, want context.Canceled", res.err)
		}
	case <-time.After(time.Second):
		t.Fatal("canceled slotCall did not return promptly")
	}
	cancelFrame := next()
	if cancelFrame.Kind != "subtask_slot_cancel" || cancelFrame.TargetSlotID != acquire.SlotID {
		t.Fatalf("cancel frame = %+v, want subtask_slot_cancel for %q", cancelFrame, acquire.SlotID)
	}
	// The broker granted after cancellation: the peer must explicitly return
	// the orphaned token with the same owner/ancestry.
	peer.deliverSlotReply(investigationReply{SlotID: acquire.SlotID})
	release := next()
	if release.Kind != "subtask_slot_release" || release.Depth != 2 || release.Owner != "pipe-owner" || len(release.Ancestors) != 1 || release.Ancestors[0] != "root-owner" {
		t.Fatalf("late grant release = %+v, want subtask_slot_release depth-2 owner/ancestry", release)
	}
	if release.SlotID == acquire.SlotID {
		t.Fatalf("release reused acquire slot id %q", release.SlotID)
	}
	peer.deliverSlotReply(investigationReply{SlotID: release.SlotID})
	select {
	case extra := <-requests:
		t.Fatalf("unexpected extra slot frame: %+v", extra)
	case <-time.After(60 * time.Millisecond):
	}

	// A cancel acknowledgment (error reply) must not trigger any release.
	ctx2, cancel2 := context.WithCancel(context.Background())
	go func() {
		reply, err := peer.slotCall(ctx2, investigationRequest{Kind: "subtask_slot_acquire", Depth: 3})
		resultCh <- result{reply, err}
	}()
	acquire2 := next()
	cancel2()
	select {
	case res := <-resultCh:
		if !errors.Is(res.err, context.Canceled) {
			t.Fatalf("second canceled slotCall err = %v", res.err)
		}
	case <-time.After(time.Second):
		t.Fatal("second canceled slotCall did not return")
	}
	cancelFrame2 := next()
	if cancelFrame2.Kind != "subtask_slot_cancel" || cancelFrame2.TargetSlotID != acquire2.SlotID {
		t.Fatalf("second cancel frame = %+v", cancelFrame2)
	}
	peer.deliverSlotReply(investigationReply{SlotID: acquire2.SlotID, Error: "context canceled"})
	select {
	case extra := <-requests:
		t.Fatalf("cancel rejection unexpectedly released a token: %+v", extra)
	case <-time.After(60 * time.Millisecond):
	}
}

func TestSlotOwnerPathPropagatesAndRootClosesIntermediateOwner(t *testing.T) {
	root := &Config{}
	h0 := &investigationHost{parent: root}
	spec1 := &investigationSpec{}
	h0.initSlotPath(spec1)
	worker1 := &Config{worker: &investigationPeer{slotPath: append([]string(nil), spec1.SlotPath...)}}
	h1 := &investigationHost{parent: worker1}
	spec2 := &investigationSpec{}
	h1.initSlotPath(spec2)
	if len(spec1.SlotPath) != 1 || spec1.SlotPath[0] != h0.slotOwner {
		t.Fatalf("depth-1 slot path = %v, want [%s]", spec1.SlotPath, h0.slotOwner)
	}
	if len(spec2.SlotPath) != 2 || spec2.SlotPath[0] != h1.slotOwner || spec2.SlotPath[1] != h0.slotOwner {
		t.Fatalf("depth-2 slot path = %v, want [%s %s]", spec2.SlotPath, h1.slotOwner, h0.slotOwner)
	}
	if h1.slotOwner == h0.slotOwner {
		t.Fatal("nested host reused its parent's pipe owner id")
	}
	ctx := context.Background()
	for i := 0; i < 3; i++ {
		if err := root.subtaskSlots.acquirePipe(ctx, h1.slotOwner, []string{h0.slotOwner}, 3, root.backgroundLimit()); err != nil {
			t.Fatalf("depth-3 token through intermediate pipe: %v", err)
		}
	}
	// The intermediate worker's pipe closure arrives at the root host as an
	// owner_closed frame; all tokens owned by that pipe are returned at once.
	h0.handleSlotOwnerClosed(h1.slotOwner, []string{h0.slotOwner})
	short, stop := context.WithTimeout(ctx, 100*time.Millisecond)
	defer stop()
	for i := 0; i < 3; i++ {
		if err := root.subtaskSlots.acquirePipe(short, "replacement-"+string(rune('a'+i)), nil, 3, root.backgroundLimit()); err != nil {
			t.Fatalf("intermediate owner close leaked token %d: %v", i, err)
		}
	}
}

// Each top-level (root-side) pipe close must drop its whole owner subtree,
// including tombstones for intermediate pipes that never acquired, so owners
// cannot grow with every delegation in a long session.
func TestRootHostCloseSlotOwnerPrunesSubtreeWithoutGrowth(t *testing.T) {
	root := &Config{}
	ctx := context.Background()
	for i := 0; i < 200; i++ {
		h := &investigationHost{parent: root}
		h.initSlotPath(&investigationSpec{})
		if i%2 == 0 {
			if err := h.forwardSlotRequest(ctx, investigationRequest{Kind: "subtask_slot_acquire", Depth: 2, Owner: h.slotOwner}); err != nil {
				t.Fatalf("round %d top-level acquire: %v", i, err)
			}
			mid := "mid-" + h.slotOwner
			if err := h.forwardSlotRequest(ctx, investigationRequest{Kind: "subtask_slot_acquire", Depth: 3, Owner: mid, Ancestors: []string{h.slotOwner}}); err != nil {
				t.Fatalf("round %d nested acquire: %v", i, err)
			}
			// Intermediate pipe closes before it ever acquired a token.
			h.handleSlotOwnerClosed("never-acquired-"+h.slotOwner, []string{h.slotOwner})
		}
		h.closeSlotOwner()
		root.subtaskSlots.mu.Lock()
		n := len(root.subtaskSlots.owners)
		root.subtaskSlots.mu.Unlock()
		if n != 0 {
			t.Fatalf("round %d left %d broker owners after top-level pipe close", i, n)
		}
	}
	for depth := 2; depth <= 3; depth++ {
		for i := 0; i < 3; i++ {
			if err := root.subtaskSlots.acquirePipe(ctx, fmt.Sprintf("fresh-%d-%d", depth, i), nil, depth, root.backgroundLimit()); err != nil {
				t.Fatalf("depth %d token %d leaked after prune: %v", depth, i, err)
			}
		}
		short, cancel := context.WithTimeout(ctx, 50*time.Millisecond)
		err := root.subtaskSlots.acquirePipe(short, fmt.Sprintf("overflow-%d", depth), nil, depth, root.backgroundLimit())
		cancel()
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("depth %d cap drifted after prune: %v", depth, err)
		}
	}
}

// The broker tracks child owners in an index and prune deletes tombstones and
// descendant tokens in one subtree walk instead of scanning all owners.
func TestSubtaskSlotBrokerPruneDropsTombstonesAndChildIndex(t *testing.T) {
	b := &subtaskSlotBroker{}
	const base = 2
	ctx := context.Background()
	if err := b.acquirePipe(ctx, "root", nil, 2, base); err != nil {
		t.Fatal(err)
	}
	if err := b.acquirePipe(ctx, "mid", []string{"root"}, 3, base); err != nil {
		t.Fatal(err)
	}
	if err := b.acquirePipe(ctx, "deep", []string{"mid", "root"}, 4, base); err != nil {
		t.Fatal(err)
	}
	b.closePipeOwner("gone", []string{"root"})
	b.closePipeOwner("mid", []string{"root"})
	b.mu.Lock()
	_, tomb := b.owners["gone"]
	_, midClosed := b.owners["mid"]
	_, deepClosed := b.owners["deep"]
	rootChildren := len(b.owners["root"].children)
	b.mu.Unlock()
	if !tomb || !midClosed || !deepClosed {
		t.Fatalf("intermediate tombstones missing: gone=%v mid=%v deep=%v", tomb, midClosed, deepClosed)
	}
	if rootChildren != 2 {
		t.Fatalf("root child index size = %d, want 2 (mid, gone)", rootChildren)
	}
	b.prunePipeOwner("root")
	b.mu.Lock()
	n := len(b.owners)
	b.mu.Unlock()
	if n != 0 {
		t.Fatalf("prune left %d owners", n)
	}
	for depth := 2; depth <= 4; depth++ {
		for i := 0; i < 3; i++ {
			if err := b.acquirePipe(ctx, fmt.Sprintf("fresh-%d-%d", depth, i), nil, depth, base); err != nil {
				t.Fatalf("depth %d token %d leaked after prune: %v", depth, i, err)
			}
		}
	}
}

// A root host must reject slot frames whose Owner/Ancestors chain does not end
// at its own pipe owner. A sibling pipe cannot release, acquire under, or close
// another host's tokens, and rejected frames leave no tombstones behind.
func TestRootHostRejectsSlotFramesOutsideItsSubtree(t *testing.T) {
	root := &Config{}
	ctx := context.Background()
	hA := &investigationHost{parent: root}
	hA.initSlotPath(&investigationSpec{})
	hB := &investigationHost{parent: root}
	hB.initSlotPath(&investigationSpec{})
	if hA.slotOwner == "" || hB.slotOwner == "" || hA.slotOwner == hB.slotOwner {
		t.Fatal("hosts did not get distinct pipe owners")
	}
	for i := 0; i < 3; i++ {
		if err := root.subtaskSlots.acquirePipe(ctx, hB.slotOwner, nil, 2, root.backgroundLimit()); err != nil {
			t.Fatalf("sibling token %d: %v", i, err)
		}
	}
	if err := hA.forwardSlotRequest(ctx, investigationRequest{Kind: "subtask_slot_release", Depth: 2, Owner: hB.slotOwner}); !errors.Is(err, errSlotOwnerOutsideSubtree) {
		t.Fatalf("sibling release err = %v, want errSlotOwnerOutsideSubtree", err)
	}
	if err := hA.forwardSlotRequest(ctx, investigationRequest{Kind: "subtask_slot_acquire", Depth: 3, Owner: "grand", Ancestors: []string{hB.slotOwner}}); !errors.Is(err, errSlotOwnerOutsideSubtree) {
		t.Fatalf("sibling acquire err = %v, want errSlotOwnerOutsideSubtree", err)
	}
	if err := hA.forwardSlotRequest(ctx, investigationRequest{Kind: "subtask_slot_acquire", Depth: 3, Owner: hA.slotOwner, Ancestors: []string{hA.slotOwner}}); !errors.Is(err, errSlotOwnerOutsideSubtree) {
		t.Fatalf("duplicated chain err = %v, want errSlotOwnerOutsideSubtree", err)
	}
	hA.handleSlotOwnerClosed(hB.slotOwner, nil)
	hA.handleSlotOwnerClosed("grand", []string{hB.slotOwner})
	hA.handleSlotOwnerClosed("bogus", []string{"unrelated-root"})
	short, cancel := context.WithTimeout(ctx, 50*time.Millisecond)
	err := root.subtaskSlots.acquirePipe(short, hB.slotOwner, nil, 2, root.backgroundLimit())
	cancel()
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("sibling frames drained or closed B's tokens: %v", err)
	}
	root.subtaskSlots.mu.Lock()
	_, grandExists := root.subtaskSlots.owners["grand"]
	_, bogusExists := root.subtaskSlots.owners["bogus"]
	_, bExists := root.subtaskSlots.owners[hB.slotOwner]
	root.subtaskSlots.mu.Unlock()
	if grandExists || bogusExists {
		t.Fatalf("rejected frames created broker entries: grand=%v bogus=%v", grandExists, bogusExists)
	}
	if !bExists {
		t.Fatal("sibling owner was removed or tombstoned")
	}
	if err := hB.forwardSlotRequest(ctx, investigationRequest{Kind: "subtask_slot_acquire", Depth: 3, Owner: "b-grand", Ancestors: []string{hB.slotOwner}}); err != nil {
		t.Fatalf("owner host nested acquire rejected: %v", err)
	}
	if err := hA.forwardSlotRequest(ctx, investigationRequest{Kind: "subtask_slot_acquire", Depth: 3, Owner: "a-grand", Ancestors: []string{hA.slotOwner}}); err != nil {
		t.Fatalf("own subtree acquire rejected: %v", err)
	}
	hA.handleSlotOwnerClosed("a-grand", []string{hA.slotOwner})
	if err := hA.forwardSlotRequest(ctx, investigationRequest{Kind: "subtask_slot_acquire", Depth: 3, Owner: "a-grand", Ancestors: []string{hA.slotOwner}}); !errors.Is(err, context.Canceled) {
		t.Fatalf("closed intermediate owner acquire err = %v, want context.Canceled", err)
	}
	hA.closeSlotOwner()
	hB.closeSlotOwner()
	root.subtaskSlots.mu.Lock()
	n := len(root.subtaskSlots.owners)
	root.subtaskSlots.mu.Unlock()
	if n != 0 {
		t.Fatalf("host close left %d broker owners", n)
	}
}
