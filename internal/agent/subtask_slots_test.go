package agent

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestSubtaskProcessCapsAndBound(t *testing.T) {
	if got := subtaskProcessCap(1, 2); got != 3 {
		t.Fatalf("default depth-1 cap = %d, want 3", got)
	}
	if got := subtaskProcessCap(2, 2); got != 3 {
		t.Fatalf("default depth-2 cap = %d, want 3", got)
	}
	if got := subtaskProcessCap(8, 32); got != 4 {
		t.Fatalf("max-config depth-8 cap = %d, want 4", got)
	}
	if got := maxSubtaskProcesses(1, 2); got != 3 {
		t.Fatalf("default max processes = %d, want 3", got)
	}
	if got := maxSubtaskProcesses(8, 2); got != 24 {
		t.Fatalf("depth-8 default process bound = %d, want 24", got)
	}
	if got := maxSubtaskProcesses(8, 32); got != 61 {
		t.Fatalf("max-config process bound = %d, want 61 (33 + 4*7)", got)
	}
	if got := maxSubtaskProcesses(0, 32); got != 0 {
		t.Fatalf("zero-depth process bound = %d, want 0", got)
	}
}

// TestSubtaskSlotBrokerEnforcesPerDepthBounds exercises the broker with the
// maximum configuration (32 concurrent background subtasks, depth 8): every
// depth pool grants its cap and rejects an additional process, and the sum of
// live slots across depths never exceeds the theoretical 61-process bound.
func TestSubtaskSlotBrokerEnforcesPerDepthBounds(t *testing.T) {
	b := &subtaskSlotBroker{}
	const base = 32
	ctx := context.Background()

	// Depth 1 (root-local): foreground child + background pool = 33.
	var localReleases []func()
	for i := 0; i < 33; i++ {
		release, err := b.acquireLocal(ctx, base)
		if err != nil {
			t.Fatalf("depth-1 acquire %d: %v", i, err)
		}
		localReleases = append(localReleases, release)
	}
	short, cancel := context.WithTimeout(ctx, 100*time.Millisecond)
	defer cancel()
	if _, err := b.acquireLocal(short, base); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("depth-1 acquire beyond cap: err=%v, want deadline exceeded", err)
	}

	totalHeld := 33
	// Depths 2..8: min(33, 4) = 4 concurrent workers each.
	var owners []string
	for depth := 2; depth <= 8; depth++ {
		owner := fmt.Sprintf("depth-%d-owner", depth)
		owners = append(owners, owner)
		for i := 0; i < 4; i++ {
			if err := b.acquirePipe(ctx, owner, nil, depth, base); err != nil {
				t.Fatalf("depth-%d acquire %d: %v", depth, i, err)
			}
			totalHeld++
		}
		short, cancel := context.WithTimeout(ctx, 100*time.Millisecond)
		err := b.acquirePipe(short, owner, nil, depth, base)
		cancel()
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("depth-%d acquire beyond cap: err=%v, want deadline exceeded", depth, err)
		}
	}
	if totalHeld != 61 || totalHeld > maxSubtaskProcesses(8, base) {
		t.Fatalf("held slots = %d, want bounded by %d", totalHeld, maxSubtaskProcesses(8, base))
	}

	// Releasing one slot at a depth lets exactly one new worker start.
	owner := owners[0]
	b.releasePipe(owner, 2)
	if err := b.acquirePipe(ctx, owner, nil, 2, base); err != nil {
		t.Fatalf("re-acquire after release: %v", err)
	}

	// Closing a top-level child subtree reclaims every nested slot it held.
	b.closePipeOwner(owners[1], nil) // depth 3 owner holds 4 slots
	for i := 0; i < 4; i++ {
		fresh := fmt.Sprintf("fresh-depth-3-%d", i)
		if err := b.acquirePipe(ctx, fresh, nil, 3, base); err != nil {
			t.Fatalf("acquire depth 3 after reclaim %d: %v", i, err)
		}
	}
	short, cancel = context.WithTimeout(ctx, 100*time.Millisecond)
	defer cancel()
	if err := b.acquirePipe(short, "overflow-depth-3", nil, 3, base); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("depth 3 cap drifted after reclaim: err=%v, want deadline exceeded", err)
	}

	for _, release := range localReleases {
		release()
	}
}

// TestSubtaskSlotBrokerConcurrentWaitersStillBounded hammers the broker with
// many concurrent waiters at every depth; accepted tokens must never exceed
// the per-depth caps and waiters must unblock as holders release.
func TestSubtaskSlotBrokerConcurrentWaitersStillBounded(t *testing.T) {
	b := &subtaskSlotBroker{}
	const base = 32
	ctx := context.Background()
	owner := "concurrent-owner"

	var held atomic.Int64
	var mu sync.Mutex
	releases := map[int][]func(){}
	var wg sync.WaitGroup
	for depth := 2; depth <= 8; depth++ {
		for i := 0; i < 10; i++ {
			wg.Add(1)
			go func(depth int) {
				defer wg.Done()
				wctx, cancel := context.WithTimeout(ctx, 200*time.Millisecond)
				defer cancel()
				if err := b.acquirePipe(wctx, owner, nil, depth, base); err != nil {
					return // pool full within deadline
				}
				held.Add(1)
				mu.Lock()
				releases[depth] = append(releases[depth], func() { b.releasePipe(owner, depth) })
				mu.Unlock()
			}(depth)
		}
	}
	wg.Wait()
	var want int64
	for _, cap := range []int{4, 4, 4, 4, 4, 4, 4} {
		want += int64(cap)
	}
	if got := held.Load(); got != want {
		t.Fatalf("concurrently held nested slots = %d, want %d (7 depths * 4)", got, want)
	}
	// All waiters have returned after releasing; pools are drained and reusable.
	for depth := 2; depth <= 8; depth++ {
		for _, release := range releases[depth] {
			release()
		}
		for i := 0; i < 4; i++ {
			if err := b.acquirePipe(ctx, owner, nil, depth, base); err != nil {
				t.Fatalf("depth %d reacquire %d after drain: %v", depth, i, err)
			}
		}
	}
	b.closePipeOwner(owner, nil)
	for depth := 2; depth <= 8; depth++ {
		for i := 0; i < 4; i++ {
			fresh := fmt.Sprintf("fresh-after-close-%d-%d", depth, i)
			if err := b.acquirePipe(ctx, fresh, nil, depth, base); err != nil {
				t.Fatalf("depth %d acquire after owner close: %v", depth, err)
			}
		}
	}
}
