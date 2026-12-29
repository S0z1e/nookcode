package agent

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"nook/internal/llm"
)

// Depth-3 provider requests cross an intermediate worker's relay hub. Lane,
// reviewer and slot ownership must survive that hop back to the root.
func TestNestedDelegateDepthThreeRetainsFullForegroundChain(t *testing.T) {
	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("d3-child", "delegate", `{"task":"depth2 task","context":"","profile":"explore"}`)
		case 1:
			return 200, toolCallSSE("d3-grand", "delegate", `{"task":"depth3 task","context":"","profile":"explore"}`)
		case 2:
			return 200, toolCallSSE("d3-great", "delegate", `{"task":"depth4 task","context":"","profile":"explore"}`)
		case 3:
			return 200, textSSE("great answer")
		case 4:
			if !strings.Contains(req.body, "great answer") {
				t.Errorf("depth-2 grandchild missing great answer")
			}
			return 200, textSSE("grand summary")
		case 5:
			if !strings.Contains(req.body, "grand summary") {
				t.Errorf("depth-1 child missing grand summary")
			}
			return 200, textSSE("child summary")
		case 6:
			if !strings.Contains(req.body, "child summary") {
				t.Errorf("root missing child summary")
			}
			return 200, textSSE("root depth3 done")
		default:
			t.Errorf("unexpected request %d", i)
			return 500, "{}"
		}
	})
	c := subtaskConfig(t)
	c.SubtaskMaxDepth = 3
	c.Client = defaultHTTPClient(srv.URL)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	ans, _, err := c.Run(ctx, []llm.Message{{Role: "user", Content: "start depth3"}})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if ans != "root depth3 done" {
		t.Fatalf("answer = %q", ans)
	}
}

// Promotion moves a foreground child into the background accounting while it
// keeps the depth-1 process slot it already owns. With backgroundLimit 1 the
// pool has two tokens: the promoted child and one new foreground child must
// coexist; a third process is refused.
func TestPromotedForegroundKeepsDepthOneSlotAndDoesNotBlockNextForeground(t *testing.T) {
	oldPoll := foregroundSteerPoll
	foregroundSteerPoll = 10 * time.Millisecond
	t.Cleanup(func() { foregroundSteerPoll = oldPoll })

	cfg := &Config{MaxBackgroundSubtasks: 1}
	ctx := context.Background()
	releasePromoted, err := cfg.subtaskSlots.acquireLocal(ctx, cfg.backgroundLimit())
	if err != nil {
		t.Fatalf("foreground slot: %v", err)
	}
	defer releasePromoted()
	inv := llm.ToolInvocation{ID: "inv-promote-slot", ToolCallID: "tc-promote-slot"}
	cfg.activeSubtasks.start(ctx, SubtaskStatus{InvocationID: inv.ID, ToolCallID: inv.ToolCallID, Background: false}, time.Time{})
	d := &delegation{parent: cfg, inv: inv, posts: cfg.providerRelays.slots(false, cfg.backgroundLimit())}
	doneCh := make(chan subtaskCompletion, 1)
	if !cfg.promoteRunningSubtask(d, doneCh) {
		t.Fatal("foreground child was not promoted")
	}
	defer cfg.activeSubtasks.finish(inv.ID)
	if cfg.backgroundPending() != 1 {
		t.Fatalf("backgroundPending = %d, want 1", cfg.backgroundPending())
	}
	short, cancel := context.WithTimeout(ctx, 200*time.Millisecond)
	defer cancel()
	releaseNext, err := cfg.subtaskSlots.acquireLocal(short, cfg.backgroundLimit())
	if err != nil {
		t.Fatalf("promoted foreground child blocked the next foreground process: %v", err)
	}
	defer releaseNext()
	short2, cancel2 := context.WithTimeout(ctx, 80*time.Millisecond)
	defer cancel2()
	if _, err := cfg.subtaskSlots.acquireLocal(short2, cfg.backgroundLimit()); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("depth-1 pool exceeded B+1 after promotion: %v", err)
	}
}
