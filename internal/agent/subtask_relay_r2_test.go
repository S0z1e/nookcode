package agent

import (
	"context"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"nook/internal/llm"
	"nook/internal/tools"
)

func defaultHTTPClient(base string) *llm.Client {
	// No HTTP client: production uses llm.Client's default transport.
	return &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: base, MaxTokens: 128}
}

// The production default (Client.HTTP == nil) must still reserve a foreground
// relay slot at the root supervisor before the child's provider POST is sent.
func TestDefaultHTTPForegroundChildRelayRespectsForegroundSlot(t *testing.T) {
	var rootPhase1Calls, rootPhase2Calls, childHits atomic.Int32
	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		isRoot := strings.Contains(req.body, `"name":"delegate"`)
		switch {
		case isRoot && strings.Contains(req.body, "root-phase1"):
			n := rootPhase1Calls.Add(1)
			if n == 1 {
				return 200, toolCallSSE("d-p1", tools.DelegateTool, `{"task":"phase1-child","context":"","profile":"explore"}`)
			}
			return 200, textSSE("root phase1 done")
		case isRoot && strings.Contains(req.body, "root-phase2"):
			n := rootPhase2Calls.Add(1)
			if n == 1 {
				return 200, toolCallSSE("d-p2", tools.DelegateTool, `{"task":"phase2-child","context":"","profile":"explore"}`)
			}
			if !strings.Contains(req.body, "phase2 child answer") {
				t.Errorf("phase2 root request missing child answer")
			}
			return 200, textSSE("root phase2 done")
		}
		childHits.Add(1)
		if strings.Contains(req.body, "phase2-child") {
			return 200, textSSE("phase2 child answer")
		}
		return 200, textSSE("phase1 child answer")
	})

	c := subtaskConfig(t)
	c.SubtaskMaxDepth = 1
	c.Client = defaultHTTPClient(srv.URL)
	fg := c.providerRelays.slots(false, c.backgroundLimit())
	fg <- struct{}{}

	ctx1, cancel1 := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel1()
	ans, _, err := c.Run(ctx1, []llm.Message{{Role: "user", Content: "root-phase1"}})
	if err != nil {
		t.Fatalf("phase1 Run: %v", err)
	}
	if ans != "root phase1 done" {
		t.Fatalf("phase1 answer = %q", ans)
	}
	if childHits.Load() != 0 {
		t.Fatalf("foreground child reached provider while the only foreground relay slot was held (hits=%d)", childHits.Load())
	}
	if len(fg) != 1 {
		t.Fatalf("foreground pool occupancy changed while externally held: %d", len(fg))
	}
	<-fg

	ctx2, cancel2 := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel2()
	ans, _, err = c.Run(ctx2, []llm.Message{{Role: "user", Content: "root-phase2"}})
	if err != nil {
		t.Fatalf("phase2 Run: %v", err)
	}
	if ans != "root phase2 done" {
		t.Fatalf("phase2 answer = %q", ans)
	}
	if childHits.Load() != 1 {
		t.Fatalf("foreground child did not reach provider after slot release: hits=%d", childHits.Load())
	}
	if len(fg) != 0 {
		t.Fatalf("foreground slot leaked after phase2: %d", len(fg))
	}
}

// With the default HTTP client, background children must share the background
// relay pool's cap instead of running unbounded through the root supervisor.
func TestDefaultHTTPBackgroundChildrenRespectBackgroundRelaySlot(t *testing.T) {
	var rootCalls, childArrivals, childActive, childMax atomic.Int32
	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		if strings.Contains(req.body, `"name":"delegate"`) {
			n := rootCalls.Add(1)
			switch n {
			case 1:
				return 200, toolCallSSE("bg-1", tools.DelegateTool, `{"task":"bgchild-0","context":"","profile":"explore","background":true}`)
			case 2:
				return 200, toolCallSSE("bg-2", tools.DelegateTool, `{"task":"bgchild-1","context":"","profile":"explore","background":true}`)
			default:
				return 200, textSSE("root bg cap done")
			}
		}
		cur := childActive.Add(1)
		for {
			old := childMax.Load()
			if cur <= old || childMax.CompareAndSwap(old, cur) {
				break
			}
		}
		childArrivals.Add(1)
		time.Sleep(500 * time.Millisecond)
		childActive.Add(-1)
		return 200, textSSE("background child answer")
	})

	c := subtaskConfig(t)
	c.SubtaskMaxDepth = 1
	c.MaxBackgroundSubtasks = 2
	c.Client = defaultHTTPClient(srv.URL)
	bg := c.providerRelays.slots(true, c.backgroundLimit())
	bg <- struct{}{} // occupy one of two background relay tokens; only one child fits

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	ans, _, err := c.Run(ctx, []llm.Message{{Role: "user", Content: "root-bg-cap"}})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if ans != "root bg cap done" {
		t.Fatalf("answer = %q", ans)
	}
	if childArrivals.Load() < 1 || childMax.Load() != 1 {
		t.Fatalf("background children reaching provider: arrivals=%d maxConcurrent=%d, want at most one concurrent", childArrivals.Load(), childMax.Load())
	}
	if len(bg) != 1 {
		t.Fatalf("background relay tokens held = %d, want only the externally held token", len(bg))
	}
	<-bg
	if len(bg) != 0 {
		t.Fatalf("background relay slot leaked: %d", len(bg))
	}
}

// A depth-2 foreground chain must stay in the foreground relay pool. The
// background pool is completely occupied here, so a nested relay that used it
// would deadlock instead of finishing.
func TestNestedForegroundChainUsesForegroundRelayPool(t *testing.T) {
	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("fg-del-child", tools.DelegateTool, `{"task":"fg child task","context":"","profile":"explore"}`)
		case 1:
			return 200, toolCallSSE("fg-del-grand", tools.DelegateTool, `{"task":"fg grand task","context":"","profile":"explore"}`)
		case 2:
			return 200, textSSE("fg grand answer")
		case 3:
			if !strings.Contains(req.body, "fg grand answer") {
				t.Errorf("child did not receive grandchild answer")
			}
			return 200, textSSE("fg child summary")
		case 4:
			if !strings.Contains(req.body, "fg child summary") {
				t.Errorf("root did not receive child summary")
			}
			return 200, textSSE("fg root final")
		default:
			t.Errorf("unexpected request %d", i)
			return 500, "{}"
		}
	})
	c := subtaskConfig(t)
	c.SubtaskMaxDepth = 2
	c.Client = defaultHTTPClient(srv.URL)
	bg := c.providerRelays.slots(true, c.backgroundLimit())
	for range cap(bg) {
		bg <- struct{}{}
	}
	defer func() {
		for range cap(bg) {
			<-bg
		}
	}()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	ans, _, err := c.Run(ctx, []llm.Message{{Role: "user", Content: "start fg nested"}})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if ans != "fg root final" {
		t.Fatalf("answer = %q", ans)
	}
	if len(bg) != cap(bg) {
		t.Fatalf("foreground nested chain touched background pool: occupancy=%d cap=%d", len(bg), cap(bg))
	}
}

// A background chain keeps its descendants in the background lane. The
// foreground pool is fully occupied here, so a nested foreground grandchild
// that escaped to the foreground pool would never finish.
func TestNestedBackgroundChainUsesBackgroundRelayPool(t *testing.T) {
	var grandArrivals atomic.Int32
	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		if strings.Contains(req.body, `"name":"delegate"`) {
			if strings.Contains(req.body, "bg-nest-root") {
				if strings.Contains(req.body, "bg-nest-child") {
					return 200, textSSE("bg-nest root done")
				}
				return 200, toolCallSSE("bg-nest-child", tools.DelegateTool, `{"task":"bg-nest-child","context":"","profile":"explore","background":true}`)
			}
			// Background child (depth 1 has the delegate tool when max depth is 2):
			// spawn a foreground-flagged grandchild synchronously.
			if strings.Contains(req.body, "bg grand answer") {
				return 200, textSSE("bg-nest child done")
			}
			return 200, toolCallSSE("bg-nest-grand", tools.DelegateTool, `{"task":"bg-grand-task","context":"","profile":"explore"}`)
		}
		grandArrivals.Add(1)
		return 200, textSSE("bg grand answer")
	})
	c := subtaskConfig(t)
	c.SubtaskMaxDepth = 2
	c.MaxBackgroundSubtasks = 2
	c.Client = defaultHTTPClient(srv.URL)
	fg := c.providerRelays.slots(false, c.backgroundLimit())
	fg <- struct{}{}
	defer func() { <-fg }()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	ans, _, err := c.Run(ctx, []llm.Message{{Role: "user", Content: "bg-nest-root"}})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if ans != "bg-nest root done" {
		t.Fatalf("answer = %q", ans)
	}
	if grandArrivals.Load() != 1 {
		t.Fatalf("background nested grandchild arrivals = %d, want 1", grandArrivals.Load())
	}
	if len(fg) != 1 {
		t.Fatalf("background nested chain consumed foreground relay slot: occupancy=%d", len(fg))
	}
}

// Back-to-back foreground children on the default HTTP client must both reach
// the provider: the completed child's relay stream releases the single
// foreground slot before the next child's reservePost waits past the stop
// grace and fails with child_transport_limit.
func TestDefaultHTTPBackToBackForegroundChildren(t *testing.T) {
	var firstHits, secondHits atomic.Int32
	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		isRoot := strings.Contains(req.body, `"name":"delegate"`)
		switch {
		case isRoot && !strings.Contains(req.body, "first child answer") && !strings.Contains(req.body, "second child answer"):
			return 200, toolCallSSE("b2b-1", tools.DelegateTool, `{"task":"first child","context":"","profile":"explore"}`)
		case isRoot && strings.Contains(req.body, "first child answer") && !strings.Contains(req.body, "second child answer"):
			return 200, toolCallSSE("b2b-2", tools.DelegateTool, `{"task":"second child","context":"","profile":"explore"}`)
		case isRoot:
			if !strings.Contains(req.body, "second child answer") {
				t.Errorf("final root request missing second child answer")
			}
			return 200, textSSE("root b2b done")
		}
		if strings.Contains(req.body, "second child") {
			secondHits.Add(1)
			return 200, textSSE("second child answer")
		}
		firstHits.Add(1)
		return 200, textSSE("first child answer")
	})
	c := subtaskConfig(t)
	c.SubtaskMaxDepth = 1
	c.Client = defaultHTTPClient(srv.URL)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	ans, _, err := c.Run(ctx, []llm.Message{{Role: "user", Content: "root-b2b"}})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if ans != "root b2b done" {
		t.Fatalf("answer = %q", ans)
	}
	if firstHits.Load() != 1 || secondHits.Load() != 1 {
		t.Fatalf("back-to-back foreground child provider hits = %d/%d, want 1/1", firstHits.Load(), secondHits.Load())
	}
	if n := len(c.providerRelays.slots(false, c.backgroundLimit())); n != 0 {
		t.Fatalf("foreground relay slot leaked: %d", n)
	}
}
