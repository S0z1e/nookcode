package agent

import (
	"context"
	"sync/atomic"
	"testing"
	"time"

	"nook/internal/llm"
	"nook/internal/session"
)

func TestPromoteRunningSubtaskOnPendingSteering(t *testing.T) {
	oldPoll := foregroundSteerPoll
	foregroundSteerPoll = 10 * time.Millisecond
	t.Cleanup(func() { foregroundSteerPoll = oldPoll })

	var pendingSteer atomic.Bool
	var cfg Config
	cfg.HasPendingSteering = pendingSteer.Load

	inv := llm.ToolInvocation{ID: "inv-promote", ToolCallID: "tc-promote"}
	cfg.activeSubtasks.start(context.Background(), SubtaskStatus{
		InvocationID: inv.ID,
		ToolCallID:   inv.ToolCallID,
		Transcript:   "/tmp/promote.jsonl",
		Background:   false,
	}, time.Time{})

	d := &delegation{parent: &cfg, inv: inv}
	doneCh := make(chan subtaskCompletion, 1)

	// Not ready yet, no steering -> stays foreground until steering arrives.
	promoted := make(chan bool, 1)
	go func() {
		// Mirror waitForeground's promotion path against a controlled doneCh.
		tick := time.NewTicker(foregroundSteerPoll)
		defer tick.Stop()
		for {
			select {
			case <-doneCh:
				promoted <- false
				return
			case <-tick.C:
				if !cfg.HasPendingSteering() {
					continue
				}
				select {
				case <-doneCh:
					promoted <- false
					return
				default:
				}
				if cfg.promoteRunningSubtask(d, doneCh, "test") {
					promoted <- true
					return
				}
			}
		}
	}()

	time.Sleep(25 * time.Millisecond)
	pendingSteer.Store(true)

	select {
	case wasPromoted := <-promoted:
		if !wasPromoted {
			t.Fatal("expected foreground subtask to promote on pending steering")
		}
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for promotion")
	}

	if cfg.backgroundPending() != 1 {
		t.Fatalf("backgroundPending = %d, want 1", cfg.backgroundPending())
	}
	st := cfg.Subtasks()
	if len(st) != 1 || !st[0].Background {
		t.Fatalf("expected active subtask marked Background=true, got %+v", st)
	}

	// Finish the promoted subtask and ensure settleBackgroundSubtasks joins it once.
	cfg.activeSubtasks.finish(inv.ID)
	doneCh <- subtaskCompletion{
		callID:    inv.ToolCallID,
		finalized: true,
		report:    session.SubtaskResult{InvocationID: inv.ID, Status: "completed", Result: "done", Transcript: "/tmp/promote.jsonl"},
		usage:     llm.Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
	}
	cfg.settleBackgroundSubtasks(nil)
	if cfg.backgroundPending() != 0 {
		t.Fatalf("backgroundPending after settle = %d, want 0", cfg.backgroundPending())
	}
	if len(cfg.Subtasks()) != 0 {
		t.Fatalf("expected activeSubtasks empty after settle, got %+v", cfg.Subtasks())
	}
	if cfg.background.usage.TotalTokens != 15 {
		t.Fatalf("background usage = %+v, want TotalTokens=15", cfg.background.usage)
	}
}

func TestPromoteRefusedWhenBackgroundSlotsFull(t *testing.T) {
	var cfg Config
	cfg.background = &backgroundSubtasks{
		done:    make(chan subtaskCompletion, maxBackgroundSubtasks),
		pending: maxBackgroundSubtasks,
	}
	inv := llm.ToolInvocation{ID: "inv-full", ToolCallID: "tc-full"}
	cfg.activeSubtasks.start(context.Background(), SubtaskStatus{
		InvocationID: inv.ID,
		ToolCallID:   inv.ToolCallID,
		Background:   false,
	}, time.Time{})
	defer cfg.activeSubtasks.remove(inv.ID)
	defer cfg.activeSubtasks.finish(inv.ID)

	doneCh := make(chan subtaskCompletion, 1)
	if cfg.promoteRunningSubtask(&delegation{parent: &cfg, inv: inv}, doneCh, "test") {
		t.Fatal("expected promoteRunningSubtask to refuse when background slots are full")
	}
	st := cfg.Subtasks()
	if len(st) != 1 || st[0].Background {
		t.Fatalf("subtask should remain foreground, got %+v", st)
	}
}

func TestPromoteRefusedWhenAlreadyFinished(t *testing.T) {
	var cfg Config
	inv := llm.ToolInvocation{ID: "inv-done", ToolCallID: "tc-done"}
	cfg.activeSubtasks.start(context.Background(), SubtaskStatus{
		InvocationID: inv.ID,
		ToolCallID:   inv.ToolCallID,
		Background:   false,
	}, time.Time{})
	defer cfg.activeSubtasks.remove(inv.ID)
	cfg.activeSubtasks.finish(inv.ID)

	doneCh := make(chan subtaskCompletion, 1)
	if cfg.promoteRunningSubtask(&delegation{parent: &cfg, inv: inv}, doneCh, "test") {
		t.Fatal("expected promoteRunningSubtask to refuse after finish")
	}
}

func TestProviderRelaySlotsSeparateCaps(t *testing.T) {
	var slots providerRelaySlots
	fg := slots.slots(false, 0)
	bg := slots.slots(true, 0)
	if fg == bg {
		t.Fatal("expected foreground and background relays to use separate slot pools")
	}
	if cap(fg) != 1 {
		t.Fatalf("foreground pool capacity = %d, want 1", cap(fg))
	}
	if cap(bg) != maxBackgroundSubtasks {
		t.Fatalf("background pool capacity = %d, want %d", cap(bg), maxBackgroundSubtasks)
	}
	for range cap(bg) {
		bg <- struct{}{}
	}
	select {
	case bg <- struct{}{}:
		t.Fatal("expected background pool to block past capacity")
	default:
	}
	for range cap(bg) {
		<-bg
	}
}
