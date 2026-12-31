package agent

import (
	"context"
	"encoding/json"
	"io"
	"strings"
	"testing"
	"time"

	"nook/internal/llm"
	"nook/internal/session"
)

func TestSteerSubtaskAndLastActivityAt(t *testing.T) {
	var cfg Config
	if cfg.SteerSubtask("missing", "update") {
		t.Fatal("SteerSubtask must return false for unknown invocation ID")
	}

	ctx := cfg.activeSubtasks.start(context.Background(), SubtaskStatus{
		InvocationID: "inv-1",
		ToolCallID:   "tc-1",
		Transcript:   "/tmp/t.jsonl",
		Background:   true,
	}, time.Time{})
	defer func() { _ = ctx.Err() }()

	if cfg.SteerSubtask("inv-1", "   ") {
		t.Fatal("SteerSubtask must reject blank messages")
	}
	list := cfg.Subtasks()
	if len(list) != 1 || list[0].LastActivityAt.IsZero() {
		t.Fatalf("expected non-zero LastActivityAt, got %+v", list)
	}
	initial := list[0].LastActivityAt

	time.Sleep(5 * time.Millisecond)
	cfg.activeSubtasks.touch("inv-1")
	after := cfg.Subtasks()[0].LastActivityAt
	if !after.After(initial) {
		t.Fatalf("expected LastActivityAt to advance: before=%v after=%v", initial, after)
	}

	if !cfg.SteerSubtask("inv-1", "focus on tests") {
		t.Fatal("expected SteerSubtask to succeed for running subtask")
	}
	ch := cfg.activeSubtasks.steerChannel("inv-1")
	select {
	case got := <-ch:
		if got.Text != "focus on tests" || !got.User {
			t.Fatalf("steer = %+v, want user %q", got, "focus on tests")
		}
	default:
		t.Fatal("expected steer message in channel")
	}

	// Queue bound check.
	cfg.activeSubtasks.ackSteers("inv-1", 1)
	for range subtaskSteerQueueSize {
		if !cfg.SteerSubtask("inv-1", "x") {
			t.Fatal("expected queue to accept up to capacity")
		}
	}
	if cfg.SteerSubtask("inv-1", "overflow") {
		t.Fatal("expected SteerSubtask to return false when queue is full")
	}

	cfg.activeSubtasks.finish("inv-1")
	if cfg.SteerSubtask("inv-1", "too late") {
		t.Fatal("SteerSubtask must return false after finish")
	}
	cfg.activeSubtasks.remove("inv-1")
}

func TestSubtaskPromptsRequireStructuredReports(t *testing.T) {
	for _, defs := range [][]llm.ToolDef{nil, ToolDefs()} {
		inv := investigationPrompt(investigationTools(defs))
		for _, needle := range []string{"confirmed facts", "unconfirmed", "suggested edits"} {
			if !strings.Contains(inv, needle) {
				t.Fatalf("investigationPrompt missing %q: %s", needle, inv)
			}
		}
		wr := writableSubtaskPrompt(writableSubtaskTools(defs))
		for _, needle := range []string{"changes made", "verification run", "not verified", "remaining risks"} {
			if !strings.Contains(wr, needle) {
				t.Fatalf("writableSubtaskPrompt missing %q: %s", needle, wr)
			}
		}
		rv := reviewerPrompt(reviewerTools(defs))
		for name, prompt := range map[string]string{"investigation": inv, "writable": wr, "reviewer": rv} {
			for _, needle := range []string{"started fresh", "final answer", "[done]", "[partial]", "[blocked] <reason>"} {
				if !strings.Contains(prompt, needle) {
					t.Fatalf("%s prompt (%d tools) missing %q: %s", name, len(defs), needle, prompt)
				}
			}
			if hasSteps := strings.Contains(prompt, "Steps are limited"); hasSteps != (len(defs) > 0) {
				t.Fatalf("%s prompt (%d tools) step hint = %t: %s", name, len(defs), hasSteps, prompt)
			}
		}
	}
}

func TestInvestigationPeerSteerQueue(t *testing.T) {
	var p investigationPeer
	p.queueSteer(steerMessage{Text: "first"})
	p.queueSteer(steerMessage{Text: "second"})
	got := p.takeSteers()
	if len(got) != 2 || got[0].Text != "first" || got[1].Text != "second" {
		t.Fatalf("takeSteers() = %v, want [first second]", got)
	}
	if again := p.takeSteers(); len(again) != 0 {
		t.Fatalf("expected drained queue, got %v", again)
	}
}

func TestInvestigationHostForwardsSteerFrame(t *testing.T) {
	inR, inW := io.Pipe()
	outR, outW := io.Pipe()
	defer inR.Close()
	defer inW.Close()
	defer outR.Close()
	defer outW.Close()

	steerCh := make(chan steerMessage, 1)
	steerCh <- steerMessage{Text: "check error path"}
	h := investigationHost{invID: "inv-steer", steer: steerCh}

	done := make(chan investigationResult, 1)
	go func() {
		done <- h.serve(context.Background(), inR, json.NewEncoder(outW))
	}()

	var reply investigationReply
	if err := json.NewDecoder(outR).Decode(&reply); err != nil {
		t.Fatalf("decode steer frame: %v", err)
	}
	if reply.Steer == nil || reply.Steer.Text != "check error path" || reply.Cancel {
		t.Fatalf("unexpected reply frame: %+v", reply)
	}

	if err := json.NewEncoder(inW).Encode(investigationRequest{
		Kind:   "finished",
		Result: &investigationResult{Report: session.SubtaskResult{Status: "completed", Result: "ok"}},
	}); err != nil {
		t.Fatalf("encode finished: %v", err)
	}
	res := <-done
	if res.Report.Status != "completed" {
		t.Fatalf("unexpected result: %+v", res)
	}
}
