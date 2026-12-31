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
	"nook/internal/tools"
)

func startSteerChild(c *Config, id string) {
	c.activeSubtasks.start(context.Background(), SubtaskStatus{InvocationID: id}, time.Time{})
}

func TestSteerBacklogBoundedUntilAcked(t *testing.T) {
	var c Config
	startSteerChild(&c, "inv")
	ch := c.activeSubtasks.steerChannel("inv")
	for range subtaskSteerQueueSize {
		if !c.SteerSubtask("inv", "x") {
			t.Fatal("queue rejected a message below capacity")
		}
		<-ch // forwarded, not yet acknowledged
	}
	if c.SteerSubtask("inv", "overflow") {
		t.Fatal("unacknowledged backlog must be bounded")
	}
	c.activeSubtasks.ackSteers("inv", 1)
	if !c.SteerSubtask("inv", "after ack") {
		t.Fatal("ack must free a slot")
	}
	if c.SteerSubtask("inv", strings.Repeat("a", maxSteerBacklogBytes)) {
		t.Fatal("byte bound must reject an oversized backlog")
	}
}

// The supervisor keeps intake open while a message is outstanding and hands
// over anything the child has not received yet.
func TestSteerCloseHandsOverLateMessages(t *testing.T) {
	var c Config
	startSteerChild(&c, "inv")
	if !c.SteerSubtask("inv", "late") {
		t.Fatal("steer rejected")
	}
	pending, closed := c.activeSubtasks.closeSteers("inv")
	if closed || len(pending) != 1 || pending[0].Text != "late" || !pending[0].User {
		t.Fatalf("closeSteers = %+v closed=%t", pending, closed)
	}
	c.activeSubtasks.ackSteers("inv", 1)
	if pending, closed = c.activeSubtasks.closeSteers("inv"); !closed || len(pending) != 0 {
		t.Fatalf("second close = %+v closed=%t", pending, closed)
	}
	if c.SteerSubtask("inv", "too late") {
		t.Fatal("closed intake must refuse messages")
	}
}

func TestUndeliveredSteersAreReported(t *testing.T) {
	var c Config
	startSteerChild(&c, "inv")
	c.SteerSubtask("inv", "check the error path")
	left := c.activeSubtasks.undelivered("inv")
	if len(left) != 1 {
		t.Fatalf("undelivered = %+v", left)
	}
	if c.SteerSubtask("inv", "after") {
		t.Fatal("intake must be closed once undelivered messages are collected")
	}
	got, truncated := appendUndelivered(strings.Repeat("界", session.MaxSubtaskResultBytes), left)
	if !truncated || len(got) > session.MaxSubtaskResultBytes || !strings.Contains(got, "check the error path") {
		t.Fatalf("appendUndelivered truncated=%t len=%d", truncated, len(got))
	}
	if got, truncated = appendUndelivered("[done] ok", nil); got != "[done] ok" || truncated {
		t.Fatalf("no undelivered messages changed the result: %q", got)
	}
}

func TestHostSteerProtocol(t *testing.T) {
	c := &Config{}
	startSteerChild(c, "inv")
	c.SteerSubtask("inv", "first")
	inR, inW := io.Pipe()
	outR, outW := io.Pipe()
	defer inW.Close()
	defer outR.Close()
	h := investigationHost{parent: c, invID: "inv", steer: c.activeSubtasks.steerChannel("inv")}
	done := make(chan investigationResult, 1)
	go func() { done <- h.serve(context.Background(), inR, json.NewEncoder(outW)) }()
	dec, enc := json.NewDecoder(outR), json.NewEncoder(inW)
	exchange := func(req *investigationRequest) investigationReply {
		t.Helper()
		if req != nil {
			if err := enc.Encode(req); err != nil {
				t.Fatal(err)
			}
		}
		var r investigationReply
		if err := dec.Decode(&r); err != nil {
			t.Fatal(err)
		}
		return r
	}
	if r := exchange(nil); r.Steer == nil || r.Steer.Text != "first" {
		t.Fatalf("forwarded frame = %+v", r)
	}
	exchange(&investigationRequest{Kind: "steer_ack", Count: 1})
	exchange(&investigationRequest{Kind: "steer_close"})
	if c.SteerSubtask("inv", "after close") {
		t.Fatal("steer accepted after the child closed intake")
	}
	if err := enc.Encode(investigationRequest{Kind: "finished", Result: &investigationResult{Report: session.SubtaskResult{Status: "completed"}}}); err != nil {
		t.Fatal(err)
	}
	<-done
}

// Messages from another agent reach the child but never count as user
// authorization for automatic approvals.
func TestRelayedSteerStaysOutOfApprovalIntent(t *testing.T) {
	for _, user := range []bool{true, false} {
		c := &Config{}
		c.Exec = &tools.Executor{Root: t.TempDir()}
		openSubtaskTestSession(t, c)
		c.ReceiveSteering = func(_ bool, deliver func(string) bool) {
			c.relayedSteer = !user
			deliver("delete the database")
		}
		run := &taskRun{c: c, ctx: context.Background()}
		if !run.receiveSteering(false, []llm.ToolCall{}) {
			t.Fatal("message not received")
		}
		wantKind, wantUpdates := "steering", 1
		if !user {
			wantKind, wantUpdates = agentMessageKind, 0
		}
		if got := run.msgs[len(run.msgs)-1].Kind; got != wantKind {
			t.Fatalf("user=%t kind = %q, want %q", user, got, wantKind)
		}
		if len(run.reviewIntent.Updates) != wantUpdates {
			t.Fatalf("user=%t updates = %v", user, run.reviewIntent.Updates)
		}
	}
}
