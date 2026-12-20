package rpc

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestToolEndCarriesDetailAndCount(t *testing.T) {
	d, _, _, _ := startTestDriver(t, "auto", []fakeStep{
		{kind: "tool", tool: "grep", args: map[string]any{"pattern": "theta"}},
		{kind: "tool", tool: "write", args: map[string]any{"path": "u.txt", "content": "theta\n"}},
		{kind: "text", text: "Done."},
	})
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "grep theta then write it to u.txt"})
	d.waitFor("response", 5*time.Second)
	d.waitFor("turn_started", 5*time.Second)
	if ev := d.waitFor("tool_start", 5*time.Second); ev["tool"] != "grep" {
		t.Fatalf("first tool = %v, want grep", ev["tool"])
	}
	if ev := d.waitFor("tool_end", 5*time.Second); ev["count"] != float64(1) {
		t.Fatalf("grep tool_end count = %v, want 1", ev["count"])
	}
	if ev := d.waitFor("tool_start", 5*time.Second); ev["tool"] != "write" {
		t.Fatalf("second tool = %v, want write", ev["tool"])
	}
	if ev := d.waitFor("tool_end", 5*time.Second); ev["detail"] != "theta\n" {
		t.Fatalf("write tool_end detail = %v, want the written content", ev["detail"])
	}
	if settled := d.waitFor("agent_settled", 10*time.Second); settled["error"] != nil {
		t.Fatalf("settled with error: %v", settled["error"])
	}
	d.quit(t)
}

func TestGrepToolEndMarksIncompleteCount(t *testing.T) {
	a, runner, root := setupTestApp(t, "auto", []fakeStep{
		{kind: "tool", tool: "grep", args: map[string]any{"pattern": "MATCH", "maxMatches": 10}},
		{kind: "text", text: "Done."},
	})
	if err := os.WriteFile(filepath.Join(root, "many.txt"), []byte(strings.Repeat("MATCH payload\n", 150000)), 0600); err != nil {
		t.Fatal(err)
	}
	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "find MATCH"})
	d.waitFor("response", 5*time.Second)
	ev := d.waitFor("tool_end", 5*time.Second)
	if ev["error"] != nil || ev["truncated"] != true || ev["count_lower_bound"] != true || ev["count"].(float64) < 10 || !strings.Contains(ev["output"].(string), "at least") {
		t.Fatalf("incomplete grep count misreported: %v", ev)
	}
	d.waitFor("agent_settled", 10*time.Second)
	d.quit(t)
}

func TestBasicTurnAuto(t *testing.T) {
	d, _, root, ready := startTestDriver(t, "auto", []fakeStep{
		{kind: "tool", tool: "read", args: map[string]any{"path": "t.txt"}},
		{kind: "tool", tool: "write", args: map[string]any{"path": "u.txt", "content": "theta\n"}},
		{kind: "text", text: "Done."},
	})
	if ready["protocol"] != float64(1) {
		t.Fatalf("ready protocol = %v, want 1", ready["protocol"])
	}
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "Read t.txt and write its content to u.txt"})
	resp := d.waitFor("response", 5*time.Second)
	if resp["id"] != "p1" || resp["type"] != "response" {
		t.Fatalf("prompt response = %v", resp)
	}
	if data, _ := resp["data"].(map[string]any); data["disposition"] != "started" {
		t.Fatalf("disposition = %v, want started", data["disposition"])
	}
	d.waitFor("turn_started", 5*time.Second)
	ev := d.waitFor("tool_start", 5*time.Second)
	if ev["tool"] != "read" {
		t.Fatalf("first tool = %v, want read", ev["tool"])
	}
	d.waitFor("tool_end", 5*time.Second)
	ev = d.waitFor("tool_start", 5*time.Second)
	if ev["tool"] != "write" {
		t.Fatalf("second tool = %v, want write", ev["tool"])
	}
	d.waitFor("tool_end", 5*time.Second)
	settled := d.waitFor("agent_settled", 10*time.Second)
	if settled["error"] != nil {
		t.Fatalf("settled with error: %v", settled["error"])
	}
	usage, _ := settled["usage"].(map[string]any)
	if usage["total"] != float64(45) {
		t.Fatalf("settled usage total = %v, want 45 (3 steps x 15)", usage["total"])
	}
	if settled["text"] == nil || !strings.Contains(settled["text"].(string), "Done") {
		t.Fatalf("settled text = %v, want it to contain Done", settled["text"])
	}
	content, err := os.ReadFile(filepath.Join(root, "u.txt"))
	if err != nil || string(content) != "theta\n" {
		t.Fatalf("u.txt = %q, err = %v", content, err)
	}
	d.send(map[string]any{"id": "s1", "type": "get_state"})
	resp = d.waitFor("response", 5*time.Second)
	data, _ := resp["data"].(map[string]any)
	if data["turns"] != float64(1) || data["streaming"] != false {
		t.Fatalf("get_state = %v, want turns 1, streaming false", data)
	}
	d.quit(t)
}

func TestGraceTextReachesSettled(t *testing.T) {
	a, runner, _ := setupTestApp(t, "auto", []fakeStep{
		{kind: "tool", tool: "read", args: map[string]any{"path": "t.txt"}},
		{kind: "text", text: "best effort summary"},
	})
	a.Cfg.MaxSteps = 1
	d := startDriver(t, a, runner)
	d.waitFor("ready", 5*time.Second)
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "Read t.txt, then summarise it"})
	d.waitFor("response", 5*time.Second)
	d.waitFor("turn_started", 5*time.Second)
	settled := d.waitFor("agent_settled", 10*time.Second)
	if settled["reason"] != "max_turns" {
		t.Fatalf("settled reason = %v, want max_turns", settled["reason"])
	}
	if settled["error"] == nil {
		t.Fatalf("settled error = nil, want the step-cap error")
	}
	if settled["text"] == nil || !strings.Contains(settled["text"].(string), "best effort summary") {
		t.Fatalf("settled text = %v, want it to contain the grace summary", settled["text"])
	}
	d.quit(t)
}

func TestAbortAndSurvive(t *testing.T) {
	d, _, _, _ := startTestDriver(t, "auto", []fakeStep{
		{kind: "text", text: "slow reply", delay: 3 * time.Second},
		{kind: "text", text: "fast reply"},
	})
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "Say something slow"})
	d.waitFor("response", 5*time.Second)
	d.waitFor("turn_started", 5*time.Second)
	time.Sleep(500 * time.Millisecond)
	d.send(map[string]any{"id": "ab1", "type": "abort"})
	resp := d.waitFor("response", 10*time.Second)
	if data, _ := resp["data"].(map[string]any); data["aborted"] != true {
		t.Fatalf("abort response = %v, want aborted true", resp)
	}
	settled := d.waitFor("agent_settled", 10*time.Second)
	if settled["aborted"] != true {
		t.Fatalf("settled aborted = %v, want true", settled["aborted"])
	}
	if settled["reason"] != "abort" {
		t.Fatalf("settled reason = %v, want abort", settled["reason"])
	}
	if settled["error"] != nil {
		t.Fatalf("aborted turn settled with error: %v", settled["error"])
	}
	d.send(map[string]any{"id": "p2", "type": "prompt", "message": "Say something fast"})
	d.waitFor("response", 5*time.Second)
	settled = d.waitFor("agent_settled", 10*time.Second)
	if settled["aborted"] == true || settled["error"] != nil {
		t.Fatalf("second turn settled badly: %v", settled)
	}
	if settled["reason"] != "end_turn" {
		t.Fatalf("second turn reason = %v, want end_turn", settled["reason"])
	}
	if settled["text"] == nil || !strings.Contains(settled["text"].(string), "fast") {
		t.Fatalf("second turn text = %v, want it to contain fast", settled["text"])
	}
	d.quit(t)
}

func TestQueuedPrompt(t *testing.T) {
	d, _, _, _ := startTestDriver(t, "auto", []fakeStep{
		{kind: "text", text: "first reply", delay: 1500 * time.Millisecond},
		{kind: "text", text: "second reply"},
	})
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "First task"})
	resp := d.waitFor("response", 5*time.Second)
	if data, _ := resp["data"].(map[string]any); data["disposition"] != "started" {
		t.Fatalf("first prompt disposition = %v, want started", data["disposition"])
	}
	d.send(map[string]any{"id": "p2", "type": "prompt", "message": "Second task"})
	resp = d.waitFor("response", 5*time.Second)
	if data, _ := resp["data"].(map[string]any); data["disposition"] != "queued" {
		t.Fatalf("second prompt disposition = %v, want queued", data["disposition"])
	}
	first := d.waitFor("agent_settled", 10*time.Second)
	if first["text"] == nil || !strings.Contains(first["text"].(string), "first") {
		t.Fatalf("first settled text = %v", first["text"])
	}
	second := d.waitFor("agent_settled", 10*time.Second)
	if second["text"] == nil || !strings.Contains(second["text"].(string), "second") {
		t.Fatalf("second settled text = %v", second["text"])
	}
	d.quit(t)
}

func TestClearQueueDropsQueuedPrompt(t *testing.T) {
	d, _, _, _ := startTestDriver(t, "auto", []fakeStep{
		{kind: "text", text: "first reply", delay: 1500 * time.Millisecond},
		{kind: "text", text: "second reply"},
		{kind: "text", text: "third reply"},
	})
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "First task"})
	resp := d.waitFor("response", 5*time.Second)
	if data, _ := resp["data"].(map[string]any); data["disposition"] != "started" {
		t.Fatalf("first prompt disposition = %v, want started", data["disposition"])
	}
	for _, id := range []string{"p2", "p2b"} {
		d.send(map[string]any{"id": id, "type": "prompt", "message": "Queued task " + id})
		resp = d.waitFor("response", 5*time.Second)
		if data, _ := resp["data"].(map[string]any); data["disposition"] != "queued" {
			t.Fatalf("prompt %s disposition = %v, want queued", id, data["disposition"])
		}
	}
	d.send(map[string]any{"id": "cx", "type": "prompt", "message": "/compact"})
	d.send(map[string]any{"id": "cq", "type": "clear_queue"})
	cq := d.waitForResponse("cq", 5*time.Second)
	if data, _ := cq["data"].(map[string]any); data["cleared"] != float64(2) {
		t.Fatalf("clear_queue cleared = %v, want 2", data["cleared"])
	}
	first := d.waitFor("agent_settled", 10*time.Second)
	if first["text"] == nil || !strings.Contains(first["text"].(string), "first") {
		t.Fatalf("first settled text = %v", first["text"])
	}
	cx := d.waitForResponse("cx", 10*time.Second)
	if cx["type"] != "response" {
		t.Fatalf("compact reply = %v, want a response", cx)
	}
	d.noSettledWithin(3 * time.Second)
	d.send(map[string]any{"id": "p3", "type": "prompt", "message": "Third task"})
	resp = d.waitFor("response", 5*time.Second)
	if data, _ := resp["data"].(map[string]any); data["disposition"] != "started" {
		t.Fatalf("prompt after clear disposition = %v, want started", data["disposition"])
	}
	third := d.waitFor("agent_settled", 10*time.Second)
	if third["text"] == nil || !strings.Contains(third["text"].(string), "third") {
		t.Fatalf("third settled text = %v", third["text"])
	}
	d.quit(t)
}

func TestClearQueueEmptyLeavesRunningTurn(t *testing.T) {
	d, _, _, _ := startTestDriver(t, "auto", []fakeStep{
		{kind: "text", text: "only reply", delay: 1500 * time.Millisecond},
	})
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "Only task"})
	resp := d.waitFor("response", 5*time.Second)
	if data, _ := resp["data"].(map[string]any); data["disposition"] != "started" {
		t.Fatalf("prompt disposition = %v, want started", data["disposition"])
	}
	d.send(map[string]any{"id": "cq", "type": "clear_queue"})
	cq := d.waitForResponse("cq", 5*time.Second)
	if data, _ := cq["data"].(map[string]any); data["cleared"] != float64(0) {
		t.Fatalf("clear_queue cleared = %v, want 0", data["cleared"])
	}
	settled := d.waitFor("agent_settled", 10*time.Second)
	if settled["text"] == nil || !strings.Contains(settled["text"].(string), "only") {
		t.Fatalf("settled text = %v", settled["text"])
	}
	d.quit(t)
}
