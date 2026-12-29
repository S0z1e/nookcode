package agent

import (
	"fmt"
	"strings"
	"testing"

	"nook/internal/llm"
	"nook/internal/session"
)

func TestDailyToolPruningThresholdProtectionAndExemptions(t *testing.T) {
	msgs := []llm.Message{{Role: "user", Kind: "task", Content: "task"}}
	appendCall := func(id, name, content string, toolErr bool, kind string, outFile string) {
		msgs = append(msgs, llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: id, Type: "function", Function: llm.FunctionCall{Name: name, Arguments: `{}`}}}})
		m := llm.Message{Role: "tool", ToolCallID: id, Content: content, ToolError: toolErr, Kind: kind}
		if outFile != "" {
			m.Observation = &llm.ToolObservation{Tool: name, OutputFile: outFile}
		}
		msgs = append(msgs, m)
	}
	longOut := func(ch byte) string { return strings.Repeat(string(ch), 1000) }
	appendCall("err1", "bash", longOut('E'), true, "", "")                             // ToolError exempt
	appendCall("ask1", "ask_user", longOut('Q'), false, "", "")                        // ask_user exempt
	appendCall("sub1", "delegate", longOut('S'), false, session.SubtaskResultKind, "") // subtask receipt exempt
	appendCall("team1", "team_task_create", longOut('T'), false, "", "")               // team_task_* exempt
	appendCall("small1", "read", strings.Repeat("x", 500), false, "", "")              // <=600 chars untouched
	for i := 0; i < 12; i++ {
		appendCall(fmt.Sprintf("old%d", i), "read", longOut('A'+byte(i)), false, "", "") // 12 eligible old outputs -> batch savings > 8000
	}
	appendCall("out1", "bash", longOut('A'), false, "", "/tmp/full-output.log") // eligible (>600, has file)
	for i := 0; i < 24; i++ {
		appendCall(fmt.Sprintf("new%d", i), "read", longOut('b'), false, "", "")
	}
	origCopy := append([]llm.Message(nil), msgs...)
	cfg := &Config{} // nil ToolOutputPruning -> enabled by default
	view := cfg.promptView(msgs)

	checkMsg := func(callID string) llm.Message {
		for _, m := range view {
			if m.Role == "tool" && m.ToolCallID == callID {
				return m
			}
		}
		t.Fatalf("tool message %s missing in view", callID)
		return llm.Message{}
	}
	for _, id := range []string{"err1", "ask1", "sub1", "team1"} {
		if strings.Contains(checkMsg(id).Content, "cleared to save context") {
			t.Errorf("exempt %s was pruned", id)
		}
	}
	if strings.Contains(checkMsg("small1").Content, "cleared to save context") {
		t.Error("short <=600 char output was pruned")
	}
	prunedOut := checkMsg("out1").Content
	if !strings.HasPrefix(prunedOut, "[earlier tool output cleared to save context:") ||
		!strings.Contains(prunedOut, "; output file: /tmp/full-output.log]") {
		t.Fatalf("eligible old output not pruned with output file path: %q", prunedOut)
	}
	// Newest tool results within 16K char / last-8 window protected.
	for _, id := range []string{"new16", "new20", "new23"} {
		if strings.Contains(checkMsg(id).Content, "cleared to save context") {
			t.Errorf("recent protected window output %s was pruned", id)
		}
	}
	for i := range msgs {
		if msgs[i].Content != origCopy[i].Content {
			t.Fatalf("original message %d mutated by promptView", i)
		}
	}

	// Rendering again produces identical placeholder (no re-wrapping).
	view2 := cfg.promptView(msgs)
	for i := range view {
		if view[i].Content != view2[i].Content {
			t.Fatal("promptView non-deterministic across renders")
		}
	}
}

func TestDailyToolPruningBatchThresholdAndDisable(t *testing.T) {
	msgs := []llm.Message{{Role: "user", Kind: "task", Content: "task"}}
	add := func(id string, n int) {
		msgs = append(msgs,
			llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: id, Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{}`}}}},
			llm.Message{Role: "tool", ToolCallID: id, Content: strings.Repeat("a", n)})
	}
	add("old1", 1500)
	add("old2", 1500)
	for i := 0; i < 20; i++ {
		add(fmt.Sprintf("n%d", i), 1000)
	}
	cfg := &Config{}
	view := cfg.promptView(msgs)
	// Only 2 candidates outside protection -> saved ~2800 < 8000 -> no replacement yet.
	for _, m := range view {
		if strings.Contains(m.Content, "cleared to save context") {
			t.Fatalf("batch below 8000 chars should not prune yet: %q", m.Content)
		}
	}

	off := false
	cfg.ToolOutputPruning = &off
	for _, m := range cfg.promptView(msgs) {
		if strings.Contains(m.Content, "cleared to save context") {
			t.Fatal("toolOutputPruning=false pruned an output")
		}
	}
}

func TestDailyToolPruningWithinSingleLongTurnAndCacheAgreement(t *testing.T) {
	msgs := []llm.Message{{Role: "user", Kind: "task", Content: "one long turn"}}
	for i := 0; i < 40; i++ {
		id := fmt.Sprintf("c%d", i)
		msgs = append(msgs,
			llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: id, Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{}`}}}},
			llm.Message{Role: "tool", ToolCallID: id, Content: strings.Repeat("z", 1200)})
	}
	cfg := &Config{}
	view := cfg.promptView(msgs)
	pruned := 0
	for _, m := range view {
		if strings.Contains(m.Content, "cleared to save context") {
			pruned++
		}
	}
	if pruned == 0 {
		t.Fatal("single long turn with 40 large outputs should prune old outputs")
	}
	var cache promptViewCache
	cache.render(cfg, msgs[:10])
	extended := append(append([]llm.Message(nil), msgs[:10]...), msgs[10:]...)
	got := cache.render(cfg, extended)
	want := cfg.promptView(extended)
	if len(got) != len(want) {
		t.Fatalf("cache len=%d want %d", len(got), len(want))
	}
	for i := range got {
		if got[i].Content != want[i].Content {
			t.Fatalf("cache mismatch at %d", i)
		}
	}
}
