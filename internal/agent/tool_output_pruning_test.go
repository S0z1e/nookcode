package agent

import (
	"strings"
	"testing"

	"nook/internal/llm"
	"nook/internal/session"
)

func assistantToolCall(id, name string) llm.Message {
	return llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{{
		ID:       id,
		Function: llm.FunctionCall{Name: name},
	}}}
}

func toolResultMessage(id, content string) llm.Message {
	return llm.Message{Role: "tool", ToolCallID: id, Content: content}
}

func twoTurnMessages() []llm.Message {
	return []llm.Message{
		{Role: "user", Content: "first turn"},
		assistantToolCall("c1", "read"),
		toolResultMessage("c1", strings.Repeat("old ", 40)),
		assistantToolCall("c2", "ask_user"),
		toolResultMessage("c2", "the user's answer"),
		assistantToolCall("c3", "read"),
		{Role: "tool", ToolCallID: "c3", ToolError: true, Content: "permission denied"},
		assistantToolCall("c4", "read"),
		{Role: "tool", ToolCallID: "c4", Kind: session.SubtaskResultKind, Content: "subtask receipt"},
		{Role: "assistant", Content: "first turn done"},
		{Role: "user", Content: "second turn"},
		assistantToolCall("c5", "read"),
		toolResultMessage("c5", "current turn output"),
	}
}

func TestPruneOldToolResults(t *testing.T) {
	msgs := twoTurnMessages()
	out := pruneOldToolResults(msgs)
	if !isPrunedToolOutput(out[2].Content) {
		t.Fatalf("old tool result not pruned: %q", out[2].Content)
	}
	for _, idx := range []int{4, 6, 8, 12} {
		if isPrunedToolOutput(out[idx].Content) {
			t.Fatalf("message %d should be exempt: %+v", idx, out[idx])
		}
	}
	if out[8].Content != "subtask receipt" || out[6].Content != "permission denied" || out[4].Content != "the user's answer" {
		t.Fatalf("protected content changed: %+v", out)
	}
	if out[12].Content != "current turn output" {
		t.Fatal("current turn was pruned")
	}
	// The input slice is never mutated.
	if isPrunedToolOutput(msgs[2].Content) {
		t.Fatal("prune mutated its input")
	}
}

func TestPruneOldToolResultsWithoutTurnStart(t *testing.T) {
	msgs := []llm.Message{
		{Role: "system", Content: "sys"},
		assistantToolCall("c1", "read"),
		toolResultMessage("c1", strings.Repeat("x", 50)),
	}
	out := pruneOldToolResults(msgs)
	if isPrunedToolOutput(out[2].Content) {
		t.Fatal("nothing may be pruned without a turn-start user message")
	}
}

func TestPromptViewPruningIsOptIn(t *testing.T) {
	msgs := twoTurnMessages()
	off := (&Config{}).promptView(msgs)
	if isPrunedToolOutput(off[2].Content) {
		t.Fatal("pruning must be off by default")
	}
	on := (&Config{ToolOutputPruning: true}).promptView(msgs)
	if !isPrunedToolOutput(on[2].Content) {
		t.Fatalf("pruning was not applied: %q", on[2].Content)
	}
}

func TestEstimateRepairedPromptStatsMatchesPrunedView(t *testing.T) {
	msgs := twoTurnMessages()
	c := &Config{ToolOutputPruning: true}
	view := c.promptViewRepaired(msgs)
	wantBytes, wantImages := estimatePromptStats(view, nil)
	gotBytes, gotImages := estimateRepairedPromptStats(msgs, nil, true, true)
	if gotBytes != wantBytes || gotImages != wantImages {
		t.Fatalf("estimate = %d bytes/%d images, view = %d/%d", gotBytes, gotImages, wantBytes, wantImages)
	}
	// And with pruning off the estimate still matches.
	plain := (&Config{}).promptViewRepaired(msgs)
	wantBytes, wantImages = estimatePromptStats(plain, nil)
	gotBytes, gotImages = estimateRepairedPromptStats(msgs, nil, true, false)
	if gotBytes != wantBytes || gotImages != wantImages {
		t.Fatalf("unpruned estimate = %d/%d, view = %d/%d", gotBytes, gotImages, wantBytes, wantImages)
	}
}

func TestPromptViewCacheRebuildsWhenANewTurnStarts(t *testing.T) {
	c := &Config{ToolOutputPruning: true}
	var cache promptViewCache
	turn1 := []llm.Message{
		{Role: "system", Content: "sys"},
		{Role: "user", Content: "first turn"},
		assistantToolCall("c1", "read"),
		toolResultMessage("c1", strings.Repeat("old output ", 20)),
		{Role: "assistant", Content: "done"},
	}
	_ = cache.render(c, turn1)
	next := append(append([]llm.Message{}, turn1...),
		llm.Message{Role: "user", Content: "second turn"},
		assistantToolCall("c2", "read"),
		toolResultMessage("c2", "fresh output"),
	)
	got := cache.render(c, next)
	want := c.promptView(next)
	if len(got) != len(want) {
		t.Fatalf("cached view has %d messages, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i].Role != want[i].Role || got[i].Content != want[i].Content {
			t.Fatalf("message %d: cached %q/%q, want %q/%q", i, got[i].Role, got[i].Content, want[i].Role, want[i].Content)
		}
	}
	if !isPrunedToolOutput(got[3].Content) {
		t.Fatalf("old tool output survived the new turn: %q", got[3].Content)
	}
}
