package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

func decodeWireMessages(t *testing.T, body string) []llm.Message {
	t.Helper()
	var payload struct {
		Messages []llm.Message `json:"messages"`
	}
	if err := json.Unmarshal([]byte(body), &payload); err != nil {
		t.Fatal(err)
	}
	return payload.Messages
}

// stepBudgetTestConfig isolates each run in its own workspace. Scanning the
// shared OS temp root can fail on unrelated unreadable entries (e.g. root-owned
// snap directories on Linux CI), tripping the failure guard before the step cap.
func stepBudgetTestConfig(t *testing.T, srvURL string) *Config {
	t.Helper()
	root := t.TempDir()
	var content strings.Builder
	for i := 1; i <= 32; i++ {
		fmt.Fprintf(&content, "line %d\n", i)
	}
	if err := os.WriteFile(filepath.Join(root, "work.txt"), []byte(content.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return &Config{
		Client:   &llm.Client{API: "chat", APIKey: "k", Model: "m", BaseURL: srvURL, MaxTokens: 128},
		Exec:     &tools.Executor{Root: root},
		Tools:    ToolDefs(),
		Mode:     "auto",
		MaxSteps: 10,
	}
}

// stepBudgetToolArgs reads a different line on each step so calls succeed with
// fresh results and never look like repeated identical or failing attempts.
func stepBudgetToolArgs(i int) string {
	return fmt.Sprintf(`{"path":"work.txt","offset":%d,"limit":1}`, i%32+1)
}

func lastStepBudgetToolErrors(t *testing.T, reqs []scriptedRequest) []string {
	t.Helper()
	if len(reqs) == 0 {
		return nil
	}
	var errs []string
	for _, m := range decodeWireMessages(t, reqs[len(reqs)-1].body) {
		if m.Role == "tool" && strings.HasPrefix(m.Content, "Error:") {
			errs = append(errs, m.Content)
		}
	}
	return errs
}

func countWireContent(msgs []llm.Message, needle string) int {
	n := 0
	for _, m := range msgs {
		if strings.Contains(m.Content, needle) {
			n++
		}
	}
	return n
}

// assertWireToolPairing checks no assistant tool_calls batch is interrupted by a
// user message before every call ID has a matching tool result.
func assertWireToolPairing(t *testing.T, msgs []llm.Message) {
	t.Helper()
	for i := 0; i < len(msgs); i++ {
		if msgs[i].Role != "assistant" || len(msgs[i].ToolCalls) == 0 {
			continue
		}
		want := map[string]bool{}
		for _, tc := range msgs[i].ToolCalls {
			want[tc.ID] = true
		}
		j := i + 1
		for ; j < len(msgs) && msgs[j].Role == "tool"; j++ {
			delete(want, msgs[j].ToolCallID)
		}
		if len(want) != 0 {
			t.Fatalf("assistant tool calls %v not answered by immediately following tool results", want)
		}
	}
}

func TestStepBudgetDefaultsMatchLegacyMaxStepsBehavior(t *testing.T) {
	t.Run("default wrapup hits maxSteps grace without reminders", func(t *testing.T) {
		srv, reqs := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
			if i < 3 {
				return 200, toolCallSSE(fmt.Sprintf("r%d", i), "read", stepBudgetToolArgs(i))
			}
			return 200, textSSE("grace wrap-up")
		})
		defer srv.Close()
		c := stepBudgetTestConfig(t, srv.URL)
		c.MaxSteps = 3
		text, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "task"}})
		if err == nil || !strings.Contains(err.Error(), "step cap reached (3)") || c.LastTerminalReason != TerminalMaxTurns || len(*reqs) != 4 || text != "grace wrap-up" {
			t.Fatalf("text=%q err=%v reason=%s requests=%d toolErrors=%q, want 3 tool steps + 1 grace = 4", text, err, c.LastTerminalReason, len(*reqs), lastStepBudgetToolErrors(t, *reqs))
		}
		msgs := decodeWireMessages(t, (*reqs)[3].body)
		if countWireContent(msgs, "Step budget reminder:") != 0 || countWireContent(msgs, "one-time grace") != 0 || countWireContent(msgs, "Before ending this turn, check your work") != 0 {
			t.Fatalf("default settings must not inject budget reminders or self-checks")
		}
		if countWireContent(msgs, "You have reached the step limit.") != 1 || countWireContent(msgs, "The task was blocked:") != 0 {
			t.Fatalf("expected step-limit grace instruction and no blocked-turn grace instruction")
		}
		assertWireToolPairing(t, msgs)
	})

	t.Run("default allow ends early immediately", func(t *testing.T) {
		srv, reqs := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
			return 200, textSSE("done right away")
		})
		defer srv.Close()
		c := stepBudgetTestConfig(t, srv.URL)
		c.MaxSteps = 10
		c.StepCapOverAction = "wrapup"
		text, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "task"}})
		if err != nil || text != "done right away" || len(*reqs) != 1 || c.LastTerminalReason != TerminalEndTurn {
			t.Fatalf("text=%q err=%v calls=%d reason=%s", text, err, len(*reqs), c.LastTerminalReason)
		}
	})
}

func TestStepReminderRemainingInjectionAndBoundaries(t *testing.T) {
	srv, reqs := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		if i%6 < 5 {
			return 200, toolCallSSE(fmt.Sprintf("r%d_%d", i/6, i), "read", stepBudgetToolArgs(i))
		}
		return 200, textSSE("turn finished")
	})
	defer srv.Close()
	c := stepBudgetTestConfig(t, srv.URL)
	c.MaxSteps = 6
	c.StepReminderRemaining = 2

	text, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "turn 1"}})
	if err != nil || text != "turn finished" || c.LastTerminalReason != TerminalEndTurn || len(*reqs) != 6 {
		t.Fatalf("turn 1: text=%q err=%v reason=%s requests=%d toolErrors=%q, want 6", text, err, c.LastTerminalReason, len(*reqs), lastStepBudgetToolErrors(t, *reqs))
	}
	// Steps 1..4 (requests 0..3) must not have the reminder yet; step 5 (request 4)
	// enters the final 2 steps and injects it once.
	for i := 0; i < 4; i++ {
		if n := countWireContent(decodeWireMessages(t, (*reqs)[i].body), "Step budget reminder:"); n != 0 {
			t.Fatalf("request %d had %d reminders before last-2-steps window, want 0", i, n)
		}
	}
	if n := countWireContent(decodeWireMessages(t, (*reqs)[4].body), "Step budget reminder:"); n != 1 {
		t.Fatalf("request 4 (step 5) reminders = %d, want 1", n)
	}
	if n := countWireContent(decodeWireMessages(t, (*reqs)[5].body), "Step budget reminder:"); n != 1 {
		t.Fatalf("request 5 must still have only 1 reminder (no re-injection), got %d", n)
	}

	// Next user turn resets the flag.
	text, _, err = c.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "turn 2"}})
	if err != nil || text != "turn finished" || c.LastTerminalReason != TerminalEndTurn || len(*reqs) != 12 {
		t.Fatalf("turn 2: text=%q err=%v reason=%s requests=%d toolErrors=%q, want 12", text, err, c.LastTerminalReason, len(*reqs), lastStepBudgetToolErrors(t, *reqs))
	}
	if n := countWireContent(decodeWireMessages(t, (*reqs)[10].body), "Step budget reminder:"); n != 1 {
		t.Fatalf("turn 2 step 5 reminders = %d, want 1 after reset", n)
	}
	assertWireToolPairing(t, decodeWireMessages(t, (*reqs)[10].body))

	// Unit boundaries: 0 disables, uncapped ignores, already notified suppresses.
	c.StepReminderRemaining = 0
	if _, ok := c.stepReminderNote(4, 6, true, false); ok {
		t.Fatal("StepReminderRemaining=0 must not remind")
	}
	c.StepReminderRemaining = 2
	if _, ok := c.stepReminderNote(4, 6, false, false); ok {
		t.Fatal("uncapped maxSteps must not remind")
	}
	if _, ok := c.stepReminderNote(4, 6, true, true); ok {
		t.Fatal("already notified must not remind twice")
	}

	// Uncapped end-to-end: no reminder even in the tail.
	srv2, reqs2 := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		if i < 8 {
			return 200, toolCallSSE(fmt.Sprintf("u%d", i), "read", stepBudgetToolArgs(i))
		}
		return 200, textSSE("uncapped done")
	})
	defer srv2.Close()
	u := stepBudgetTestConfig(t, srv2.URL)
	u.MaxSteps = -1 // unlimited in agent.Config (config file maxSteps=0 resolves to -1)
	u.StepReminderRemaining = 3
	text, _, err = u.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "task"}})
	if err != nil || text != "uncapped done" || len(*reqs2) != 9 {
		t.Fatalf("uncapped run: text=%q err=%v requests=%d toolErrors=%q, want 8 tool + 1 = 9", text, err, len(*reqs2), lastStepBudgetToolErrors(t, *reqs2))
	}
	if n := countWireContent(decodeWireMessages(t, (*reqs2)[8].body), "Step budget reminder:"); n != 0 {
		t.Fatalf("uncapped run injected %d reminders, want 0", n)
	}
}

func TestStepCapOverActionExtendExtendsOnceThenGrace(t *testing.T) {
	srv, reqs := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		if i < 5 {
			return 200, toolCallSSE(fmt.Sprintf("r%d", i), "read", stepBudgetToolArgs(i))
		}
		return 200, textSSE("grace at extended hard cap")
	})
	defer srv.Close()

	c := stepBudgetTestConfig(t, srv.URL)
	c.MaxSteps = 3
	c.StepCapOverAction = "extend"
	c.StepCapExtendSteps = 2 // hard cap = 5

	text, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "task"}})
	if err == nil || !strings.Contains(err.Error(), "step cap reached (5)") || c.LastTerminalReason != TerminalMaxTurns || text != "grace at extended hard cap" || len(*reqs) != 6 {
		t.Fatalf("extend: text=%q err=%v reason=%s requests=%d toolErrors=%q, want 5 tool steps + 1 grace = 6", text, err, c.LastTerminalReason, len(*reqs), lastStepBudgetToolErrors(t, *reqs))
	}
	last := decodeWireMessages(t, (*reqs)[5].body)
	if n := countWireContent(last, "You have a one-time grace of"); n != 1 {
		t.Fatalf("extend grace notices = %d, want exactly 1", n)
	}
	if countWireContent(last, "The task was blocked:") != 0 {
		t.Fatal("extend grace must not carry a blocked-turn instruction")
	}
	assertWireToolPairing(t, last)

	// Pure bound checks: default extension 10, wrapup unchanged, uncapped ignored.
	ec := &Config{StepCapOverAction: "extend"}
	if got, capped := ec.effectiveHardCap(50, true); !capped || got != 60 {
		t.Fatalf("default extend hard cap = (%d, %v), want (60, true)", got, capped)
	}
	if got, capped := ec.effectiveHardCap(0, false); capped || got != 0 {
		t.Fatalf("uncapped extend hard cap = (%d, %v), want (0, false)", got, capped)
	}
	ec.StepCapOverAction = "wrapup"
	if got, capped := ec.effectiveHardCap(50, true); !capped || got != 50 {
		t.Fatalf("wrapup hard cap = (%d, %v), want (50, true)", got, capped)
	}

	// extend is ignored when maxSteps is unlimited.
	srv3, reqs3 := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		if i < 14 {
			return 200, toolCallSSE(fmt.Sprintf("u%d", i), "read", stepBudgetToolArgs(i))
		}
		return 200, textSSE("uncapped finished normally")
	})
	defer srv3.Close()
	u := stepBudgetTestConfig(t, srv3.URL)
	u.MaxSteps = -1
	u.StepCapOverAction = "extend"
	u.StepCapExtendSteps = 5
	text, _, err = u.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "task"}})
	if err != nil || text != "uncapped finished normally" || len(*reqs3) != 15 {
		t.Fatalf("uncapped extend run: text=%q err=%v requests=%d toolErrors=%q, want 15", text, err, len(*reqs3), lastStepBudgetToolErrors(t, *reqs3))
	}
	if n := countWireContent(decodeWireMessages(t, (*reqs3)[14].body), "You have a one-time grace of"); n != 0 {
		t.Fatalf("uncapped extend injected %d grace notices, want 0", n)
	}
}

func TestEarlyFinishActionVerifyFiniteUnlimitedAndReset(t *testing.T) {
	for _, tc := range []struct {
		name     string
		maxSteps int
	}{
		{"finite maxSteps", 20},
		{"unlimited maxSteps=0 equivalent", -1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv, reqs := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
				switch i {
				case 0:
					return 200, textSSE("chat answer")
				case 1, 5:
					return 200, toolCallSSE(fmt.Sprintf("read-%d", i), "read", stepBudgetToolArgs(i))
				default:
					return 200, textSSE(fmt.Sprintf("tool finish %d", i))
				}
			})
			defer srv.Close()
			c := stepBudgetTestConfig(t, srv.URL)
			c.MaxSteps = tc.maxSteps
			c.EarlyFinishAction = "verify"

			// Pure chat with no tool calls and no workspace changes skips verify.
			text, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "hi"}})
			if err != nil || text != "chat answer" || len(*reqs) != 1 || c.LastTerminalReason != TerminalEndTurn {
				t.Fatalf("chat turn: text=%q err=%v requests=%d reason=%s, want 1 call and no verify", text, err, len(*reqs), c.LastTerminalReason)
			}
			if n := countWireContent(decodeWireMessages(t, (*reqs)[0].body), "Before ending this turn, check your work"); n != 0 {
				t.Fatalf("verify injections in chat turn = %d, want 0", n)
			}

			// A turn that used tools keeps the 2-interception cap.
			text, _, err = c.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "task"}})
			if err != nil || text != "tool finish 4" || len(*reqs) != 5 || c.LastTerminalReason != TerminalEndTurn {
				t.Fatalf("tool turn 1: text=%q err=%v requests=%d reason=%s, want tool call + 2 blocks + pass = 4 calls", text, err, len(*reqs), c.LastTerminalReason)
			}
			msgs := decodeWireMessages(t, (*reqs)[4].body)
			if n := countWireContent(msgs, "Before ending this turn, check your work"); n != 2 {
				t.Fatalf("verify injections in tool turn 1 = %d, want 2", n)
			}
			assertWireToolPairing(t, msgs)

			// A tool turn resets its interception counter after a pure chat turn did not consume any.
			text, _, err = c.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "next turn"}})
			if err != nil || text != "tool finish 8" || len(*reqs) != 9 {
				t.Fatalf("tool turn 2 did not reset counter: text=%q err=%v requests=%d, want 9", text, err, len(*reqs))
			}
			msgs = decodeWireMessages(t, (*reqs)[8].body)
			if n := countWireContent(msgs, "Before ending this turn, check your work"); n != 2 {
				t.Fatalf("verify injections in tool turn 2 = %d, want 2", n)
			}
		})
	}

	// Explicit "allow" still passes immediately.
	srv, reqs := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		return 200, textSSE("allowed finish")
	})
	defer srv.Close()
	c := stepBudgetTestConfig(t, srv.URL)
	c.EarlyFinishAction = "allow"
	text, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "task"}})
	if err != nil || text != "allowed finish" || len(*reqs) != 1 {
		t.Fatalf("allow: text=%q err=%v requests=%d, want 1", text, err, len(*reqs))
	}
}

func TestStaleTurnNoticesExcludedFromLaterTurns(t *testing.T) {
	c := stepBudgetTestConfig(t, "http://127.0.0.1:1")
	history := []llm.Message{
		{Role: "user", Kind: "task", Content: "first task"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{budgetCall("c1", "read", stepBudgetToolArgs(0))}},
		{Role: "tool", ToolCallID: "c1", Content: "line 1"},
		{Role: "user", Kind: "step_reminder", Content: "Step budget reminder: prepare to wrap up."},
		{Role: "user", Kind: "step_extend", Content: "Step cap reached. no further extension will be given."},
		{Role: "user", Kind: "early_finish_verify", Content: "Before ending this turn, check your work."},
		{Role: "user", Kind: "grace", Content: "You have reached the step limit. Do not call any more tools."},
		{Role: "user", Kind: "empty_reply_retry", Content: "Your previous response was empty."},
		{Role: "assistant", Content: "first answer"},
		{Role: "user", Kind: "task", Content: "second task"},
		{Role: "user", Kind: "step_reminder", Content: "Step budget reminder: current turn only."},
	}
	view := c.promptView(history)
	if len(history) != 11 || history[3].Kind != "step_reminder" {
		t.Fatalf("promptView mutated the transcript: len=%d", len(history))
	}
	if n := countWireContent(view, "Step budget reminder:"); n != 1 {
		t.Fatalf("promptView kept %d step reminders, want only the current turn's 1", n)
	}
	for _, needle := range []string{"no further extension will be given", "Before ending this turn, check your work", "Do not call any more tools", "Your previous response was empty"} {
		if n := countWireContent(view, needle); n != 0 {
			t.Fatalf("promptView kept %d stale notices containing %q, want 0", n, needle)
		}
	}
	for _, needle := range []string{"first task", "first answer", "second task", "current turn only"} {
		if n := countWireContent(view, needle); n != 1 {
			t.Fatalf("promptView dropped real message %q (count=%d), want 1", needle, n)
		}
	}
	if want := c.promptViewRepaired(history); !slices.EqualFunc(view, want, func(a, b llm.Message) bool {
		return a.Role == b.Role && a.Kind == b.Kind && a.Content == b.Content
	}) {
		t.Fatalf("promptView and promptViewRepaired disagree on stale notice filtering")
	}
	gotBytes, gotImages := estimateRepairedPromptStats(history, c.Tools, true)
	wantBytes, wantImages := estimatePromptStats(view, c.Tools)
	if gotBytes != wantBytes || gotImages != wantImages {
		t.Fatalf("estimateRepairedPromptStats = (%d, %d), want (%d, %d)", gotBytes, gotImages, wantBytes, wantImages)
	}
	// A mid-turn incremental tail has no turn start and keeps its own notice.
	tail := c.promptView(history[len(history)-2:])
	if countWireContent(tail, "Step budget reminder:") != 1 {
		t.Fatalf("mid-turn tail dropped its current reminder")
	}
}

func TestLaterTurnPromptDropsStaleStepBudgetNotices(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USERPROFILE", os.Getenv("HOME"))
	srv, reqs := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("r0", "read", stepBudgetToolArgs(0))
		case 1:
			return 200, textSSE("early final")
		case 2:
			return 200, toolCallSSE("r2", "read", stepBudgetToolArgs(2))
		case 4:
			return 200, toolCallSSE("r4", "read", stepBudgetToolArgs(4))
		case 5:
			return 200, toolCallSSE("r5", "read", stepBudgetToolArgs(5))
		case 6:
			return 200, toolCallSSE("r6", "read", stepBudgetToolArgs(6))
		default:
			return 200, textSSE(fmt.Sprintf("turn finished %d", i))
		}
	})
	defer srv.Close()
	c := stepBudgetTestConfig(t, srv.URL)
	c.MaxSteps = 3
	c.StepReminderRemaining = 1
	c.StepCapOverAction = "extend"
	c.StepCapExtendSteps = 1 // hard cap 4: steps 0..3
	c.EarlyFinishAction = "verify"
	store, err := session.Open("stale-step-notices", session.OpenOptions{Workspace: c.Exec.Root})
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	c.Session = store

	// Turn 1: tool call, final text (early-finish self-check), tool call
	// (reminder), final text (extend notice).
	firstTask := llm.Message{Role: "user", Kind: "task", Content: "first task"}
	if err := store.Append(firstTask); err != nil {
		t.Fatal(err)
	}
	text, _, err := c.Run(context.Background(), []llm.Message{firstTask})
	if err != nil || text != "turn finished 3" || c.LastTerminalReason != TerminalEndTurn || len(*reqs) != 4 {
		t.Fatalf("turn 1: text=%q err=%v reason=%s requests=%d toolErrors=%q", text, err, c.LastTerminalReason, len(*reqs), lastStepBudgetToolErrors(t, *reqs))
	}
	lastTurn1 := decodeWireMessages(t, (*reqs)[3].body)
	if countWireContent(lastTurn1, "Step budget reminder:") != 1 || countWireContent(lastTurn1, "no further extension will be given") != 1 || countWireContent(lastTurn1, "Before ending this turn, check your work") != 1 {
		t.Fatalf("turn 1 last request notices: reminder=%d extend=%d verify=%d, want 1 each", countWireContent(lastTurn1, "Step budget reminder:"), countWireContent(lastTurn1, "no further extension will be given"), countWireContent(lastTurn1, "Before ending this turn, check your work"))
	}
	saved, err := store.Load()
	if err != nil {
		t.Fatal(err)
	}
	if countWireContent(saved, "Step budget reminder:") != 1 || countWireContent(saved, "no further extension will be given") != 1 || countWireContent(saved, "Before ending this turn, check your work") != 1 {
		t.Fatal("persisted transcript should keep turn 1 notices")
	}

	// Turn 2 starts from the persisted transcript, as the app does.
	history := append(saved, llm.Message{Role: "user", Kind: "task", Content: "second task"})
	text, _, err = c.Run(context.Background(), history)
	if err != nil || text != "turn finished 7" || c.LastTerminalReason != TerminalEndTurn || len(*reqs) != 8 {
		t.Fatalf("turn 2: text=%q err=%v reason=%s requests=%d toolErrors=%q", text, err, c.LastTerminalReason, len(*reqs), lastStepBudgetToolErrors(t, *reqs))
	}
	firstTurn2 := decodeWireMessages(t, (*reqs)[4].body)
	if countWireContent(firstTurn2, "Step budget reminder:") != 0 || countWireContent(firstTurn2, "no further extension will be given") != 0 || countWireContent(firstTurn2, "Before ending this turn, check your work") != 0 {
		t.Fatalf("turn 2 replayed stale turn 1 notices: reminder=%d extend=%d verify=%d", countWireContent(firstTurn2, "Step budget reminder:"), countWireContent(firstTurn2, "no further extension will be given"), countWireContent(firstTurn2, "Before ending this turn, check your work"))
	}
	if countWireContent(firstTurn2, "first task") != 1 || countWireContent(firstTurn2, "second task") != 1 {
		t.Fatal("turn 2 prompt lost earlier conversation")
	}
	lastTurn2 := decodeWireMessages(t, (*reqs)[7].body)
	if countWireContent(lastTurn2, "Step budget reminder:") != 1 || countWireContent(lastTurn2, "no further extension will be given") != 1 {
		t.Fatalf("turn 2 notices: reminder=%d extend=%d, want 1 each", countWireContent(lastTurn2, "Step budget reminder:"), countWireContent(lastTurn2, "no further extension will be given"))
	}
	assertWireToolPairing(t, lastTurn2)
}
