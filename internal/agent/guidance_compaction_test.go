package agent

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"nook/internal/guidance"
	"nook/internal/llm"
	"nook/internal/session"
)

func TestGuidanceDeferralSurvivesSessionReplayAndCompaction(t *testing.T) {
	cfg := guidanceFixture(t)
	root := cfg.Exec.Root
	putGuidanceFixture(t, root, "pkg/AGENTS.md", "do-not-promote-this-guidance-to-history")
	store := openGuidanceSession(t, "guidance-replay", root)
	if err := store.Append(llm.Message{Role: "user", Kind: "task", Content: "Keep this original task"}); err != nil {
		t.Fatal(err)
	}
	cfg.Session = store
	write := budgetCall("learn", "write", `{"path":"pkg/new.go","content":"unused"}`)
	suffix := budgetCall("skip", "read", `{"path":"missing"}`)
	_, requests, err := runVerification(t, cfg, budgetSSE("", []llm.ToolCall{write, suffix}, nil, true))
	if err != nil || len(requests) != 2 {
		t.Fatalf("requests=%d err=%v", len(requests), err)
	}
	if err := store.Close(); err != nil {
		t.Fatal(err)
	}
	reopened := openGuidanceSession(t, "guidance-replay", root)
	cfg.Session = reopened
	loaded, err := session.Load(reopened.ID)
	if err != nil {
		t.Fatal(err)
	}
	deferred := 0
	for _, m := range session.RepairToolBatches(loaded) {
		if m.Kind == "interrupted" {
			t.Fatal("replay synthesized an interrupted tool result for a settled deferral")
		}
		if m.Kind == guidanceDeferredKind {
			deferred++
			if m.Observation != nil || m.InvocationID != "" {
				t.Fatalf("nonexecution has dispatch evidence: %+v", m)
			}
		}
	}
	if deferred != 2 {
		t.Fatalf("settled calls = %d, want two", deferred)
	}
	cfg.CompactHistory = func(_ context.Context, input []llm.Message) (string, llm.Usage, error) {
		for _, m := range input {
			if strings.Contains(m.Content, "do-not-promote-this-guidance-to-history") {
				t.Error("original project guidance reached the summarizer")
			}
		}
		return "The write was deferred", llm.Usage{}, nil
	}
	out, _, err := cfg.Compact(context.Background(), loaded)
	if err != nil {
		t.Fatal(err)
	}
	state, _, _, err := cfg.compactState(out)
	if err != nil || len(state.Pending) != 0 || len(state.Failures) != 0 || state.ActiveTask == nil || state.ActiveTask.Content != "Keep this original task" {
		t.Fatalf("deferred batch polluted checkpoint: %+v, %v", state, err)
	}
}

func TestGuidanceThatTriggeredCompactionIsShownBeforeRetry(t *testing.T) {
	cfg := guidanceFixture(t)
	root := cfg.Exec.Root
	guide := putGuidanceFixture(t, root, "pkg/AGENTS.md", strings.Repeat("initial-", 900))
	cfg.ContextLimit = 60000
	cfg.CompactHistory = func(_ context.Context, _ []llm.Message) (string, llm.Usage, error) {
		cfg.ContextLimit = 60000
		if err := os.WriteFile(guide, []byte("fresh-rules-after-compaction"), 0600); err != nil {
			t.Fatal(err)
		}
		return "The write was deferred until the model sees the target scope", llm.Usage{}, nil
	}
	cfg.OnEvent = func(e Event) {
		if e.Kind == EventToolEnd && e.ToolCallID == "learn" && strings.HasPrefix(e.ToolOutput, "Not executed:") {
			cfg.ContextLimit = 2350
		}
	}
	_, requests, err := runVerification(t, cfg,
		guidanceWriteSSE("learn", "pkg/new.go", "applied after compaction"),
		guidanceWriteSSE("retry", "pkg/new.go", "applied after compaction"),
	)
	if err != nil || len(requests) != 3 {
		t.Fatalf("requests=%d err=%v", len(requests), err)
	}
	if !strings.Contains(requests[1], "fresh-rules-after-compaction") || strings.Contains(requests[1], "initial-initial-") {
		t.Fatalf("first model call after compaction lacked the current target scope: %s", requests[1])
	}
	got, err := os.ReadFile(filepath.Join(root, "pkg/new.go"))
	if err != nil || string(got) != "applied after compaction" {
		t.Fatalf("write still needed another deferral after compaction: %q, %v", got, err)
	}
}

func TestCompactionPreservesOnlyCurrentUnreadGuidance(t *testing.T) {
	for _, tc := range []struct {
		name    string
		changed bool
		grace   bool
	}{
		{name: "unchanged"},
		{name: "changed", changed: true},
		{name: "step cap grace request", grace: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := guidanceFixture(t)
			if tc.grace {
				cfg.MaxSteps = 1
			}
			const tail = "unread-guidance-tail-marker"
			guide := putGuidanceFixture(t, cfg.Exec.Root, "AGENTS.md", strings.Repeat("p", guidance.PrefixBytes)+tail)
			cursor := guidanceCursorFixture(t, cfg)
			cfg.ContextLimit = 12000
			compactions := 0
			cfg.CompactHistory = func(_ context.Context, history []llm.Message) (string, llm.Usage, error) {
				compactions++
				cfg.ContextLimit = 12000
				for _, m := range history {
					if strings.Contains(m.Content, tail) {
						t.Error("unread project guidance leaked into narration summary")
					}
				}
				if tc.changed {
					if err := os.WriteFile(guide, []byte("new-guidance-after-compaction"), 0600); err != nil {
						t.Fatal(err)
					}
				}
				return "The model requested a project source continuation.", llm.Usage{}, nil
			}
			cfg.OnEvent = func(e Event) {
				if e.Kind == EventToolEnd && e.ToolCallID == "read" && e.ToolErr == nil {
					cfg.ContextLimit = 3000
				}
			}
			read := guidanceReadCall(t, "read", cursor, guidance.PrefixBytes)
			_, requests, err := runVerification(t, cfg, budgetSSE("", []llm.ToolCall{read}, nil, true))
			settled := !tc.grace && err == nil || tc.grace && err != nil && cfg.LastTerminalReason == TerminalMaxTurns
			if !settled || compactions != 1 || len(requests) != 2 {
				t.Fatalf("requests=%d compactions=%d err=%v", len(requests), compactions, err)
			}
			if strings.Contains(requests[0], tail) || strings.Contains(requests[1], tail) == tc.changed {
				t.Fatalf("unread chunk delivery did not match its current digest (changed=%t)", tc.changed)
			}
			if tc.changed && !strings.Contains(requests[1], "new-guidance-after-compaction") {
				t.Fatal("compacted turn did not refresh the source")
			}
		})
	}
}

func TestCompactionFitsScopedGuidanceBeforeWritingCheckpoint(t *testing.T) {
	cfg := guidanceFixture(t)
	root := cfg.Exec.Root
	for _, name := range []string{"pkg/AGENTS.md", "pkg/CLAUDE.md", "pkg/deep/AGENTS.md", "pkg/deep/CLAUDE.md"} {
		putGuidanceFixture(t, root, name, strings.Repeat("p", guidance.PrefixBytes)+"-tail")
	}
	cfg.Session = openGuidanceSession(t, "bounded-guidance", root)
	cfg.ContextLimit = 12000
	cfg.CompactHistory = func(_ context.Context, _ []llm.Message) (string, llm.Usage, error) {
		return "The nested write is waiting on project guidance.", llm.Usage{}, nil
	}
	commits := 0
	cfg.OnCompact = func(history []llm.Message, _ llm.Usage, archive string) {
		commits++
		if archive == "" || !cfg.checkpointContextFits(history, cfg.Tools) {
			t.Error("checkpoint omitted the complete next prompt budget or archive")
		}
		var paths int
		for _, m := range history {
			if m.Kind == guidanceMessageKind {
				paths += strings.Count(m.Content, "\nSource ")
			}
		}
		if paths != 4 {
			t.Errorf("checkpoint retained %d live source entries, want 4", paths)
		}
	}
	_, requests, err := runVerification(t, cfg,
		guidanceWriteSSE("first", "pkg/deep/new.go", "after shortened preview"),
		guidanceWriteSSE("retry", "pkg/deep/new.go", "after shortened preview"),
	)
	if err != nil || len(requests) != 3 || commits != 1 {
		t.Fatalf("requests=%d checkpoints=%d err=%v", len(requests), commits, err)
	}
	if !strings.Contains(requests[1], "Source continues; use read_guidance") || !strings.Contains(requests[1], "pkg/deep/CLAUDE.md") {
		t.Fatal("checkpoint omitted the scoped source catalogue or continuation")
	}
	if data, err := os.ReadFile(filepath.Join(root, "pkg/deep/new.go")); err != nil || string(data) != "after shortened preview" {
		t.Fatalf("write after compacted guidance = %q, %v", data, err)
	}
}

func TestGuidanceGraceCheckpointAccountsForToolBudget(t *testing.T) {
	const marker = "last-bytes-of-unread-chunk"
	for _, tc := range []struct {
		name          string
		tightLimit    int
		wantRequests  int
		wantCompacts  int
		checkGraceReq bool
	}{
		{name: "fits_with_immutable_tools", tightLimit: 18000, wantRequests: 2, wantCompacts: 1, checkGraceReq: true},
		{name: "over_budget_skips_grace", tightLimit: 5800, wantRequests: 1, wantCompacts: 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := guidanceFixture(t)
			cfg.MaxSteps = 1
			cfg.ContextLimit = 60000
			cfg.Tools = append(cfg.Tools, llm.Tool("large_schema", strings.Repeat("d", 12000), `{"type":"object"}`))
			putGuidanceFixture(t, cfg.Exec.Root, "AGENTS.md", strings.Repeat("p", guidance.PrefixBytes)+strings.Repeat("b", guidance.PrefixBytes-len(marker))+marker)
			cursor := guidanceCursorFixture(t, cfg)
			compacts := 0
			cfg.CompactHistory = func(_ context.Context, _ []llm.Message) (string, llm.Usage, error) {
				compacts++
				return "The model requested a project source continuation.", llm.Usage{}, nil
			}
			cfg.OnEvent = func(e Event) {
				if e.Kind == EventToolEnd && e.ToolCallID == "read" && e.ToolErr == nil {
					cfg.ContextLimit = tc.tightLimit
				}
			}
			read := guidanceReadCall(t, "read", cursor, guidance.PrefixBytes)
			_, requests, err := runVerification(t, cfg, budgetSSE("", []llm.ToolCall{read}, nil, true))
			if err == nil || cfg.LastTerminalReason != TerminalMaxTurns || len(requests) != tc.wantRequests {
				t.Fatalf("requests=%d want=%d compacts=%d reason=%q err=%v", len(requests), tc.wantRequests, compacts, cfg.LastTerminalReason, err)
			}
			if tc.checkGraceReq {
				if compacts != tc.wantCompacts {
					t.Fatalf("compacts=%d want=%d", compacts, tc.wantCompacts)
				}
				if !strings.Contains(requests[1], marker) || !strings.Contains(requests[1], `"large_schema"`) {
					t.Fatalf("grace did not preserve unread chunk (%v) and immutable tools (%v)",
						strings.Contains(requests[1], marker), strings.Contains(requests[1], `"large_schema"`))
				}
			}
		})
	}
}

func TestCompactionCanPruneAfterRetiringEarlierGuidance(t *testing.T) {
	cfg := guidanceFixture(t)
	root := cfg.Exec.Root
	putGuidanceFixture(t, root, "AGENTS.md", "current-root-instructions")
	store := openGuidanceSession(t, "prune-guidance", root)
	cfg.Session = store
	cfg.ContextLimit = 40000
	cfg.CompactHistory = func(_ context.Context, _ []llm.Message) (string, llm.Usage, error) {
		t.Error("transcript differing only by archived guidance should not request a summary")
		return "unnecessary summary", llm.Usage{}, nil
	}
	history := []llm.Message{
		{Role: "user", Kind: "task", Content: "old task"},
		{Role: "user", Kind: guidanceMessageKind, Content: "retired-guidance-marker"},
	}
	for i := 0; i < 8; i++ {
		history = appendFixtureBatch(history, i, 16000)
	}
	history = append(history, llm.Message{Role: "user", Kind: "task", Content: "new task"})
	for _, m := range history {
		if err := store.Append(m); err != nil {
			t.Fatal(err)
		}
	}
	ctx := context.Background()
	g := cfg.newGuidanceTurn()
	visible := g.refreshRoot(ctx, cfg, WithoutHistoricalGuidance(history))
	if !cfg.needsCompact(visible) {
		t.Fatal("fixture does not reach the compaction budget")
	}
	out, _, err := cfg.compactInLoop(ctx, visible, &checkpointPreparation{guidance: g})
	if err != nil {
		t.Fatal(err)
	}
	pruned := false
	for _, m := range out {
		pruned = pruned || m.Content == prunedToolResultPlaceholder
		if strings.Contains(m.Content, "retired-guidance-marker") {
			t.Fatal("pruning reintroduced retired guidance into the prompt")
		}
	}
	if !pruned {
		t.Fatal("expected raw checkpoint to prune earlier tool results")
	}
}

func TestGuidanceCheckpointRechecksToolsChangedBySummary(t *testing.T) {
	cfg := guidanceFixture(t)
	root := cfg.Exec.Root
	putGuidanceFixture(t, root, "AGENTS.md", "current project instructions")
	store := openGuidanceSession(t, "changed-checkpoint-tools", root)
	cfg.Session = store
	cfg.ContextLimit = 8000
	task := llm.Message{Role: "user", Kind: "task", Content: "preserve this task"}
	if err := store.Append(task); err != nil {
		t.Fatal(err)
	}
	cfg.CompactHistory = func(_ context.Context, _ []llm.Message) (string, llm.Usage, error) {
		cfg.Tools = append(cfg.Tools, llm.Tool("new_schema", strings.Repeat("d", 16000), `{"type":"object"}`))
		return "The tool list changed while preparing the checkpoint.", llm.Usage{}, nil
	}
	commits := 0
	cfg.OnCompact = func([]llm.Message, llm.Usage, string) { commits++ }
	ctx := context.Background()
	g := cfg.newGuidanceTurn()
	_, _, err := cfg.compactInLoop(ctx, []llm.Message{task}, &checkpointPreparation{guidance: g})
	if err == nil || !strings.Contains(err.Error(), "context input budget") {
		t.Errorf("expected expanded schemas to exceed the current prompt budget, got %v", err)
	}
	saved, err := session.Load(store.ID)
	if err != nil || commits != 0 || len(saved) != 1 || saved[0].Content != task.Content {
		t.Fatalf("budget rejection did not preserve history: commits=%d saved=%+v err=%v", commits, saved, err)
	}
	archives, err := filepath.Glob(filepath.Join(session.Dir(), store.ID+"-pre-compact-*.jsonl"))
	if err != nil || len(archives) != 0 {
		t.Fatalf("archive created before checkpoint preflight: %v, %v", archives, err)
	}
}
