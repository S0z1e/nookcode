package agent

import (
	"context"
	"strings"
	"sync/atomic"
	"testing"

	"nook/internal/approvalmode"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

func TestCheckpointByteBudgetsTokenToByteScale(t *testing.T) {
	c := &Config{ContextLimit: 60000, CompactThreshold: 0.25}
	triggerBudget := c.contextBudget()
	if triggerBudget != 15000 {
		t.Fatalf("contextBudget = %d, want 15000", triggerBudget)
	}
	checkpointBudget := c.checkpointContextBudget()
	if checkpointBudget != 42000 {
		t.Fatalf("checkpointContextBudget = %d, want default 0.7 budget 42000", checkpointBudget)
	}
	preferred, ceiling := c.checkpointByteBudgets()
	// Explicit 4 bytes/token conversion with self-consistent shares of the
	// fixed default checkpoint byte budget: preferred 25% (42000*4*0.25 = budget)
	// and ceiling 50% (42000*4*0.5 = 2*budget). A low trigger threshold does not
	// shrink this checkpoint validation budget.
	if preferred != checkpointBudget || ceiling != 2*checkpointBudget {
		t.Fatalf("checkpointByteBudgets(%d tokens) = preferred %d, ceiling %d; want %d and %d",
			checkpointBudget, preferred, ceiling, checkpointBudget, 2*checkpointBudget)
	}
	if preferred > ceiling || preferred <= 0 {
		t.Fatalf("inconsistent preferred/ceiling: %d / %d", preferred, ceiling)
	}

	c2 := &Config{ContextLimit: 32000}
	b2 := c2.contextBudget()
	p2, ceil2 := c2.checkpointByteBudgets()
	if p2 != b2 || ceil2 != 2*b2 {
		t.Fatalf("default-threshold budgets = (%d, %d), want (%d, %d)", p2, ceil2, b2, 2*b2)
	}
}

func newLowThresholdLoopConfig(t *testing.T, contextLimit int, threshold float64) (*Config, *session.Store, *atomic.Int32) {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	store, err := session.New("bug1-low-threshold")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { store.Close() })
	root := t.TempDir()
	var calls atomic.Int32
	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		calls.Add(1)
		return 200, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n" +
			"data: {\"usage\":{\"prompt_tokens\":16000,\"completion_tokens\":5,\"total_tokens\":16005}}\n\n" +
			"data: [DONE]\n\n"
	})
	gap := false
	c := &Config{
		Client:           &llm.Client{API: "chat", APIKey: "k", Model: "m", BaseURL: srv.URL, MaxTokens: 1024},
		Exec:             &tools.Executor{Root: root},
		Tools:            ToolDefs(),
		Mode:             approvalmode.Auto,
		MaxSteps:         4,
		ContextLimit:     contextLimit,
		CompactThreshold: threshold,
		CompactGapPass:   &gap,
		Session:          store,
		CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
			return "Previous work summarized.", llm.Usage{TotalTokens: 10}, nil
		},
	}
	return c, store, &calls
}

func TestLowThresholdLargePasteCompactionNeverLocksSession(t *testing.T) {
	c, store, calls := newLowThresholdLoopConfig(t, 60000, 0.25)

	// Turn 1: small task with a standing rule and code word.
	t1 := llm.Message{Role: "user", Kind: "task", Content: "必须记住代号 BLUE-EAGLE-7741，简短确认。"}
	if err := store.Append(t1); err != nil {
		t.Fatal(err)
	}
	h1, _ := store.Load()
	text1, _, err1 := c.Run(context.Background(), h1)
	if err1 != nil || !strings.Contains(text1, "ok") {
		t.Fatalf("turn 1 = (%q, %v)", text1, err1)
	}

	// Turn 2: ~24KB log paste containing hard-rule needles ("必须").
	paste := "必须按以下要求逐条核对这份后台日志，不要遗漏任何错误行：\n" +
		strings.Repeat("2026-12-29T08:11:22Z worker-3 req=8f12ab route=/v1/orders latency=31ms status=ok detail=must-check\n", 270)
	t2 := llm.Message{Role: "user", Kind: "task", Content: paste}
	if err := store.Append(t2); err != nil {
		t.Fatal(err)
	}
	h2, _ := store.Load()
	text2, _, err2 := c.Run(context.Background(), h2)

	// Turn 3: plain short question. It must reach the model and complete normally,
	// never dying inside pre-LLM compaction with zero LLM requests.
	beforeT3 := calls.Load()
	t3 := llm.Message{Role: "user", Kind: "task", Content: "现在请只回复 ok 两个字。"}
	if err := store.Append(t3); err != nil {
		t.Fatal(err)
	}
	h3, _ := store.Load()
	text3, _, err3 := c.Run(context.Background(), h3)
	afterT3 := calls.Load()

	if err3 != nil || !strings.Contains(text3, "ok") || afterT3 <= beforeT3 {
		t.Fatalf("session locked after large-paste compaction: turn2=(err=%v text=%.120q) turn3=(err=%v text=%.120q, llmReqs delta=%d)",
			err2, text2, err3, text3, afterT3-beforeT3)
	}
	if c.LastTerminalReason == TerminalError {
		t.Fatalf("final turn ended in TerminalError: text3=%q", text3)
	}
}

func TestExtremeBudgetFloorStillCallsModelWithoutBadCheckpoint(t *testing.T) {
	c, store, calls := newLowThresholdLoopConfig(t, 2500, 0.25) // tiny budget far below system+tools floor
	before := calls.Load()
	big := llm.Message{Role: "user", Kind: "task", Content: "必须处理以下数据\n" + strings.Repeat("row,field,0123456789\n", 2000)}
	if err := store.Append(big); err != nil {
		t.Fatal(err)
	}
	hist, _ := store.Load()
	text, _, err := c.Run(context.Background(), hist)
	if err != nil || !strings.Contains(text, "ok") || calls.Load() == before {
		t.Fatalf("tiny-budget turn failed instead of falling back to model call: text=%q err=%v reqs=%d", text, err, calls.Load()-before)
	}
	if strings.Contains(text, "preserve compaction facts") || strings.Contains(text, "preserved checkpoint exceeds") {
		t.Fatalf("turn surfaced compaction budget error to user: %q", text)
	}
	saved, err := store.Load()
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range saved {
		if m.Kind == "checkpoint" {
			// Any committed checkpoint must itself fit within the context budget.
			if !c.checkpointContextFits([]llm.Message{m}, c.Tools) {
				t.Fatal("an over-budget broken checkpoint was committed to the session")
			}
		}
	}
}

func TestBudgetTrimKeepsFreshSummaryWhenSurroundingBlocksOversized(t *testing.T) {
	c := &Config{
		ContextLimit:     60000,
		CompactThreshold: 0.25,
		System:           "You are a coding agent.",
		CompactGapPass:   newBool(false),
		CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
			return "FRESH-6-SECTION-SUMMARY-MARKER\n## Goal\nkeep summary", llm.Usage{}, nil
		},
	}
	history := []llm.Message{
		{Role: "user", Kind: "task", Content: "必须记住代号 BLUE-EAGLE-7741。\n" + strings.Repeat("initial rule row abcdefghij\n", 500)},
	}
	// Individual tasks (~13KB each) stay within checkpoint ceiling, but their sum
	// with <user-hard-rules> and raw task pushes full replacement over budget.
	for i := 0; i < 4; i++ {
		history = append(history,
			llm.Message{Role: "user", Kind: "task", Content: "必须遵守额外约束\n" + strings.Repeat("constraint detail abcdefghij\n", 450)},
		)
	}
	out, _, err := c.Compact(context.Background(), history)
	if err != nil {
		t.Fatalf("Compact failed instead of budget-trimming surrounding blocks: %v", err)
	}
	foundSummary, foundRule := false, false
	for _, m := range out {
		if m.Kind == "summary" && strings.Contains(m.Content, "FRESH-6-SECTION-SUMMARY-MARKER") {
			foundSummary = true
		}
		if m.Kind == userHardRulesKind && strings.Contains(m.Content, "BLUE-EAGLE-7741") {
			foundRule = true
		}
	}
	if !foundSummary || !foundRule {
		t.Fatalf("trimmed compaction lost fresh summary or hard rules: summary=%v rules=%v", foundSummary, foundRule)
	}
	if !c.checkpointContextFits(out, c.Tools) {
		t.Fatal("trimmed compaction replacement does not fit context budget")
	}
}
