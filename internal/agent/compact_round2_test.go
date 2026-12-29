package agent

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"nook/internal/llm"
	"nook/internal/tools"
)

func TestCompactPromptEnglishSixSectionsAndPreviousSummaryMerge(t *testing.T) {
	history := []llm.Message{
		{Role: "user", Kind: "task", Content: "old goal"},
		{Role: "user", Kind: "summary", Content: "Previous conversation summary:\nPRIOR-SUMMARY-UNIQUE-TEXT"},
		{Role: "user", Kind: "task", Content: "请实现新功能并保留精确报错"},
		{Role: "tool", ToolCallID: "t1", Content: strings.Repeat("h", 800) + strings.Repeat("m", 400) + strings.Repeat("t", 400)},
	}
	prompt, err := BuildCompactPrompt(history, []string{"[plugin] extra rule"})
	if err != nil {
		t.Fatal(err)
	}
	headings := []string{"## Goal", "## Constraints & Preferences", "## Progress", "## Key Decisions", "## Next Steps", "## Critical Context"}
	last := -1
	for _, h := range headings {
		idx := strings.Index(prompt, h)
		if idx < 0 || idx <= last {
			t.Fatalf("heading %q missing or out of order in prompt", h)
		}
		last = idx
	}
	for _, sub := range []string{"### Done", "### In Progress", "### Blocked"} {
		if !strings.Contains(prompt, sub) {
			t.Fatalf("missing subsection %s", sub)
		}
	}
	if !strings.Contains(prompt, "<previous-summary>") || !strings.Contains(prompt, "PRIOR-SUMMARY-UNIQUE-TEXT") || !strings.Contains(prompt, "MODE: update") {
		t.Fatal("incremental <previous-summary> merge block missing")
	}
	if !strings.Contains(prompt, "AGENTS.md") || !strings.Contains(prompt, "Never copy rules") {
		t.Fatal("constraints rule forbidding AGENTS.md copying missing")
	}
	// Tool result head 800 + tail 400 preserved, middle cut with marker.
	if strings.Contains(prompt, strings.Repeat("m", 400)) || !strings.Contains(prompt, "[truncated in summary prompt]") {
		t.Fatal("tool result was not bounded to head/tail summary budget")
	}
	if strings.Contains(prompt, "PRIOR-SUMMARY-UNIQUE-TEXT\n\n[assistant") {
		t.Fatal("previous summary duplicated in conversation loop unexpectedly")
	}
	forkInstr := buildForkCompactInstruction(nil, "FORK-PREV-SUM")
	if !strings.Contains(forkInstr, "## Goal") || !strings.Contains(forkInstr, "<previous-summary>") || !strings.Contains(forkInstr, "FORK-PREV-SUM") {
		t.Fatal("fork instruction missing unified sections or previous-summary")
	}
}

func TestTruncatedSummaryDiscardedNeverOverwritesWithHalfSummary(t *testing.T) {
	var httpCalls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		httpCalls.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"HALF-WRITTEN-SUMMARY-DO-NOT-KEEP\"},\"finish_reason\":\"length\"}]}\n\ndata: {\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":20,\"total_tokens\":120}}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()

	var notices []string
	c := &Config{
		Client:       &llm.Client{API: "chat", BaseURL: srv.URL, APIKey: "k", Model: "m", MaxTokens: 64},
		Exec:         &tools.Executor{Root: t.TempDir()},
		ContextLimit: 20000,
		OnEvent: func(e Event) {
			if e.Kind == EventNotice {
				notices = append(notices, e.Text)
			}
		},
	}
	history := []llm.Message{
		{Role: "user", Kind: "task", Content: "implement parser"},
		{Role: "user", Kind: "summary", Content: "Previous conversation summary:\nPREVIOUS-GOOD-SUMMARY-XYZ"},
		{Role: "assistant", Content: "made partial progress on parser.go"},
	}
	out, usage, err := c.compactMessagesPrepared(context.Background(), history, true, &checkpointPreparation{skipFork: true})
	if err != nil {
		t.Fatalf("truncated summary should fall back without failing compaction, got err=%v", err)
	}
	if httpCalls.Load() != 1 {
		t.Fatalf("flat summary should make 1 HTTP attempt (fork skipped), got %d", httpCalls.Load())
	}
	for _, m := range out {
		if strings.Contains(m.Content, "HALF-WRITTEN-SUMMARY-DO-NOT-KEEP") {
			t.Fatal("incomplete truncated summary leaked into replacement history")
		}
	}
	joined := ""
	for _, m := range out {
		joined += m.Content + "\n"
	}
	if !strings.Contains(joined, "PREVIOUS-GOOD-SUMMARY-XYZ") {
		t.Fatalf("fallback did not retain previous summary or checkpoint facts: %s", joined[:min(500, len(joined))])
	}
	hasNotice := false
	for _, n := range notices {
		if strings.Contains(n, "discarded") {
			hasNotice = true
		}
	}
	if !hasNotice || usage.TotalTokens != 120 {
		t.Fatalf("missing truncation fallback notice or lost usage: notices=%v usage=%+v", notices, usage)
	}
}

func TestUserHardRulesAndRoleContextSurviveMultipleCompactions(t *testing.T) {
	c := &Config{
		ContextLimit:   DefaultContextLimit,
		CompactGapPass: newBool(false),
		CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
			return "## Goal\nSummarized model output without hard rules", llm.Usage{}, nil
		},
	}
	ruleVerbatim := "你以后必须先跑测试再交付，不准跳过验证，规则原话 VERY-LONG-RULE-MARKER"
	roleVerbatim := "<nookchat_role_context>Persona-ALPHA-100%</nookchat_role_context>"
	hist := []llm.Message{
		{Role: "user", Kind: "task", Content: roleVerbatim + "\n实现登录功能"},
		{Role: "assistant", Content: "开始实现"},
		{Role: "user", Kind: "task", Content: ruleVerbatim},
	}
	out1, _, err := c.Compact(context.Background(), hist)
	if err != nil {
		t.Fatal(err)
	}
	findKind := func(msgs []llm.Message, kind string) string {
		for _, m := range msgs {
			if m.Kind == kind {
				return m.Content
			}
		}
		return ""
	}
	if b := findKind(out1, userHardRulesKind); !strings.Contains(b, ruleVerbatim) {
		t.Fatalf("hard rules block missing verbatim rule: %q", b)
	}
	if r := findKind(out1, roleContextKind); !strings.Contains(r, roleVerbatim) {
		t.Fatalf("role context block missing verbatim persona: %q", r)
	}
	// Fixed position immediately after summary message.
	for i, m := range out1 {
		if m.Kind == "summary" {
			if i+1 >= len(out1) || out1[i+1].Kind != userHardRulesKind {
				t.Fatal("<user-hard-rules> message not immediately after summary message")
			}
			break
		}
	}

	// Second compaction: original task/rule was folded out of narration, yet verbatim rules carry forward.
	hist2 := append(append([]llm.Message(nil), out1...),
		llm.Message{Role: "user", Kind: "task", Content: "继续下一部分"},
		llm.Message{Role: "user", Kind: "task", Content: "Must never push to main without approval"},
	)
	out2, _, err := c.Compact(context.Background(), hist2)
	if err != nil {
		t.Fatal(err)
	}
	b2 := findKind(out2, userHardRulesKind)
	if !strings.Contains(b2, ruleVerbatim) || !strings.Contains(b2, "Must never push to main without approval") {
		t.Fatalf("hard rules lost or corrupted across second compaction: %q", b2)
	}
	if strings.Count(b2, ruleVerbatim) != 1 {
		t.Fatalf("hard rules dedup failed: count=%d", strings.Count(b2, ruleVerbatim))
	}
	if r2 := findKind(out2, roleContextKind); r2 != roleVerbatim {
		t.Fatalf("role context changed across compaction: %q", r2)
	}
}

func TestCompactGapPassAppendsLLMSupplementAndUsage(t *testing.T) {
	var gapCalls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gapCalls.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"- gap supplement: missing_gap_file.go needs wiring next\"}}]}\n\ndata: {\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":10,\"total_tokens\":60}}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()

	c := &Config{
		Client:       &llm.Client{API: "chat", BaseURL: srv.URL, APIKey: "k", Model: "m", MaxTokens: 512},
		Exec:         &tools.Executor{Root: t.TempDir()},
		ContextLimit: 20000,
		CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
			return "Generic progress summary.", llm.Usage{PromptTokens: 100, CompletionTokens: 20, TotalTokens: 120}, nil
		},
	}
	history := []llm.Message{{Role: "user", Kind: "task", Content: "Fix missing_gap_file.go next"}}
	out, usage, err := c.Compact(context.Background(), history)
	if err != nil {
		t.Fatal(err)
	}
	if gapCalls.Load() != 1 {
		t.Fatalf("expected 1 gap LLM call for missing candidates, got %d", gapCalls.Load())
	}
	joined := ""
	for _, m := range out {
		if m.Kind == "summary" {
			joined = m.Content
		}
	}
	if !strings.Contains(joined, "gap supplement: missing_gap_file.go") {
		t.Fatalf("gap LLM supplement not appended to summary: %s", joined)
	}
	if usage.TotalTokens != 180 || usage.CompletionTokens != 30 {
		t.Fatalf("gap token usage not added to compaction usage: %+v", usage)
	}
}

func TestCompactGapPassSkipsLLMWhenCoveredAndFallsBackOnFailure(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusInternalServerError)
		fmt.Fprint(w, "boom")
	}))
	defer srv.Close()
	c := &Config{Client: &llm.Client{API: "chat", BaseURL: srv.URL, APIKey: "k", Model: "m", MaxTokens: 256}}

	// All identifiers covered -> skip LLM, unchanged summary.
	s, u := c.runCompactGapPass(context.Background(), "Everything about covered_file_xyz.go is done.", []llm.Message{{Role: "user", Content: "edit covered_file_xyz.go"}}, "")
	if s != "Everything about covered_file_xyz.go is done." || u.TotalTokens != 0 || calls.Load() != 0 {
		t.Fatalf("covered summary did not skip LLM: s=%q u=%+v calls=%d", s, u, calls.Load())
	}

	// Failure on gap endpoint must NOT fail compaction or lose uncovered path: mechanical fallback.
	s2, _ := c.runCompactGapPass(context.Background(), "Short summary.", []llm.Message{{Role: "user", Content: "still must handle missing_deep_path_42.go"}}, "")
	if calls.Load() != 1 || !strings.Contains(s2, "missing_deep_path_42.go") {
		t.Fatalf("failure fallback did not append uncovered path mechanically: %q calls=%d", s2, calls.Load())
	}
}

func TestCompactThrashSuspendsAndRearms(t *testing.T) {
	s := compactThrashState{}
	s.noteCompacted()
	if !s.verify(7200, 7000) || !s.suspended {
		t.Fatal("expected suspension when measured tokens still >= budget after compaction")
	}
	if s.allow(6900, 7000, 10000) {
		t.Fatal("should stay suspended above 0.85*budget (5950) and below ceiling")
	}
	if !s.allow(5900, 7000, 10000) {
		t.Fatal("expected re-arm after drop below 0.85*budget")
	}
	// Growth re-arm with larger window: growthStep = max(8192, contextLimit/10).
	s.noteCompacted()
	s.verify(72000, 70000)
	if s.allow(77000, 70000, 100000) {
		t.Fatal("5000 growth below growthStep 10000 should not re-arm")
	}
	if !s.allow(82000, 70000, 100000) {
		t.Fatal("10000 growth >= growthStep should re-arm")
	}

	// Loop-level maybeCompact respects suspension and does not call LLM compaction repeatedly.
	compactCalls := 0
	c := &Config{ContextLimit: 10000, LastPromptTokens: 7200, CompactGapPass: newBool(false),
		CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
			compactCalls++
			return "summary", llm.Usage{}, nil
		}}
	c.lastPromptEstimate = 1000
	tr := &taskRun{c: c, ctx: context.Background(), msgs: []llm.Message{{Role: "user", Kind: "task", Content: "task"}}}
	c.compactThrash.suspended = true
	c.compactThrash.suspendedAtTokens = 7200
	if err := tr.maybeCompact(); err != nil {
		t.Fatal(err)
	}
	if compactCalls != 0 {
		t.Fatal("auto-compaction called LLM while thrash guard suspended")
	}
}

func TestUserHardRulesBoundsOversizedSingleRule(t *testing.T) {
	longRule := "必须保留这条完整原话：" + strings.Repeat("abcdefghij", 600) // 6000+ chars, no keywords needed after first
	hist := []llm.Message{{Role: "user", Kind: "task", Content: longRule}}
	block := collectUserHardRules(hist)
	norm := normalizeRuleLine(longRule)
	if len(block) > maxHardRuleBytes {
		t.Fatalf("block = %d bytes, want <= %d", len(block), maxHardRuleBytes)
	}
	if len(block) >= len(norm) || !strings.Contains(block, "rule entry truncated") {
		t.Fatalf("oversized single rule was not bounded: len=%d", len(block))
	}
	if !strings.Contains(block, "必须保留这条完整原话") || !strings.Contains(block, strings.Repeat("abcdefghij", 5)) {
		t.Fatal("bounded excerpt lost the rule's beginning or tail")
	}
}
