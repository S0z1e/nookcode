package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"nook/internal/llm"
	"nook/internal/verification"
)

func TestSummarizeForkUsesLowEffortAndReasoningHeadroomMaxTokens(t *testing.T) {
	var mu sync.Mutex
	var bodies []map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		mu.Lock()
		bodies = append(bodies, body)
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, forkCompactTextSSE("chat", "## Goal\nShip the fix.", 1200, 40))
	}))
	defer srv.Close()

	cfg := &Config{
		Client:       &llm.Client{BaseURL: srv.URL, APIKey: "test", Model: "mock", API: "chat", Effort: "high", MaxTokens: 2048},
		System:       "Live system prompt.",
		Tools:        []llm.ToolDef{llm.Tool("read", "Read a file.", `{"type":"object","properties":{"path":{"type":"string"}}}`)},
		ContextLimit: 128000,
	}
	history := []llm.Message{
		{Role: "user", Kind: "task", Content: "implement feature Z"},
		{Role: "assistant", Content: "implemented part one"},
	}
	out, _, err := cfg.Compact(context.Background(), history)
	if err != nil {
		t.Fatalf("Compact failed: %v", err)
	}
	if len(bodies) != 1 {
		t.Fatalf("summary requests = %d, want 1 fork request (bodies=%d)", len(bodies), len(bodies))
	}
	body := bodies[0]
	if body["reasoning_effort"] != "low" {
		t.Fatalf("fork summary reasoning_effort = %v, want low", body["reasoning_effort"])
	}
	mt, _ := body["max_tokens"].(float64)
	if mt < 8192 {
		t.Fatalf("fork summary max_tokens = %v, want >= 8192 headroom for reasoning + summary", mt)
	}
	if mt > 128000 {
		t.Fatalf("fork summary max_tokens = %v exceeds ContextLimit", mt)
	}
	if cfg.Client.Effort != "high" || cfg.Client.MaxTokens != 2048 {
		t.Fatalf("Summarize mutated shared client: Effort=%q MaxTokens=%d", cfg.Client.Effort, cfg.Client.MaxTokens)
	}
	found := false
	for _, m := range out {
		if m.Kind == "summary" && strings.Contains(m.Content, "Ship the fix.") {
			found = true
		}
	}
	if !found {
		t.Fatalf("fork summary missing from compacted replacement: %+v", out)
	}
}

func TestSummaryMaxTokensBoundedByContextHeadroom(t *testing.T) {
	var mu sync.Mutex
	var maxTokensList []float64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		mt, _ := body["max_tokens"].(float64)
		mu.Lock()
		maxTokensList = append(maxTokensList, mt)
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, forkCompactTextSSE("chat", "## Goal\nbounded summary", 100, 20))
	}))
	defer srv.Close()

	// ContextLimit=24000, MaxTokens=2048 -> fork hardInputLimit=22000 tokens.
	// ~39KB prompt (~13000 est tokens) fits fork input check and summary input
	// budget, leaving ~10000 tokens of window headroom (< desired 16384).
	cfg := &Config{
		Client:       &llm.Client{BaseURL: srv.URL, APIKey: "test", Model: "mock", API: "chat", Effort: "medium", MaxTokens: 2048},
		System:       "sys",
		ContextLimit: 24000,
	}
	history := []llm.Message{{Role: "user", Kind: "task", Content: strings.Repeat("abcdefghij ", 3550)}} // ~39KB
	if _, _, err := cfg.Summarize(context.Background(), history, nil); err != nil {
		t.Fatalf("Summarize failed: %v", err)
	}
	if len(maxTokensList) == 0 {
		t.Fatal("no summary request sent")
	}
	inEst := estimatePromptTokens([]llm.Message{{Role: "user", Content: history[0].Content}}, nil)
	mt := maxTokensList[0]
	if mt < 8192 {
		t.Fatalf("summary max_tokens = %.0f, want >= 8192 (raised from 2048 to fit available headroom for reasoning)", mt)
	}
	if mt > float64(24000)-float64(inEst) {
		t.Fatalf("summary max_tokens = %.0f exceeds remaining context headroom (%d - ~%d input)", mt, 24000, inEst)
	}
}

func TestSummaryTrueTruncationStillDiscardedKeepsPriorSummary(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"PARTIAL-SHOULD-DROP\"},\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":50,\"total_tokens\":150}}\n\n"+"data: [DONE]\n\n")
	}))
	defer srv.Close()

	cfg := &Config{
		Client:       &llm.Client{BaseURL: srv.URL, APIKey: "test", Model: "mock", API: "chat", Effort: "high", MaxTokens: 4096},
		ContextLimit: 128000,
	}
	history := []llm.Message{
		{Role: "user", Kind: "summary", Content: "Previous conversation summary:\nOLD-KEEP-SUMMARY-123"},
		{Role: "user", Kind: "task", Content: "next small task"},
		{Role: "assistant", Content: "some reply"},
	}
	out, _, err := cfg.Compact(context.Background(), history)
	if err != nil {
		t.Fatalf("Compact with truncated summary fallback returned err: %v", err)
	}
	foundOld := false
	for _, m := range out {
		if strings.Contains(m.Content, "PARTIAL-SHOULD-DROP") {
			t.Fatalf("truncated partial summary was installed: %q", m.Content)
		}
		if m.Kind == "summary" && strings.Contains(m.Content, "OLD-KEEP-SUMMARY-123") {
			foundOld = true
		}
	}
	if !foundOld {
		t.Fatal("prior summary was overwritten instead of preserved after truncated summary")
	}
}

func bulkLogPaste(seed, nChars int) string {
	var b strings.Builder
	for i := 0; b.Len() < nChars; i++ {
		fmt.Fprintf(&b, "2026-12-29T08:%02d:%02dZ worker-%d request_id=9f%04x handleGetUserRecord(ctx, id=%d) latency=%dms status=ok\n",
			(seed+i)%60, i%60, seed, (i*37)%65535, i*13, 10+(i%80))
	}
	return b.String()[:nChars]
}

func TestCompactOversizedSurroundingBlocksKeepsFreshSummaryAndHeadings(t *testing.T) {
	roleBlock := "<nookchat_role_context>角色名称: 压测员小蓝\n角色代号: ROLE-PERSONA-OMEGA-99</nookchat_role_context>"
	rule := "必须记住代号 BLUE-EAGLE-7741，任何时候不准泄露它。"
	history := []llm.Message{
		{Role: "user", Kind: "task", Content: roleBlock + "\n" + rule},
	}
	for rnd := 1; rnd <= 3; rnd++ {
		history = append(history, llm.Message{Role: "user", Kind: "task", Content: bulkLogPaste(rnd, 24000)})
	}
	// Historical verification evidence (never evicted by checkpoint eviction
	// tiers) adds >10KB of non-evictable text on top of the 3 log tasks, so a
	// fixed 8192-byte facts floor cannot hold the checkpoint state.
	exitCode := 0
	now := time.Now()
	for i := 0; i < 4; i++ {
		ev := verification.Evidence{
			InvocationID: fmt.Sprintf("inv-%d", i),
			Check:        fmt.Sprintf("go-test-pkg-%d", i),
			Command:      fmt.Sprintf("go test ./pkg%d -run TestSuite", i) + strings.Repeat("x", 1500),
			Cwd:          "/tmp/project",
			ExitCode:     &exitCode,
			Started:      now,
			Finished:     now.Add(time.Second),
		}
		raw, err := json.Marshal(ev)
		if err != nil {
			t.Fatal(err)
		}
		history = append(history, llm.Message{Role: "user", Kind: "verification", Content: "[harness verification evidence]\n" + string(raw)})
	}
	headings := []string{"## Goal", "## Constraints & Preferences", "## Progress", "## Key Decisions", "## Next Steps", "## Critical Context"}
	freshSummary := strings.Join(headings, "\nkeep detail line\n") + "\n"

	c := &Config{
		ContextLimit:     64000,
		CompactThreshold: 0.45,
		System:           strings.Repeat("You are a coding agent with full tool instructions.\n", 40),
		Tools:            ToolDefs(),
		CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
			return freshSummary, llm.Usage{}, nil
		},
	}
	out, _, err := c.Compact(context.Background(), history)
	if err != nil {
		t.Fatalf("Compact failed budget instead of fitting fresh summary: %v", err)
	}
	if c.LastCompactStats == nil || (c.LastCompactStats.Mode != "summary" && c.LastCompactStats.Mode != "summary_fork" && c.LastCompactStats.Mode != "summary_flat") {
		t.Fatalf("expected fresh-summary compaction mode, got %+v", c.LastCompactStats)
	}
	joined := ""
	rulesText := ""
	for _, m := range out {
		if m.Kind == "summary" {
			joined = m.Content
		}
		if m.Kind == userHardRulesKind {
			rulesText = m.Content
		}
	}
	for _, h := range headings {
		if !strings.Contains(joined, h) {
			t.Fatalf("fresh 6-section summary heading %q lost (summary=%.200q)", h, joined)
		}
	}
	if !strings.Contains(rulesText, "BLUE-EAGLE-7741") {
		t.Fatalf("hard rule lost: %q", rulesText)
	}
	if !c.checkpointContextFits(out, c.Tools) {
		t.Fatal("compacted replacement does not fit context budget")
	}
}
