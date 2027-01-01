package agent

import (
	"strings"
	"testing"

	"nook/internal/llm"
)

func TestMessageBaseBytesCountsDocuments(t *testing.T) {
	docs := []llm.DocumentAttachment{
		{Path: "/tmp/a.md", MediaType: "text/markdown", Kind: "text", Size: 300, Text: strings.Repeat("alpha document body ", 15)},
		{Path: "/tmp/b.bin", MediaType: "application/octet-stream", Kind: "binary", Size: 1024},
		{Path: "/tmp/empty.txt", MediaType: "text/plain", Kind: "text", Size: 0, Text: ""},
	}
	for _, content := range []string{"please review", ""} {
		m := llm.Message{Role: "user", Content: content, Documents: docs}
		without := m
		without.Documents = nil
		b0, _ := messageBaseBytes(&without, len(without.Content))
		b1, _ := messageBaseBytes(&m, len(m.Content))

		wantMin := 0
		for _, doc := range docs {
			if text := doc.PromptText(); text != "" {
				wantMin += len(text)
			}
		}
		if got := b1 - b0; got < wantMin {
			t.Fatalf("content=%q: messageBaseBytes delta = %d, want >= document prompt bytes %d", content, got, wantMin)
		}
		if content != "" {
			parts := []string{content}
			for _, doc := range docs {
				parts = append(parts, doc.PromptText())
			}
			folded := m
			folded.Documents = nil
			folded.Content = strings.Join(parts, "\n\n")
			bf, _ := messageBaseBytes(&folded, len(folded.Content))
			if b1 != bf {
				t.Fatalf("messageBaseBytes with Documents (%d) != folded Content wire body (%d)", b1, bf)
			}
		}
	}
}

func TestFreshTurnFitsAndHistoryEstimateCountDocuments(t *testing.T) {
	docText := strings.Repeat("specific requirement for parser budget behaviour.\n", 600) // ~25 KB
	doc := llm.DocumentAttachment{Path: "spec.md", MediaType: "text/markdown", Kind: "text", Size: int64(len(docText)), Text: docText}
	task := llm.Message{Role: "user", Kind: "task", Content: "implement spec", Documents: []llm.DocumentAttachment{doc}}
	bare := task
	bare.Documents = nil
	turnContext := llm.Message{Role: "user", Kind: "turn_context", Content: "workspace context"}

	t.Setenv("NOOK_AUTO_COMPACT_OVERRIDE", "")
	cfg := &Config{}
	withoutTokens := estimatePromptTokens(cfg.promptView([]llm.Message{bare, turnContext}), cfg.Tools)
	expectedDocTokens := (len(doc.PromptText()) + 2) / 3
	cfg.ContextLimit = 2 * (withoutTokens + expectedDocTokens/2)

	if !cfg.FreshTurnFits(bare, turnContext) {
		t.Fatalf("bare task should fit budget: withoutTokens=%d budget=%d", withoutTokens, cfg.contextBudget())
	}
	if cfg.FreshTurnFits(task, turnContext) {
		t.Fatalf("FreshTurnFits missed %d document prompt bytes (budget=%d)", len(doc.PromptText()), cfg.contextBudget())
	}

	// Historical user message carrying Documents must also be counted in prompt estimates.
	history := []llm.Message{
		{Role: "system", Content: "sys"},
		task,
		{Role: "assistant", Content: "noted"},
	}
	historyBare := append([]llm.Message(nil), history...)
	historyBare[1] = bare
	gotBytes, _ := estimatePromptStats(history, nil)
	wantBaseBytes, _ := estimatePromptStats(historyBare, nil)
	if gotBytes-wantBaseBytes < len(doc.PromptText()) {
		t.Fatalf("history estimate delta = %d bytes, want >= %d document bytes", gotBytes-wantBaseBytes, len(doc.PromptText()))
	}

	// Precheck parity: folding Documents into Content (as app precheck does) and
	// keeping Documents on the sent task must estimate the same size (no double count).
	folded := task
	folded.Documents = nil
	folded.Content = strings.Join([]string{task.Content, doc.PromptText()}, "\n\n")
	precheckTokens := estimatePromptTokens([]llm.Message{folded}, nil)
	wireTokens := estimatePromptTokens([]llm.Message{task}, nil)
	diff := precheckTokens - wireTokens
	if diff < 0 {
		diff = -diff
	}
	if diff > 2 {
		t.Fatalf("precheck vs wire token estimate diverged: precheck=%d wire=%d", precheckTokens, wireTokens)
	}
}

func TestCompactSummaryIncludesDocumentText(t *testing.T) {
	docText := "UNIQUE_DOC_BEGIN_9f3k important architecture constraints " + strings.Repeat("detail ", 30) + " UNIQUE_DOC_END_9f3k"
	docs := []llm.DocumentAttachment{
		{Path: "/tmp/design.md", MediaType: "text/markdown", Kind: "text", Size: int64(len(docText)), Text: docText},
	}
	m := llm.Message{Role: "user", Kind: "task", Content: "read the design", Documents: docs}

	entry, err := summaryEntry(m, 4096, summaryToolBytes(4096), true)
	if err != nil {
		t.Fatalf("summaryEntry failed: %v", err)
	}
	if !strings.Contains(entry, docText) {
		t.Fatalf("summaryEntry missing document text: %q", entry)
	}

	prompt, err := BuildCompactPrompt([]llm.Message{m}, nil)
	if err != nil {
		t.Fatalf("BuildCompactPrompt failed: %v", err)
	}
	if !strings.Contains(prompt, docText) {
		t.Fatalf("compact summary prompt missing document text")
	}

	// Binary document fallback text is non-empty PromptText and should be represented;
	// empty-text docs must not produce runs of blank separators.
	bin := llm.DocumentAttachment{Path: "/tmp/archive.zip", MediaType: "application/zip", Kind: "binary", Size: 50}
	emptyText := llm.DocumentAttachment{Path: "/tmp/blank.txt", MediaType: "text/plain", Kind: "text", Size: 0, Text: ""}
	m2 := llm.Message{Role: "user", Content: "check these", Documents: []llm.DocumentAttachment{bin, emptyText}}
	entry2, err := summaryEntry(m2, 4096, summaryToolBytes(4096), true)
	if err != nil {
		t.Fatalf("summaryEntry with binary doc failed: %v", err)
	}
	if !strings.Contains(entry2, bin.PromptText()) {
		t.Fatalf("summaryEntry missing binary document prompt text: %q", entry2)
	}
	if strings.Contains(entry2, "\n\n\n") {
		t.Fatalf("summaryEntry produced blank-line noise: %q", entry2)
	}
}
