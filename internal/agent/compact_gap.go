package agent

import (
	"context"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"nook/internal/llm"
)

// Post-summary gap check (borrowed from Alma's compaction gap pass, bounded for
// nookcode): code extracts verbatim identifiers and short user rule lines from
// the pre-compaction context that the summary did not carry verbatim. Only
// uncovered items go to a single low-effort, tool-free, short-timeout LLM call.
// Any failure/timeout/invalid output falls back to a bounded mechanical list so
// compaction itself never fails. Hard rules and role context are independently
// attached by code in replacement messages regardless of gap-pass outcome.

const (
	maxGapCandidates    = 20
	maxGapItemChars     = 180
	maxGapLLMReply      = 2400
	maxGapFallbackChars = 1400
)

var gapIdentifierPatterns = []*regexp.Regexp{
	regexp.MustCompile(`https?://[^\s"'` + "`" + `<>]{6,140}`),
	regexp.MustCompile(`(?:/[\w.-]+){2,}/?`),
	regexp.MustCompile(`[A-Za-z0-9_.-]+\.(?:go|py|js|ts|tsx|jsx|json|md|yml|yaml|toml|sh|rs|java|kt|cc|cpp|h|vue|sql)(?::\d+)?`),
	regexp.MustCompile(`\b[A-Za-z_][A-Za-z0-9_.]*\(\)`),
	regexp.MustCompile(`--[a-z][a-z0-9-]{1,40}`),
	regexp.MustCompile(`\b[0-9a-f]{12,40}\b`),
}

// extractIdentifiers pulls concrete file paths, URLs, symbols, flags and IDs.
func extractIdentifiers(text string) []string {
	seen := make(map[string]bool)
	var out []string
	add := func(v string) {
		v = strings.TrimSpace(strings.TrimRight(v, ".,;:"))
		if len(v) < 4 || len(v) > maxGapItemChars || seen[v] {
			return
		}
		// Project rule files are delivered fresh by the harness after compaction
		// and are never summary content.
		base := v
		if !strings.ContainsAny(base, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ/.-_") {
			return
		}
		if idx := strings.LastIndexByte(base, '/'); idx >= 0 {
			base = base[idx+1:]
		}
		if base == "AGENTS.md" || base == "CLAUDE.md" || strings.Contains(v, "[Earlier project guidance") {
			return
		}
		seen[v] = true
		out = append(out, v)
	}
	for _, re := range gapIdentifierPatterns {
		for _, m := range re.FindAllString(text, 200) {
			add(m)
			if len(out) >= 400 {
				return out
			}
		}
	}
	// Short inline-code spans (commands, function signatures, error fragments).
	parts := strings.Split(text, "`")
	for i := 1; i+1 < len(parts); i += 2 {
		part := strings.TrimSpace(parts[i])
		if len(part) >= 4 && len(part) <= maxGapItemChars && !strings.Contains(part, "\n") {
			add(part)
		}
	}
	return out
}

func (c *Config) compactGapPassEnabled() bool {
	return c == nil || c.CompactGapPass == nil || *c.CompactGapPass
}

func collectGapCandidates(history []llm.Message, checkpointContent string) []string {
	var corpus strings.Builder
	corpus.WriteString(checkpointContent)
	var ruleShort []string
	for i := range history {
		m := &history[i]
		if m.Kind == userHardRulesKind || m.Kind == roleContextKind || m.Kind == searchedToolsKind {
			continue
		}
		corpus.WriteByte('\n')
		corpus.WriteString(m.Content)
		for _, tc := range m.ToolCalls {
			corpus.WriteByte(' ')
			corpus.WriteString(tc.Function.Name)
			corpus.WriteByte(' ')
			corpus.WriteString(truncateForSummary(tc.Function.Arguments, 300))
		}
		if isRealUserInstruction(m) {
			text := normalizeRuleLine(userInstructionText(m.Content))
			if len(text) <= 120 && isHardRuleText(text) {
				ruleShort = append(ruleShort, text)
			}
		}
	}
	ids := extractIdentifiers(corpus.String())
	out := append([]string(nil), ids...)
	for _, r := range ruleShort {
		out = append(out, r)
	}
	return out
}

func mechanicalGapAppend(summary string, uncovered []string) string {
	if len(uncovered) == 0 {
		return summary
	}
	var b strings.Builder
	b.WriteString(summary)
	b.WriteString("\n\nAdditional preserved details:\n")
	used := b.Len() - len(summary)
	added := 0
	for _, item := range uncovered {
		if added >= 12 || used+len(item)+3 > maxGapFallbackChars {
			break
		}
		b.WriteString("- ")
		b.WriteString(item)
		b.WriteByte('\n')
		used += len(item) + 3
		added++
	}
	if added == 0 {
		return summary
	}
	return b.String()
}

func (c *Config) runCompactGapPass(ctx context.Context, summary string, history []llm.Message, checkpointContent string) (string, llm.Usage) {
	if !c.compactGapPassEnabled() {
		return summary, llm.Usage{}
	}
	candidates := collectGapCandidates(history, checkpointContent)
	var missing []string
	for _, cand := range candidates {
		if !strings.Contains(summary, cand) {
			missing = append(missing, cand)
			if len(missing) >= maxGapCandidates {
				break
			}
		}
	}
	if len(missing) == 0 {
		return summary, llm.Usage{}
	}
	if c.Client == nil || c.Client.BaseURL == "" {
		return mechanicalGapAppend(summary, missing), llm.Usage{}
	}

	gapCtx, cancel := context.WithTimeout(ctx, 25*time.Second)
	defer cancel()
	client := c.Client.Clone()
	client.Effort = "low"
	// Reasoning models consume thinking tokens from MaxTokens; 1024 was fully
	// eaten by reasoning on hy4 leaving zero visible audit output.
	if client.MaxTokens <= 0 || client.MaxTokens > 2048 {
		client.MaxTokens = 2048
	}
	var userList strings.Builder
	for i, item := range missing {
		userList.WriteString("- [")
		userList.WriteString(strconv.Itoa(i + 1))
		userList.WriteString("] ")
		userList.WriteString(item)
		userList.WriteByte('\n')
	}
	gapMsgs := []llm.Message{
		{Role: "system", Content: "You audit a compaction handoff note for critical omissions. Reply with ONLY a concise Markdown bullet list of missing items that the successor coding agent genuinely still needs (verbatim paths, symbols, commands, open errors, or standing user rules). Omit finished trivia, duplicate facts, and rules already implied. If nothing on the list is needed, reply exactly NONE. Do not call tools and do not write a new summary."},
		{Role: "user", Content: "<summary>\n" + truncateForSummary(summary, 24000) + "\n</summary>\n\nItems absent verbatim from the summary:\n" + userList.String()},
	}
	reply, u, err := client.Chat(gapCtx, gapMsgs, nil, nil)
	if err != nil || ctx.Err() != nil {
		return mechanicalGapAppend(summary, missing), u
	}
	text := strings.TrimSpace(reply.Content)
	if text == "" || len(text) > maxGapLLMReply || !utf8.ValidString(text) ||
		strings.Contains(text, "<user-hard-rules>") || strings.Contains(text, "nookchat_role_context") {
		return mechanicalGapAppend(summary, missing), u
	}
	if strings.EqualFold(strings.TrimRight(text, "."), "NONE") {
		return summary, u
	}
	text = strings.TrimPrefix(strings.TrimSuffix(text, "```"), "```markdown")
	text = strings.TrimSpace(text)
	return summary + "\n\nAdditional preserved details:\n" + text, u
}
