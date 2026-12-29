package agent

import (
	"strconv"
	"strings"

	"nook/internal/llm"
	"nook/internal/textutil"
)

// User hard rules and the embedded NookChat role context are attached
// mechanically by code (never transcribed by the summary model) so they survive
// repeated compactions verbatim. Individual rules are never cut mid-sentence;
// only the count of overflow entries is summarized when the block budget caps.

const (
	userHardRulesKind = "user_hard_rules"
	roleContextKind   = "role_context"
	maxHardRuleItems  = 200
	maxHardRuleBytes  = 48 * 1024
	// Oversized pastes containing markers like "必须" are user log/code dumps,
	// not normal standing rules: bound a single entry softly while keeping
	// ordinary rules verbatim.
	maxSingleHardRuleBytes = 8 * 1024
	ruleOmissionNoteBytes  = 120
)

// boundExcerptBytes keeps both ends of s within maxBytes with an explanatory
// marker, preserving valid UTF-8.
func boundExcerptBytes(s string, maxBytes int, note string) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(s) <= maxBytes {
		return s
	}
	marker := "\n[" + note + "]\n"
	if len(marker)+16 > maxBytes {
		return textutil.Prefix(s, maxBytes)
	}
	body := maxBytes - len(marker)
	return textutil.Prefix(s, body*2/3) + marker + textutil.Suffix(s, body-body*2/3)
}

func boundRoleContextBlock(roleBlock string, maxBytes int) string {
	if roleBlock == "" || maxBytes < 256 {
		return ""
	}
	if len(roleBlock) <= maxBytes {
		return roleBlock
	}
	return boundExcerptBytes(roleBlock, maxBytes, "role context truncated to fit compaction budget; full text in archived transcript")
}

var hardRuleNeedlesLower = []string{
	"必须", "不准", "不得", "禁止", "严禁", "不要", "不能", "优先", "记住", "很重要", "一定要", "务必",
	"must", "never", "do not", "don't", "always",
}

func extractTagInner(s, tag string) (string, bool) {
	open, closeTag := "<"+tag+">", "</"+tag+">"
	start := strings.Index(s, open)
	if start < 0 {
		return "", false
	}
	end := strings.Index(s[start+len(open):], closeTag)
	if end < 0 {
		return "", false
	}
	return s[start+len(open) : start+len(open)+end], true
}

func stripTagBlocks(s, tag string) string {
	open, closeTag := "<"+tag+">", "</"+tag+">"
	for {
		start := strings.Index(s, open)
		if start < 0 {
			return s
		}
		end := strings.Index(s[start+len(open):], closeTag)
		if end < 0 {
			return s
		}
		s = s[:start] + s[start+len(open)+end+len(closeTag):]
	}
}

func extractRoleContextBlock(msgs []llm.Message) string {
	for i := range msgs {
		s := msgs[i].Content
		start := strings.Index(s, "<nookchat_role_context>")
		if start < 0 {
			continue
		}
		relEnd := strings.Index(s[start:], "</nookchat_role_context>")
		if relEnd < 0 {
			continue
		}
		return s[start : start+relEnd+len("</nookchat_role_context>")]
	}
	return ""
}

func isRealUserInstruction(m *llm.Message) bool {
	if m.Role != "user" || m.ToolError || (m.Kind != "" && m.Kind != "task") {
		return false
	}
	text := userInstructionText(m.Content)
	if text == "" || strings.HasPrefix(text, "Previous conversation summary:") || strings.HasPrefix(text, "[harness ") {
		return false
	}
	return true
}

func userInstructionText(raw string) string {
	return strings.TrimSpace(stripTagBlocks(stripTagBlocks(raw, "nookchat_role_context"), "user-hard-rules"))
}

func isHardRuleText(text string) bool {
	lower := strings.ToLower(text)
	for _, needle := range hardRuleNeedlesLower {
		if strings.Contains(lower, needle) {
			return true
		}
	}
	return false
}

func normalizeRuleLine(s string) string {
	return strings.Join(strings.Fields(s), " ")
}

func collectUserHardRules(history []llm.Message) string {
	return collectUserHardRulesBounded(history, maxHardRuleBytes)
}

func collectUserHardRulesBounded(history []llm.Message, maxBytes int) string {
	if maxBytes < 256 {
		return ""
	}
	// Never let one oversized entry exceed half the block budget, otherwise it
	// would always be skipped and drop all earlier/higher-priority rules after it.
	itemCap := min(maxSingleHardRuleBytes, max(512, maxBytes/2))
	var items []string
	seen := make(map[string]bool)
	add := func(raw string) {
		full := normalizeRuleLine(raw)
		if full == "" || seen[full] {
			return
		}
		seen[full] = true
		text := full
		if len(text) > itemCap {
			text = boundExcerptBytes(text, itemCap, "rule entry truncated; full text in archived transcript")
		}
		items = append(items, text)
	}

	// 1. Carry forward verbatim rules already preserved by earlier compactions.
	for i := range history {
		if inner, ok := extractTagInner(history[i].Content, "user-hard-rules"); ok {
			for _, line := range strings.Split(inner, "\n") {
				line = strings.TrimSpace(line)
				if strings.HasPrefix(line, "- ") {
					add(line[2:])
				}
			}
		}
	}
	// 2. First real user instruction (the initial objective).
	for i := range history {
		if isRealUserInstruction(&history[i]) {
			add(userInstructionText(history[i].Content))
			break
		}
	}
	// 3. User messages hitting explicit hard-rule / importance markers.
	for i := range history {
		if isRealUserInstruction(&history[i]) {
			text := userInstructionText(history[i].Content)
			if isHardRuleText(text) {
				add(text)
			}
		}
	}
	if len(items) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("<user-hard-rules>\n")
	count := 0
	omitted := 0
	for _, item := range items {
		if count >= maxHardRuleItems || b.Len()+len(item)+3+ruleOmissionNoteBytes > maxBytes {
			omitted++
			continue
		}
		b.WriteString("- ")
		b.WriteString(item)
		b.WriteByte('\n')
		count++
	}
	if omitted > 0 {
		// Not a "- " bullet so re-parsing this block on later compactions never
		// mistakes the count summary for a user rule.
		b.WriteString("[")
		b.WriteString(strconv.Itoa(omitted))
		b.WriteString(" additional user hard rules omitted from this block; see archived transcript]\n")
	}
	b.WriteString("</user-hard-rules>")
	return b.String()
}

func latestSummaryContent(msgs []llm.Message) string {
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Kind == "summary" {
			s := strings.TrimSpace(msgs[i].Content)
			return strings.TrimSpace(strings.TrimPrefix(s, "Previous conversation summary:"))
		}
	}
	return ""
}
