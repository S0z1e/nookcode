package agent

import (
	"strconv"
	"strings"

	"nook/internal/llm"
	"nook/internal/textutil"
)

// User hard rules and the embedded NookChat role context are attached
// mechanically by code (never transcribed by the summary model) so they survive
// repeated compactions verbatim. The block has a deliberately small budget so it
// cannot crowd out the checkpoint; oversized entries keep bounded excerpts and
// overflow is reported by count.

const (
	userHardRulesKind = "user_hard_rules"
	roleContextKind   = "role_context"
	maxHardRuleItems  = 24
	maxHardRuleBytes  = 16 * 1024
	// Oversized pastes containing markers like "必须" are user log/code dumps,
	// not normal standing rules: bound a single entry so a few dumps cannot
	// consume the whole block.
	maxSingleHardRuleBytes = 4 * 1024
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

// hardRuleNeedlesLower is intentionally conservative: only explicit, standing
// directives are promoted into the compaction block. Conversational words such
// as don't / do not / always / must / never or 不要 / 不能 / 优先 / 别 are
// common in ordinary task talk and used to pull nearly every message into the
// block, competing with the checkpoint budget and making old constraints hard
// to drop. English requires a directive phrase or label, not a bare modal.
var hardRuleNeedlesLower = []string{
	"必须", "严禁", "禁止", "不得", "不准", "记住", "请记住", "一定要", "务必", "很重要", "不可违反",
	"must never", "never allow", "never permit", "remember to", "important:", "important：", "hard rule", "hard requirement", "do not ever",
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
		m := &msgs[i]
		// Role context is trusted persona input, never tool output or another
		// injected/untrusted message that merely embeds the tag text.
		trusted := m.Kind == roleContextKind || m.Role == "system" || isRealUserInstruction(m)
		if !trusted && m.Role == "user" && (m.Kind == "" || m.Kind == "task") && !m.ToolError &&
			strings.HasPrefix(strings.TrimSpace(m.Content), "<nookchat_role_context>") &&
			strings.TrimSpace(stripTagBlocks(m.Content, "nookchat_role_context")) == "" {
			// A real user task message that consists solely of the role wrapper
			// (isRealUserInstruction needs task text after stripping tags).
			trusted = true
		}
		if !trusted {
			continue
		}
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
	// Only code-generated rule blocks are authoritative; the same tags inside
	// any other history message (tool results, web/MCP output, pasted text) are
	// untrusted content and must never become standing rules.
	for i := range history {
		if history[i].Kind != userHardRulesKind {
			continue
		}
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
