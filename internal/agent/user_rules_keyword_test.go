package agent

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"nook/internal/llm"
)

func TestHardRuleKeywordsRequireExplicitStrongMarkers(t *testing.T) {
	casual := []string{
		"don't forget the docs, always run lint, you must check the output",
		"不要改这个文件，优先看日志，不能这样，别动配置",
		"Please do not push yet; never mind the warning",
	}
	hist := []llm.Message{{Role: "user", Kind: "task", Content: "Fix the login bug"}}
	for _, s := range casual {
		hist = append(hist, llm.Message{Role: "user", Kind: "task", Content: s})
	}
	block := collectUserHardRules(hist)
	if !strings.Contains(block, "Fix the login bug") {
		t.Fatalf("first real instruction missing: %q", block)
	}
	for _, s := range casual {
		if strings.Contains(block, s) {
			t.Fatalf("casual message with broad keyword was collected: %q", s)
		}
	}

	strong := []string{
		"必须保留数据库迁移 MIG-CN-1",
		"严禁删除审计日志 AUDIT-CN-2",
		"禁止绕过确认流程 CONFIRM-CN-3",
		"不得修改许可证文件 LICENSE-CN-4",
		"请记住交付前跑全量测试 TEST-CN-5",
		"一定要保留回滚脚本 ROLLBACK-CN-6",
		"务必保留变更记录 CHANGELOG-CN-7",
		"这很重要：兼容旧配置 COMPAT-CN-8",
		"不可违反：租户隔离 TENANT-CN-9",
		"Remember to keep the public API stable API-EN-1",
		"IMPORTANT: never drop existing migrations MIG-EN-2",
		"This is a hard rule: keep module names MODULE-EN-3",
		"This is a hard requirement: preserve config keys CONFIG-EN-4",
		"Must never force push FORCE-EN-5",
		"Never allow production writes PROD-EN-6",
		"Do not ever skip approval APPROVAL-EN-7",
	}
	hist2 := []llm.Message{{Role: "user", Kind: "task", Content: "Start"}}
	for _, s := range strong {
		hist2 = append(hist2, llm.Message{Role: "user", Kind: "task", Content: s})
	}
	block2 := collectUserHardRules(hist2)
	for _, s := range strong {
		want := normalizeRuleLine(s)
		if !strings.Contains(block2, want) {
			t.Errorf("explicit strong rule missing: %q", s)
		}
	}
}

func TestHardRuleBlockCapsItemsAndBytes(t *testing.T) {
	hist := []llm.Message{{Role: "user", Kind: "task", Content: "Start"}}
	for i := 0; i < 60; i++ {
		hist = append(hist, llm.Message{Role: "user", Kind: "task",
			Content: fmt.Sprintf("必须保留规则编号 %02d：%s", i, strings.Repeat("x", 1200))})
	}
	block := collectUserHardRules(hist)
	if len(block) > maxHardRuleBytes {
		t.Fatalf("rules block = %d bytes, want <= %d", len(block), maxHardRuleBytes)
	}
	if n := strings.Count(block, "\n- "); n > maxHardRuleItems {
		t.Fatalf("rules block has %d items, want <= %d", n, maxHardRuleItems)
	}
	if !strings.Contains(block, "additional user hard rules omitted") {
		t.Fatalf("missing overflow count note: %q", block[len(block)-160:])
	}
	if maxHardRuleBytes > 16*1024 || maxSingleHardRuleBytes >= 8*1024 {
		t.Fatal("hard rule caps were not reduced below the old 48 KiB / 8 KiB limits")
	}
}

func TestCasualTaskChatDoesNotBlowHardRuleBudget(t *testing.T) {
	c := &Config{
		ContextLimit:   16000,
		CompactGapPass: newBool(false),
		CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
			return "## Goal\nContinue", llm.Usage{}, nil
		},
	}
	hist := []llm.Message{{Role: "user", Kind: "task", Content: "Fix bug"}}
	for i := 0; i < 80; i++ {
		hist = append(hist, llm.Message{Role: "user", Kind: "task",
			Content: fmt.Sprintf("message %d: don't always must check, never mind 不要 优先 不能 别 %s", i, strings.Repeat("z", 500))})
	}
	out, _, err := c.Compact(context.Background(), hist)
	if err != nil {
		t.Fatalf("casual chat with broad keywords caused compaction failure: %v", err)
	}
	for _, m := range out {
		if m.Kind == userHardRulesKind {
			if len(m.Content) > 1024 || strings.Contains(m.Content, "message 79:") {
				t.Fatalf("casual task messages flooded hard-rule block (%d bytes)", len(m.Content))
			}
		}
	}
}
