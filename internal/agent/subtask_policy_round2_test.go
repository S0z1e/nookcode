package agent

import (
	"context"
	"strings"
	"testing"

	"nook/internal/approvalmode"
	"nook/internal/llm"
	"nook/internal/tools"
)

func TestSubtaskPolicyDenialIsSingleToolRejectionNotTurnAbort(t *testing.T) {
	c := &Config{
		worker:              &investigationPeer{},
		DenyInsteadOfPrompt: true,
		Mode:                approvalmode.Suggest,
		Tools:               ToolDefs(),
		Exec:                &tools.Executor{Root: t.TempDir()},
		progress:            &turnProgress{ctx: context.Background()},
	}
	tr := &taskRun{c: c, ctx: context.Background()}
	tc := llm.ToolCall{ID: "call-pol", Type: "function", Function: llm.FunctionCall{Name: "write", Arguments: `{"path":"a.txt","content":"x"}`}}
	action, err := tr.handleApproval(approvalmode.Suggest, &tc, llm.ToolInvocation{ID: "inv-pol", ToolCallID: tc.ID}, false, "write:a.txt", nil)
	if action != toolSkipNext || err != nil {
		t.Fatalf("policy denial in subagent returned action=%v err=%v, want toolSkipNext and nil err (no turn abort)", action, err)
	}
	if len(tr.msgs) != 1 || !tr.msgs[0].ToolError || !strings.Contains(tr.msgs[0].Content, "policy denied") {
		t.Fatalf("expected single tool policy-denial message appended, got %+v", tr.msgs)
	}
}
