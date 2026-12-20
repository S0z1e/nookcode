package rpc

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"nook/internal/agent"
	"nook/internal/approvalmode"
	"nook/internal/tools"
)

func TestApprovalApproveAndDeny(t *testing.T) {
	for _, tc := range []struct {
		name     string
		approved bool
	}{
		{"approve", true},
		{"deny", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			content := strings.Repeat("中", 300) + "TAIL?"
			d, _, root, _ := startTestDriver(t, "suggest", []fakeStep{
				{kind: "tool", tool: "write", args: map[string]any{"path": "u.txt", "content": content}},
				{kind: "text", text: "OK, noted."},
			})
			d.send(map[string]any{"id": "p1", "type": "prompt", "message": "Write hello to u.txt"})
			d.waitFor("response", 5*time.Second)
			appr := d.waitFor("approval_request", 5*time.Second)
			if appr["tool"] != "write" {
				t.Fatalf("approval tool = %v, want write", appr["tool"])
			}
			if args, ok := appr["args"].(map[string]any); !ok || args["content"] != content {
				t.Fatal("approval_request lost full content")
			}
			id, _ := appr["id"].(string)
			if id == "" {
				t.Fatal("approval_request has no id")
			}
			d.send(map[string]any{"id": "a1", "type": "approval_response", "approval_id": id, "approved": tc.approved})
			resp := d.waitFor("response", 5*time.Second)
			if resp["type"] != "response" {
				t.Fatalf("approval_response reply = %v", resp)
			}
			settled := d.waitFor("agent_settled", 10*time.Second)
			if settled["error"] != nil {
				t.Fatalf("settled with error: %v", settled["error"])
			}
			_, err := os.Stat(filepath.Join(root, "u.txt"))
			if tc.approved && err != nil {
				t.Fatalf("approved write did not happen: %v", err)
			}
			if !tc.approved && err == nil {
				t.Fatal("denied write happened anyway")
			}
			d.quit(t)
		})
	}
}

func TestRPCSwitchToAutoKeepsMandatoryApprovalsPending(t *testing.T) {
	s, _ := usageRegressionServer(t, false)
	s.app.Cfg.SetApprovalMode(approvalmode.AskForApproval)
	s.app.Cfg.Exec.Sandbox = true
	s.approvals.pending = map[string]dialogEntry[agent.ApprovalRequest, bool]{
		"git":       {ch: make(chan dialogResult[bool], 1), meta: agent.ApprovalRequest{ToolName: tools.GitStatusTool}},
		"protected": {ch: make(chan dialogResult[bool], 1), meta: agent.ApprovalRequest{ToolName: "write", Protected: true}},
		"ordinary":  {ch: make(chan dialogResult[bool], 1), meta: agent.ApprovalRequest{ToolName: "bash"}},
	}
	ordinary := s.approvals.pending["ordinary"].ch
	s.handleSetApprovalMode(Request{Mode: approvalmode.Auto})
	if len(s.approvals.pending) != 2 || s.approvals.pending["git"].ch == nil || s.approvals.pending["protected"].ch == nil {
		t.Fatalf("switch released a mandatory approval: %+v", s.approvals.pending)
	}
	select {
	case result := <-ordinary:
		if !result.ans || result.err != nil {
			t.Fatalf("ordinary pending approval = %+v", result)
		}
	default:
		t.Fatal("switch did not release the ordinary approval")
	}
}

func TestRPCSwitchesToAutomaticApproval(t *testing.T) {
	d, _, root, _ := startTestDriver(t, "ask-for-approval", []fakeStep{
		{kind: "tool", tool: "write", args: map[string]any{"path": "reviewed.txt", "content": "approved"}},
		{kind: "text", text: "APPROVE"},
		{kind: "text", text: "Done."},
	})
	d.send(map[string]any{"id": "set", "type": "set_approval_mode", "mode": "approve-for-me"})
	resp := d.waitForResponse("set", 5*time.Second)
	if data, ok := resp["data"].(map[string]any); !ok || data["mode"] != "approve-for-me" {
		t.Fatalf("mode switch = %v", resp)
	}
	d.send(map[string]any{"id": "state", "type": "prompt", "message": "/permissions"})
	resp = d.waitForResponse("state", 5*time.Second)
	if data, ok := resp["data"].(map[string]any); !ok || data["mode"] != "approve-for-me" {
		t.Fatalf("permissions state = %v", resp)
	}
	d.send(map[string]any{"id": "p", "type": "prompt", "message": "Write reviewed.txt"})
	d.waitForResponse("p", 5*time.Second)
	review := d.waitFor("approval_review", 5*time.Second)
	if review["decision"] != "approved" || review["tool"] != "write" || review["invocation_id"] == "" {
		t.Fatalf("review = %v", review)
	}
	d.waitFor("agent_settled", 5*time.Second)
	for _, ev := range d.pending {
		if ev["type"] == "approval_request" {
			t.Fatalf("automatic review opened a manual approval: %v", ev)
		}
	}
	got, err := os.ReadFile(filepath.Join(root, "reviewed.txt"))
	if err != nil || string(got) != "approved" {
		t.Fatalf("approved write = %q, err=%v", got, err)
	}
	d.quit(t)
}

func TestTwoApprovalsInOneTurn(t *testing.T) {
	d, _, root, _ := startTestDriver(t, "suggest", []fakeStep{
		{kind: "tool", tool: "write", args: map[string]any{"path": "u.txt", "content": "hello"}},
		{kind: "tool", tool: "bash", args: map[string]any{"command": "cat u.txt"}},
		{kind: "text", text: "All done."},
	})
	d.send(map[string]any{"id": "p1", "type": "prompt", "message": "Write hello to u.txt, then show it with cat"})
	d.waitFor("response", 5*time.Second)
	for _, wantTool := range []string{"write", "bash"} {
		appr := d.waitFor("approval_request", 5*time.Second)
		if appr["tool"] != wantTool {
			t.Fatalf("approval tool = %v, want %s", appr["tool"], wantTool)
		}
		id, _ := appr["id"].(string)
		d.send(map[string]any{"id": "a-" + wantTool, "type": "approval_response", "approval_id": id, "approved": true})
		resp := d.waitFor("response", 5*time.Second)
		if resp["type"] != "response" {
			t.Fatalf("approval_response reply = %v", resp)
		}
	}
	settled := d.waitFor("agent_settled", 10*time.Second)
	if settled["error"] != nil {
		t.Fatalf("settled with error: %v", settled["error"])
	}
	content, err := os.ReadFile(filepath.Join(root, "u.txt"))
	if err != nil || string(content) != "hello" {
		t.Fatalf("u.txt = %q, err = %v", content, err)
	}
	d.quit(t)
}
