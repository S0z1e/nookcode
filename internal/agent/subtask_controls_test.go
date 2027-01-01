package agent

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"nook/internal/llm"
	"nook/internal/plugins"
	"nook/internal/session"
	"nook/internal/subagents"
	"nook/internal/tools"
)

func TestSubtaskStepsForProfile(t *testing.T) {
	var none SubtaskSteps
	if none.stepsFor(delegateProfileExplore, false, 8) != 8 || none.stepsFor(delegateProfileCoder, true, 20) != 20 {
		t.Fatal("zero overrides must keep the defaults")
	}
	s := SubtaskSteps{Explore: 30, Reviewer: 40, Coder: 90}
	if s.stepsFor(delegateProfileExplore, false, 8) != 30 || s.stepsFor(delegateProfileReviewer, false, 12) != 40 ||
		s.stepsFor(delegateProfileCoder, true, 20) != 90 || s.stepsFor("", true, 20) != 90 {
		t.Fatalf("stepsFor ignored an override: %+v", s)
	}
	if (&Config{}).subtaskTimeout() != subtaskTimeout || (&Config{SubtaskTimeout: time.Hour}).subtaskTimeout() != time.Hour {
		t.Fatal("subtaskTimeout did not honor the configured value")
	}
}

func TestInvestigationSpecStepCaps(t *testing.T) {
	c := subtaskConfig(t)
	c.Client = &llm.Client{API: "chat", Model: "m"}
	spec := func(agentType *subagents.Type) *investigationSpec {
		t.Helper()
		store, err := c.Session.NewSubtask()
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = store.Close() })
		s, err := c.investigationSpec(store, llm.ToolInvocation{ID: "inv"}, nil, approvalIntent{}, nil, delegateProfileExplore, agentType, plugins.InvestigationHooks{}, nil)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	if got := spec(nil).MaxSteps; got != maxSubtaskSteps {
		t.Fatalf("default steps = %d", got)
	}
	if got := spec(nil).EmptyReplyRetries; got != nil {
		t.Fatalf("unset EmptyReplyRetries propagated as %v, want nil (worker default)", *got)
	}
	zero := 0
	c.EmptyReplyRetries = &zero
	if got := spec(nil).EmptyReplyRetries; got == nil || *got != 0 || got == &zero {
		t.Fatalf("EmptyReplyRetries=0 not propagated as a copy: %v", got)
	}
	c.EmptyReplyRetries = nil
	c.SubtaskMaxSteps = SubtaskSteps{Explore: 30}
	if got := spec(nil).MaxSteps; got != 30 {
		t.Fatalf("configured steps = %d", got)
	}
	typed := spec(&subagents.Type{Name: "scout", Profile: subagents.ProfileExplore, MaxSteps: 40, Tools: []string{"read"}, Prompt: "Look closely."})
	if typed.MaxSteps != 40 || typed.AgentType != "scout" || typed.AgentPrompt != "Look closely." || len(typed.Tools) != 1 || typed.Tools[0].Function.Name != "read" {
		t.Fatalf("agent type spec: steps=%d type=%q tools=%v", typed.MaxSteps, typed.AgentType, typed.Tools)
	}
	c.MaxSteps = 10
	if got := spec(&subagents.Type{Name: "scout", Profile: subagents.ProfileExplore, MaxSteps: 40}).MaxSteps; got != 10 {
		t.Fatalf("parent cap must bound an agent type: %d", got)
	}
}

func TestDelegateAgentTypeValidation(t *testing.T) {
	c := &Config{SubagentTypes: []subagents.Type{
		{Name: "scout", Profile: subagents.ProfileExplore},
		{Name: "fixer", Profile: subagents.ProfileCoder},
		{Name: "shell-scout", Profile: subagents.ProfileExplore, Tools: []string{"read", "bash"}},
	}}
	if typ, profile, err := c.delegateAgentType("", "reviewer", false); err != nil || typ != nil || profile != "reviewer" {
		t.Fatalf("no agent: %v %q %v", typ, profile, err)
	}
	if typ, profile, err := c.delegateAgentType("scout", "", false); err != nil || typ == nil || profile != delegateProfileExplore {
		t.Fatalf("scout: %v %q %v", typ, profile, err)
	}
	for name, call := range map[string]func() error{
		"unknown":          func() error { _, _, err := c.delegateAgentType("ghost", "", false); return err },
		"profile mismatch": func() error { _, _, err := c.delegateAgentType("scout", "reviewer", false); return err },
		"coder no write":   func() error { _, _, err := c.delegateAgentType("fixer", "", false); return err },
		"tool outside":     func() error { _, _, err := c.delegateAgentType("shell-scout", "", false); return err },
	} {
		if err := call(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if _, _, err := c.delegateAgentType("ghost", "", false); err == nil || !strings.Contains(err.Error(), "scout, fixer, shell-scout") {
		t.Fatalf("unknown type error should list names: %v", err)
	}
}

func TestDelegateAgentTypeShapesChild(t *testing.T) {
	c := subtaskConfig(t)
	c.SubagentTypes = []subagents.Type{{Name: "scout", Profile: subagents.ProfileExplore, Tools: []string{"read"}, Prompt: "Report only file paths."}}
	var childBody string
	srv, _ := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("del-1", tools.DelegateTool, `{"task":"find the CLI entry","context":"","agent":"scout"}`)
		case 1:
			childBody = req.body
			return 200, textSSE("cmd/nookcode/main.go")
		default:
			return 200, textSSE("done")
		}
	})
	defer srv.Close()
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128}
	if _, _, err := c.Run(context.Background(), []llm.Message{{Role: "user", Content: "where is main"}}); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(childBody, `Instructions for agent type \"scout\"`) || !strings.Contains(childBody, "Report only file paths.") {
		t.Fatalf("child prompt missing agent instructions:\n%s", childBody)
	}
	if !strings.Contains(childBody, `"name":"read"`) || strings.Contains(childBody, `"name":"grep"`) {
		t.Fatalf("child tools not narrowed to the agent type:\n%s", childBody)
	}
	if r := savedSubtask(t, c); r.Status != "completed" {
		t.Fatalf("receipt %+v", r)
	}
}

func TestDelegateModelArgumentSelectsConfiguredModel(t *testing.T) {
	const models = `{"id":"reasoner","maxTokens":100,"input":["text"]},{"id":"reader-small","maxTokens":40,"input":["text"]}`
	srv, calls := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("d1", tools.DelegateTool, `{"task":"trace","context":"","model":"reader-small"}`)
		case 1:
			return 200, textSSE("finding")
		case 2:
			return 200, toolCallSSE("d2", tools.DelegateTool, `{"task":"trace again","context":"","model":"missing"}`)
		default:
			return 200, textSSE("parent done")
		}
	})
	c := prepareParent(t, srv.URL)
	installInvestigationConfig(t, c.Exec.Root, globalConfig(providerJSON(srv.URL, "", models), ""), "")
	if _, _, err := c.Run(t.Context(), []llm.Message{{Role: "user", Content: "trace"}}); err != nil {
		t.Fatal(err)
	}
	if len(*calls) != 4 || (*calls)[1].model != "reader-small" || (*calls)[3].model != "reasoner" {
		models := []string{}
		for _, call := range *calls {
			models = append(models, call.model)
		}
		t.Fatalf("request models = %v", models)
	}
	history, err := c.Session.Load()
	if err != nil {
		t.Fatal(err)
	}
	var last session.SubtaskResult
	for _, m := range history {
		if m.Kind == session.SubtaskResultKind {
			if err := json.Unmarshal([]byte(m.Content), &last); err != nil {
				t.Fatal(err)
			}
		}
	}
	if last.Status != "failed" || last.Reason != reasonModelUnavailable || last.Model != "missing" {
		t.Fatalf("unknown model receipt %+v", last)
	}

	choice, err := c.resolveInvestigationModel("reasoner")
	if err != nil || !choice.inherit {
		t.Fatalf("parent model must inherit: %+v err=%v", choice, err)
	}
	bare := &Config{}
	if choice, _ := bare.resolveInvestigationModel("reader-small"); choice.reason != reasonModelUnavailable {
		t.Fatalf("a model request without a provider must fail: %+v", choice)
	}
}

func TestSubtaskControlListSteerCancel(t *testing.T) {
	c := &Config{}
	res, err := c.subtaskControl(`{"action":"list"}`)
	if err != nil || res.Text != `{"subtasks":[]}` {
		t.Fatalf("empty list = %q err=%v", res.Text, err)
	}
	ctx := c.activeSubtasks.start(context.Background(), SubtaskStatus{InvocationID: "inv-1", Background: true}, time.Time{})
	res, err = c.subtaskControl(`{"action":"list"}`)
	var listed struct {
		Subtasks []SubtaskStatus `json:"subtasks"`
	}
	if err != nil || json.Unmarshal([]byte(res.Text), &listed) != nil || len(listed.Subtasks) != 1 || listed.Subtasks[0].InvocationID != "inv-1" {
		t.Fatalf("list = %q err=%v", res.Text, err)
	}

	if _, err := c.subtaskControl(`{"action":"steer","id":"inv-1","message":"also check tests"}`); err != nil {
		t.Fatal(err)
	}
	select {
	case got := <-c.activeSubtasks.steerChannel("inv-1"):
		if got.User || got.Text != subtaskSteerPrefix+"also check tests" {
			t.Fatalf("steered text = %+v", got)
		}
	default:
		t.Fatal("steer did not queue a message")
	}
	for _, bad := range []string{
		`{"action":"steer","id":"inv-2","message":"x"}`,
		`{"action":"steer","id":"inv-1"}`,
		`{"action":"cancel","id":"inv-2"}`,
		`{"action":"cancel"}`,
		`{"action":"pause","id":"inv-1"}`,
	} {
		if _, err := c.subtaskControl(bad); err == nil {
			t.Errorf("accepted %s", bad)
		}
	}

	if _, err := c.subtaskControl(`{"action":"cancel","id":"inv-1"}`); err != nil {
		t.Fatal(err)
	}
	<-ctx.Done()
	if _, err := c.subtaskControl(`{"action":"cancel","id":"inv-1"}`); err == nil {
		t.Fatal("cancelled a child twice")
	}
	if _, err := c.subtaskControl(`{"action":"steer","id":"inv-1","message":"late"}`); err == nil {
		t.Fatal("steered a cancelled child")
	}
}
