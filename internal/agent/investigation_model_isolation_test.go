package agent

import (
	"context"
	"encoding/json"
	"strings"
	"sync"
	"testing"
	"time"

	"nook/internal/llm"
	"nook/internal/tools"
)

func TestInvestigationModelApprovalUsesParentModel(t *testing.T) {
	srv, calls := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("delegate", tools.DelegateTool, `{"task":"inspect Git status","context":""}`)
		case 1:
			if req.model != "reader-small" {
				t.Errorf("child model = %s", req.model)
			}
			return 200, toolCallSSE("status", tools.GitStatusTool, "{}")
		case 2:
			if req.model != "reasoner" || !strings.Contains(req.body, "arguments_json") {
				t.Errorf("approval model=%s", req.model)
			}
			return 200, textSSE("APPROVE")
		case 3:
			if req.model != "reader-small" {
				t.Errorf("child follow-up model = %s", req.model)
			}
			return 200, textSSE("finding")
		default:
			if req.model != "reasoner" {
				t.Errorf("parent model = %s", req.model)
			}
			return 200, textSSE("parent done")
		}
	})
	c := prepareGitApproveForMeParent(t, srv.URL, "child-status")
	installInvestigationConfig(t, c.Exec.Root, globalConfig(providerJSON(srv.URL, "reader-small", invModelsPairJSON), ""), "")
	text, _, err := c.Run(t.Context(), []llm.Message{{Role: "user", Content: "inspect the repository"}})
	if err != nil || text != "parent done" || len(*calls) != 5 {
		var modelsSeen []string
		for _, call := range *calls {
			modelsSeen = append(modelsSeen, call.model)
		}
		t.Fatalf("text=%q calls=%v err=%v", text, modelsSeen, err)
	}
}

func TestInvestigationModelCancellationCoversSelectedModel(t *testing.T) {
	for _, scoped := range []bool{false, true} {
		name := "parent cancellation"
		if scoped {
			name = "invocation cancellation"
		}
		t.Run(name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			var mu sync.Mutex
			var id string
			var c *Config
			srv, calls := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
				switch i {
				case 0:
					return 200, delegateSSE()
				case 1:
					if req.model != "reader-small" {
						t.Errorf("in-flight model = %s", req.model)
					}
					mu.Lock()
					invocation := id
					mu.Unlock()
					if scoped {
						if invocation == "" || !c.CancelSubtask(invocation) {
							t.Errorf("invocation %q was not cancelled", invocation)
						}
					} else {
						cancel()
					}
					select {
					case <-req.ctx.Done():
					case <-time.After(5 * time.Second):
						t.Error("selected model request was not cancelled")
					}
					return 200, ""
				default:
					if !strings.Contains(req.body, "abort") && !strings.Contains(req.body, "cancelled") {
						t.Errorf("parent did not observe cancellation: %s", req.body)
					}
					return 200, textSSE("parent done")
				}
			})
			c = prepareParent(t, srv.URL)
			c.OnEvent = func(e Event) {
				if e.Kind == EventSubtaskStarted {
					mu.Lock()
					id = e.InvocationID
					mu.Unlock()
				}
			}
			installInvestigationConfig(t, c.Exec.Root, globalConfig(providerJSON(srv.URL, "reader-small", invZeroCachePairJSON), ""), "")
			text, _, err := c.Run(ctx, []llm.Message{{Role: "user", Content: "investigate"}})
			var seen []string
			for _, call := range *calls {
				seen = append(seen, call.model)
			}
			if scoped {
				if err != nil || text != "parent done" || len(seen) != 3 || seen[1] != "reader-small" {
					t.Fatalf("text=%q calls=%v err=%v", text, seen, err)
				}
				if r := savedSubtask(t, c); r.Status != "cancelled" {
					t.Fatalf("receipt %+v", r)
				}
			} else if err == nil || len(seen) < 2 || seen[1] != "reader-small" {
				t.Fatalf("parent cancel calls=%v err=%v", seen, err)
			}
		})
	}
}

func TestInvestigationModelPropagatesPromptCacheConfigAndIsolatesKeys(t *testing.T) {
	const models = `{"id":"reasoner","maxTokens":100,"input":["text"],"promptCacheRetention":"24h"},` +
		`{"id":"reader-small","api":"anthropic-messages","maxTokens":40,"input":["text"],"promptCacheRetention":"1h","disablePromptCache":true}`
	var childBodies []string
	var reviewBody string
	srv, calls := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, toolCallSSE("delegate", tools.DelegateTool, `{"task":"check git status","context":""}`)
		case 1:
			childBodies = append(childBodies, req.body)
			return 200, "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5}}}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"gs1\",\"name\":\"git_status\",\"input\":{}}}\n\n" +
				"data: {\"type\":\"content_block_stop\",\"index\":0}\n\n" +
				"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":2}}\n\n" +
				"data: {\"type\":\"message_stop\"}\n\n"
		case 2:
			reviewBody = req.body
			return 200, textSSE("APPROVE")
		case 3:
			childBodies = append(childBodies, req.body)
			return 200, "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":8}}}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
				"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"status clean\"}}\n\n" +
				"data: {\"type\":\"content_block_stop\",\"index\":0}\n\n" +
				"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":3}}\n\n" +
				"data: {\"type\":\"message_stop\"}\n\n"
		default:
			return 200, textSSE("parent done")
		}
	})
	c := prepareGitApproveForMeParent(t, srv.URL, "cache-branch")
	c.TraceRequests = true
	c.Client.PromptCacheKey = "sess-inv-parent"
	c.Client.PromptCacheRetention = "24h"
	installInvestigationConfig(t, c.Exec.Root, globalConfig(providerJSON(srv.URL, "reader-small", models), ""), "")

	choice, err := c.resolveInvestigation("")
	if err != nil || choice.inherit || choice.client == nil {
		t.Fatalf("resolveInvestigation = (%+v, %v)", choice, err)
	}
	if choice.client.PromptCacheRetention != "1h" || !choice.client.DisablePromptCache {
		t.Fatalf("investigation client cache config = (retention=%q, disable=%v), want (1h, true)",
			choice.client.PromptCacheRetention, choice.client.DisablePromptCache)
	}

	var parentTraces, childTraces, reviewTraces []llm.RequestTrace
	c.OnEvent = func(e Event) {
		if e.Kind != EventLLMRequest || e.Request == nil {
			return
		}
		switch {
		case e.Operation == "approval_review":
			reviewTraces = append(reviewTraces, *e.Request)
		case e.SubtaskID != "":
			childTraces = append(childTraces, *e.Request)
		default:
			parentTraces = append(parentTraces, *e.Request)
		}
	}

	text, _, err := c.Run(t.Context(), []llm.Message{{Role: "user", Content: "check repo status"}})
	if err != nil || text != "parent done" || len(*calls) != 5 {
		t.Fatalf("Run = (%q, calls=%d, err=%v)", text, len(*calls), err)
	}

	if len(childBodies) != 2 {
		t.Fatalf("childBodies = %d, want 2", len(childBodies))
	}
	for idx, b := range childBodies {
		if strings.Contains(b, `"cache_control"`) {
			t.Fatalf("child step %d emitted cache_control despite disablePromptCache=true:\n%s", idx, b)
		}
	}

	var reviewWire struct {
		Model                string `json:"model"`
		PromptCacheKey       string `json:"prompt_cache_key"`
		PromptCacheRetention string `json:"prompt_cache_retention"`
	}
	if err := json.Unmarshal([]byte(reviewBody), &reviewWire); err != nil {
		t.Fatalf("decode review body: %v", err)
	}
	if reviewWire.Model != "reasoner" || reviewWire.PromptCacheKey != "sess-inv-parent:approval-review" || reviewWire.PromptCacheRetention != "24h" {
		t.Fatalf("worker approval_review wire = %+v, want (reasoner, sess-inv-parent:approval-review, 24h)", reviewWire)
	}

	if len(reviewTraces) != 1 || reviewTraces[0].Relation != "baseline" {
		t.Fatalf("reviewTraces = %+v, want 1 baseline", reviewTraces)
	}
	if len(childTraces) != 2 || childTraces[1].Relation != "append" || childTraces[1].SharedMessages != len(childTraces[0].MessageHashes) {
		t.Fatalf("childTraces = %+v, want append across worker approval review", childTraces)
	}
	if len(parentTraces) != 2 || parentTraces[1].Relation != "append" || parentTraces[1].SharedMessages != len(parentTraces[0].MessageHashes) {
		t.Fatalf("parentTraces = %+v, want append across investigation delegation", parentTraces)
	}
}
