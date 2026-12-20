package agent

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"nook/internal/llm"
	"nook/internal/tools"
)

func TestInvestigationModelLocalFailuresMakeNoChildRequest(t *testing.T) {
	const unpricedChild = `{"id":"reader-small","maxTokens":40,"input":["text"]}`
	const otherBase = `{"id":"reader-small","baseUrl":"https://other.example/v1","maxTokens":40,"input":["text"],"cost":{"input":2,"output":4,"cacheRead":0,"cacheWrite":0}}`
	for _, tc := range []struct {
		name, models, investigation, project, reason string
		untrusted, flat                              bool
		childRuns                                    bool
	}{
		{name: "unknown id on another provider", models: invParentZeroCacheJSON, investigation: "reader-small", reason: reasonModelUnavailable},
		{name: "unknown id without a models list", flat: true, investigation: "reader-small", reason: reasonModelUnavailable},
		{name: "different base URL", models: invParentZeroCacheJSON + "," + otherBase, investigation: "reader-small", reason: reasonModelUnavailable},
		{name: "untrusted project override", models: invZeroCachePairJSON, project: `{"providers":{"active":{"investigationModel":"reader-small"}}}`, untrusted: true, childRuns: true},
		{name: "unpriced model", models: invParentZeroCacheJSON + "," + unpricedChild, investigation: "reader-small", childRuns: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv, calls := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
				if strings.Contains(req.body, "read-only investigation") {
					return 200, textSSE("finding")
				}
				if i == 0 {
					return 200, delegateSSE()
				}
				return 200, textSSE("parent done")
			})
			c := prepareParent(t, srv.URL)
			c.Exec.UntrustedWorkspace = tc.untrusted
			active := providerJSON(srv.URL, tc.investigation, tc.models)
			if tc.flat {
				active = fmt.Sprintf(`{"baseUrl":%q,"api":"chat","apiKey":"test-key","model":"reasoner","investigationModel":%q}`, srv.URL, tc.investigation)
			}
			installInvestigationConfig(t, c.Exec.Root, globalConfig(active, ""), tc.project)
			text, _, err := c.Run(t.Context(), []llm.Message{{Role: "user", Content: "investigate"}})
			if err != nil || text != "parent done" {
				t.Fatalf("text=%q calls=%d err=%v", text, len(*calls), err)
			}
			want := 2
			if tc.childRuns {
				want = 3
			}
			if len(*calls) != want {
				t.Fatalf("requests=%d, want %d", len(*calls), want)
			}
			for _, call := range *calls {
				if !tc.childRuns && call.model == "reader-small" {
					t.Fatalf("child model was contacted: %s", call.body)
				}
			}
			r := savedSubtask(t, c)
			if tc.reason != "" {
				if r.Status != "failed" || r.Reason != tc.reason || r.Provider != "active" || r.Model != "reader-small" || r.Transcript == "" {
					t.Fatalf("receipt %+v", r)
				}
				if !strings.Contains((*calls)[len(*calls)-1].body, tc.reason) {
					t.Fatal("parent did not receive the failure")
				}
			} else if tc.untrusted {
				if (*calls)[1].model != "reasoner" || strings.Contains((*calls)[1].body, `"model":"reader-small"`) {
					t.Fatalf("untrusted project selected %+v", (*calls)[1])
				}
			} else if (*calls)[1].model != "reader-small" {
				t.Fatalf("unpriced child model = %s", (*calls)[1].model)
			}
			assertReceiptSurvivesReopen(t, c, r, calls)
		})
	}
}

func TestInvestigationModelRemoteRejectionKeepsAttempt(t *testing.T) {
	srv, calls := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		switch i {
		case 0:
			return 200, delegateSSE()
		case 1:
			if req.model != "reader-small" {
				t.Errorf("rejected model = %s", req.model)
			}
			return http.StatusNotFound, `{"error":{"message":"no such model","type":"invalid_request_error","code":"model_not_found"}}`
		default:
			if !strings.Contains(req.body, reasonModelUnavailable) {
				t.Errorf("parent follow-up lost the rejection")
			}
			return 200, textSSE("parent done")
		}
	})
	c := prepareParent(t, srv.URL)
	installInvestigationConfig(t, c.Exec.Root, globalConfig(providerJSON(srv.URL, "reader-small", invZeroCachePairJSON), ""), "")
	text, _, err := c.Run(t.Context(), []llm.Message{{Role: "user", Content: "investigate"}})
	if err != nil || text != "parent done" || len(*calls) != 3 {
		t.Fatalf("text=%q calls=%d err=%v", text, len(*calls), err)
	}
	r := savedSubtask(t, c)
	if r.Status != "failed" || r.Reason != reasonModelUnavailable || r.Provider != "active" || r.Model != "reader-small" {
		t.Fatalf("receipt %+v", r)
	}
	assertReceiptSurvivesReopen(t, c, r, calls)
}

func TestModelRejectionUsesStructuredCodes(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  error
		want bool
	}{
		{name: "unsupported model", err: &llm.APIError{StatusCode: http.StatusBadRequest, Body: `{"error":{"message":"model is not supported","type":"invalid_request_error","code":"unsupported_model"}}`}, want: true},
		{name: "forbidden model", err: &llm.APIError{StatusCode: http.StatusForbidden, Body: `{"error":{"message":"model is not allowed","type":"invalid_request_error","code":"model_not_available"}}`}, want: true},
		{name: "stream model", err: &llm.StreamError{Type: "not_found_error", Code: "model_not_found", Message: "missing"}, want: true},
		{name: "route 404", err: &llm.APIError{StatusCode: http.StatusNotFound, Status: "404 Not Found", Body: "404 page not found"}, want: false},
		{name: "structured route", err: &llm.APIError{StatusCode: http.StatusNotFound, Body: `{"error":{"message":"unknown route","type":"invalid_request_error","code":"unknown_route"}}`}, want: false},
		{name: "generic not_found_error", err: &llm.APIError{StatusCode: http.StatusNotFound, Body: `{"error":{"message":"missing route","type":"not_found_error"}}`}, want: false},
		{name: "numeric code alone", err: &llm.APIError{StatusCode: http.StatusBadRequest, Body: `{"error":{"message":"bad request","type":"invalid_request_error","code":400}}`}, want: false},
		{name: "param and unknown model", err: &llm.APIError{StatusCode: http.StatusBadRequest, Body: `{"error":{"message":"unknown model","type":"invalid_request_error","param":"model","code":400}}`}, want: true},
		{name: "param model", err: &llm.APIError{StatusCode: http.StatusBadRequest, Body: `{"error":{"message":"bad request","type":"invalid_request_error","param":"model","code":400}}`}, want: true},
		{name: "anthropic model message", err: &llm.APIError{StatusCode: http.StatusNotFound, Body: `{"type":"error","error":{"type":"not_found_error","message":"model: reader-small"}}`}, want: true},
		{name: "tool schema mentions model", err: &llm.APIError{StatusCode: http.StatusBadRequest, Body: `{"error":{"message":"Invalid tool schema for model: reader-small","type":"invalid_request_error","param":"tools","code":400}}`}, want: false},
		{name: "model code wins over tool param", err: &llm.APIError{StatusCode: http.StatusBadRequest, Body: `{"error":{"message":"Invalid tool schema for model: reader-small","type":"invalid_request_error","param":"tools","code":"model_not_found"}}`}, want: true},
		{name: "stream param", err: &llm.StreamError{Type: "not_found_error", Message: "missing route", Param: "model"}, want: true},
		{name: "stream tool param", err: &llm.StreamError{Type: "invalid_request_error", Message: "Invalid tool schema for model: reader-small", Param: "tools"}, want: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if modelRejected(tc.err) != tc.want {
				t.Fatalf("modelRejected = %v", modelRejected(tc.err))
			}
		})
	}
}

func TestInvestigationModelClassifiesProviderRejection(t *testing.T) {
	for _, tc := range []struct {
		name, body, reason string
		status, attempts   int
		childCalls         int
	}{
		{name: "unsupported model", status: http.StatusBadRequest, body: `{"error":{"message":"model is not supported","type":"invalid_request_error","code":"unsupported_model"}}`, reason: reasonModelUnavailable, childCalls: 1},
		{name: "forbidden model after retry", status: http.StatusForbidden, body: `{"error":{"message":"model is not allowed","type":"invalid_request_error","code":"unsupported_model"}}`, reason: reasonModelUnavailable, attempts: 2, childCalls: 2},
		{name: "route not found", status: http.StatusNotFound, body: `{"error":{"message":"unknown route","type":"invalid_request_error","code":"unknown_route"}}`, reason: "error", childCalls: 1},
		{name: "generic not_found_error", status: http.StatusNotFound, body: `{"error":{"message":"missing route","type":"not_found_error"}}`, reason: "error", childCalls: 1},
		{name: "param and unknown model", status: http.StatusBadRequest, body: `{"error":{"message":"unknown model","type":"invalid_request_error","param":"model","code":400}}`, reason: reasonModelUnavailable, childCalls: 1},
		{name: "anthropic model message", status: http.StatusNotFound, body: `{"type":"error","error":{"type":"not_found_error","message":"model: reader-small"}}`, reason: reasonModelUnavailable, childCalls: 1},
		{name: "tool schema mentions model", status: http.StatusBadRequest, body: `{"error":{"message":"Invalid tool schema for model: reader-small","type":"invalid_request_error","param":"tools","code":400}}`, reason: "error", childCalls: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv, calls := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
				if strings.Contains(req.body, "read-only investigation") {
					if req.model != "reader-small" {
						t.Errorf("child model = %s", req.model)
					}
					return tc.status, tc.body
				}
				if strings.Contains(req.body, "LLM API") || strings.Contains(req.body, reasonModelUnavailable) {
					return 200, textSSE("parent done")
				}
				return 200, delegateSSE()
			})
			c := prepareParent(t, srv.URL)
			if tc.attempts > 0 {
				c.MaxLLMAttempts = tc.attempts
			}
			installInvestigationConfig(t, c.Exec.Root, globalConfig(providerJSON(srv.URL, "reader-small", invModelsPairJSON), ""), "")
			text, _, err := c.Run(t.Context(), []llm.Message{{Role: "user", Content: "investigate"}})
			if err != nil || text != "parent done" {
				t.Fatalf("text=%q calls=%d err=%v", text, len(*calls), err)
			}
			var child int
			for _, call := range *calls {
				if call.model == "reader-small" {
					child++
				}
			}
			if child != tc.childCalls || len(*calls) != tc.childCalls+2 {
				t.Fatalf("requests=%d child=%d, want child %d", len(*calls), child, tc.childCalls)
			}
			r := savedSubtask(t, c)
			if r.Status != "failed" || r.Reason != tc.reason {
				t.Fatalf("receipt %+v", r)
			}
			if tc.reason == reasonModelUnavailable && (r.Provider != "active" || r.Model != "reader-small") {
				t.Fatalf("receipt identifiers %+v", r)
			}
		})
	}
}

func TestInvestigationModelInheritedRejectionStaysError(t *testing.T) {
	const rejected = `{"error":{"message":"model is not supported","type":"invalid_request_error","code":"unsupported_model"}}`
	for _, background := range []bool{false, true} {
		t.Run(map[bool]string{true: "background", false: "foreground inherit"}[background], func(t *testing.T) {
			args := `{"task":"find the fixture","context":""}`
			investigation := ""
			if background {
				args = `{"task":"find the fixture","context":"","background":true}`
				investigation = "reader-small"
			}
			srv, calls := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
				if strings.Contains(req.body, "read-only investigation") {
					if req.model != "reasoner" {
						t.Errorf("child model = %s", req.model)
					}
					return http.StatusBadRequest, rejected
				}
				if strings.Contains(req.body, "LLM API") || strings.Contains(req.body, `"status":"failed"`) {
					return 200, textSSE("parent done")
				}
				if strings.Contains(req.body, `"role":"tool"`) {
					return 200, textSSE("waiting")
				}
				return 200, toolCallSSE("delegate", tools.DelegateTool, args)
			})
			c := prepareParent(t, srv.URL)
			installInvestigationConfig(t, c.Exec.Root, globalConfig(providerJSON(srv.URL, investigation, invModelsPairJSON), ""), "")
			text, _, err := c.Run(t.Context(), []llm.Message{{Role: "user", Content: "investigate"}})
			if err != nil || text != "parent done" {
				t.Fatalf("text=%q calls=%d err=%v", text, len(*calls), err)
			}
			var child bool
			for _, call := range *calls {
				if strings.Contains(call.body, "read-only investigation") {
					child = true
				}
				if call.model == "reader-small" {
					t.Fatalf("inherited child used %s", call.model)
				}
			}
			if !child {
				t.Fatal("child was not contacted")
			}
			if receipt := savedBackgroundSubtask(t, c); receipt.Status != "failed" || receipt.Reason != "error" || receipt.Reason == reasonModelUnavailable {
				t.Fatalf("receipt %+v", receipt)
			}
		})
	}
}

func TestInvestigationModelGraceKeepsModelRejection(t *testing.T) {
	var toolSteps int
	srv, calls := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		if strings.Contains(req.body, "No tools are available") {
			if req.model != "reader-small" {
				t.Errorf("grace model = %s", req.model)
			}
			return http.StatusNotFound, `{"error":{"message":"no such model","type":"invalid_request_error","code":"model_not_found"}}`
		}
		if strings.Contains(req.body, "read-only investigation") {
			toolSteps++
			pattern := "*.go"
			if toolSteps > 1 {
				pattern = "*.md"
			}
			return 200, toolCallSSE("g", "glob", fmt.Sprintf(`{"pattern":%q}`, pattern))
		}
		if strings.Contains(req.body, reasonModelUnavailable) || strings.Contains(req.body, "LLM API") {
			return 200, textSSE("parent done")
		}
		return 200, delegateSSE()
	})
	c := prepareParent(t, srv.URL)
	c.MaxSteps = 2
	installInvestigationConfig(t, c.Exec.Root, globalConfig(providerJSON(srv.URL, "reader-small", invModelsPairJSON), ""), "")
	text, _, err := c.Run(t.Context(), []llm.Message{{Role: "user", Content: "investigate"}})
	if err != nil || text != "parent done" {
		t.Fatalf("text=%q calls=%d err=%v", text, len(*calls), err)
	}
	if r := savedSubtask(t, c); r.Status != "failed" || r.Reason != reasonModelUnavailable || r.Reason == "max_turns" || r.Model != "reader-small" {
		t.Fatalf("receipt %+v", r)
	}
}

func TestStepCapModelRejectionStaysMaxTurns(t *testing.T) {
	var calls int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		w.Header().Set("Content-Type", "text/event-stream")
		if calls == 1 {
			fmt.Fprint(w, toolCallSSE("r", "read", `{"path":"missing-file"}`))
			return
		}
		w.WriteHeader(http.StatusNotFound)
		fmt.Fprint(w, `{"error":{"message":"no such model","type":"invalid_request_error","code":"model_not_found"}}`)
	}))
	t.Cleanup(srv.Close)
	c := subtaskConfig(t)
	c.Client = &llm.Client{API: "chat", APIKey: "parent-key", Model: "reasoner", BaseURL: srv.URL}
	c.MaxSteps = 1
	_, _, err := c.Run(t.Context(), []llm.Message{{Role: "user", Content: "investigate"}})
	if err == nil || c.LastTerminalReason != TerminalMaxTurns || calls < 2 {
		t.Fatalf("reason=%s calls=%d err=%v", c.LastTerminalReason, calls, err)
	}
}

func TestInvestigationModelLocalFailureRunsResultHook(t *testing.T) {
	srv, calls := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		if strings.Contains(req.body, "read-only investigation") {
			t.Errorf("local failure contacted the provider")
			return 200, textSSE("finding")
		}
		if strings.Contains(req.body, reasonModelUnavailable) && strings.Contains(req.body, "hooked ") {
			return 200, textSSE("parent done")
		}
		return 200, delegateSSE()
	})
	c := prepareParent(t, srv.URL)
	installInvestigationPlugin(t, c, `harness.on("tool_result", input => input.tool === "delegate" && input.error ? "hooked " + input.result : input.result);`)
	installInvestigationConfig(t, c.Exec.Root, globalConfig(providerJSON(srv.URL, "reader-small", invParentModelJSON), ""), "")
	text, _, err := c.Run(t.Context(), []llm.Message{{Role: "user", Content: "investigate"}})
	if err != nil || text != "parent done" || len(*calls) != 2 {
		t.Fatalf("text=%q calls=%d err=%v", text, len(*calls), err)
	}
	if r := savedSubtask(t, c); r.Status != "failed" || r.Reason != reasonModelUnavailable || !strings.HasPrefix(r.Result, "hooked ") {
		t.Fatalf("receipt %+v", r)
	}
}

func TestInvestigationModelBlockedGraceKeepsRejection(t *testing.T) {
	var reads int
	srv, calls := scriptedServer(t, func(i int, req scriptedRequest) (int, string) {
		if strings.Contains(req.body, "No tools are available") {
			return http.StatusBadRequest, `{"error":{"message":"model is not supported","type":"invalid_request_error","code":"unsupported_model"}}`
		}
		if strings.Contains(req.body, "read-only investigation") {
			reads++
			return 200, toolCallSSE("r", "read", fmt.Sprintf(`{"path":"missing-%d"}`, reads))
		}
		if strings.Contains(req.body, reasonModelUnavailable) || strings.Contains(req.body, "LLM API") {
			return 200, textSSE("parent done")
		}
		return 200, delegateSSE()
	})
	c := prepareParent(t, srv.URL)
	installInvestigationConfig(t, c.Exec.Root, globalConfig(providerJSON(srv.URL, "reader-small", invModelsPairJSON), ""), "")
	text, _, err := c.Run(t.Context(), []llm.Message{{Role: "user", Content: "investigate"}})
	if err != nil || text != "parent done" {
		t.Fatalf("text=%q calls=%d err=%v", text, len(*calls), err)
	}
	if r := savedSubtask(t, c); r.Status != "failed" || r.Reason != reasonModelUnavailable || r.Reason == "blocked" {
		t.Fatalf("receipt %+v", r)
	}
}
