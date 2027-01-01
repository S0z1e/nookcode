package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/cookiejar"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"testing/iotest"
	"time"

	"nook/internal/llm"
	"nook/internal/session"
)

func TestDelegateUsesConfiguredProviderTransport(t *testing.T) {
	c := subtaskConfig(t)
	var calls atomic.Int32
	c.Client = fakeBudgetClient(func(r *http.Request) (*http.Response, error) {
		switch calls.Add(1) {
		case 1:
			resp := budgetResponse(delegateSSE())
			resp.Header.Add("Set-Cookie", "policy=active; Path=/")
			return resp, nil
		case 2:
			cookie, err := r.Cookie("policy")
			if err != nil || cookie.Value != "active" || r.URL.String() != "https://example.invalid/v1/chat/completions" || r.Header.Get("X-Policy") != "required" || r.GetBody == nil {
				return nil, fmt.Errorf("child transport lost the original endpoint, headers, cookies or replayable body")
			}
			copy, err := r.GetBody()
			if err != nil {
				return nil, err
			}
			body, err := io.ReadAll(copy)
			copy.Close()
			if err != nil || !strings.Contains(string(body), "find the fixture") {
				return nil, fmt.Errorf("wrong child provider request")
			}
			// Leave the HTTP body open after [DONE]. The worker must consume
			// complete SSE events before the transport reaches EOF.
			reader, writer := io.Pipe()
			go func() {
				_, _ = io.WriteString(writer, textSSE("finding from configured transport"))
				<-r.Context().Done()
				_ = writer.Close()
			}()
			return &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: reader}, nil
		case 3:
			return budgetResponse(textSSE("parent done")), nil
		}
		return nil, fmt.Errorf("unexpected provider call")
	})
	jar, err := cookiejar.New(nil)
	if err != nil {
		t.Fatal(err)
	}
	c.Client.HTTP.Jar = jar
	c.Client.Headers = map[string]string{"X-Policy": "required"}
	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancel()
	answer, usage, err := c.Run(ctx, []llm.Message{{Role: "user", Content: "work"}})
	if err != nil || answer != "parent done" || calls.Load() != 3 {
		t.Fatalf("requests=%d answer=%q err=%v", calls.Load(), answer, err)
	}
	if report := savedSubtask(t, c); report.Status != "completed" || report.Result != "finding from configured transport" {
		t.Fatalf("wrong child receipt: %+v", report)
	}
	if usage.TotalTokens != 61 {
		t.Fatalf("usage=%+v", usage)
	}
}

func TestCancelChildWhileConfiguredTransportIsStuck(t *testing.T) {
	c := subtaskConfig(t)
	var calls atomic.Int32
	started, release := make(chan struct{}), make(chan struct{})
	defer close(release)
	c.Client = fakeBudgetClient(func(r *http.Request) (*http.Response, error) {
		switch calls.Add(1) {
		case 1:
			return budgetResponse(delegateSSE()), nil
		case 2:
			close(started)
			<-release // simulate a transport callback that ignores cancellation
			return nil, context.Canceled
		default:
			return budgetResponse(textSSE("parent continued")), nil
		}
	})
	id := make(chan string, 1)
	c.OnEvent = func(e Event) {
		if e.Kind == EventSubtaskStarted {
			id <- e.InvocationID
		}
	}
	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancel()
	result := make(chan error, 1)
	go func() {
		text, _, err := c.Run(ctx, []llm.Message{{Role: "user", Content: "work"}})
		if err == nil && text != "parent continued" {
			err = fmt.Errorf("parent answer = %q", text)
		}
		result <- err
	}()
	select {
	case <-started:
	case <-ctx.Done():
		t.Fatal("child did not reach the configured transport")
	}
	if !c.CancelSubtask(<-id) {
		t.Fatal("live child rejected cancellation")
	}
	select {
	case err := <-result:
		if err != nil || savedSubtask(t, c).Status != "cancelled" {
			t.Fatalf("wrong result after cancellation: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("parent waited for an unresponsive provider transport")
	}
}

func TestBackgroundTransportCallsStayBoundedAcrossTurns(t *testing.T) {
	c := subtaskConfig(t)
	release := make(chan struct{})
	unblock := sync.OnceFunc(func() { close(release) })
	defer unblock()
	var childCalls, wireCalls atomic.Int32
	c.Client = fakeBudgetClient(func(r *http.Request) (*http.Response, error) {
		wireCalls.Add(1)
		var req subtaskRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			return nil, err
		}
		last := req.Messages[len(req.Messages)-1]
		if last.Role == "user" && last.Content == "launch" {
			call := budgetCall("bg", "delegate", `{"task":"hold transport","context":"","background":true}`)
			return budgetResponse(budgetSSE("", []llm.ToolCall{call}, newInt(1), true)), nil
		}
		if last.Role == "user" && last.Content == "hold transport" {
			if childCalls.Add(1) <= maxBackgroundSubtasks {
				live := c.Subtasks()
				if len(live) != 1 || !c.CancelSubtask(live[0].InvocationID) {
					return nil, fmt.Errorf("could not cancel the background investigation: %v", live)
				}
				<-release // the callback deliberately outlives its worker
				return nil, context.Canceled
			}
			return budgetResponse(textSSE("finding")), nil
		}
		return budgetResponse(textSSE("parent ready")), nil
	})
	var report session.SubtaskResult
	c.OnEvent = func(e Event) {
		if e.Kind == EventSubtaskDone {
			if err := json.Unmarshal([]byte(e.ToolOutput), &report); err != nil {
				t.Error(err)
			}
		}
	}
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
	defer cancel()
	for i := range maxBackgroundSubtasks + 2 {
		if i == maxBackgroundSubtasks+1 {
			unblock()
		}
		report = session.SubtaskResult{}
		answer, _, err := c.Run(ctx, []llm.Message{{Role: "user", Content: "launch"}})
		if err != nil || answer != "parent ready" || len(c.Subtasks()) != 0 {
			t.Fatalf("turn %d: answer=%q live=%v err=%v", i, answer, c.Subtasks(), err)
		}
		switch {
		case i < maxBackgroundSubtasks:
			if report.Status != "cancelled" {
				t.Fatalf("turn %d: %+v", i, report)
			}
		case i == maxBackgroundSubtasks:
			if report.Status != "failed" || childCalls.Load() != maxBackgroundSubtasks {
				t.Fatalf("transport capacity exceeded: child calls=%d report=%+v", childCalls.Load(), report)
			}
		default:
			if report.Status != "completed" || report.Result != "finding" || childCalls.Load() != maxBackgroundSubtasks+1 {
				t.Fatalf("returned transport capacity was not reused: %+v", report)
			}
		}
	}
}

func TestChildRetriesRelayedTCPResetAfterPartialUsage(t *testing.T) {
	c := subtaskConfig(t)
	c.MaxLLMAttempts = 3
	var calls atomic.Int32
	c.Client = fakeBudgetClient(func(*http.Request) (*http.Response, error) {
		switch calls.Add(1) {
		case 1:
			return budgetResponse(delegateSSE()), nil
		case 2:
			partial := budgetSSE("draft", nil, newInt(5), false)
			reset := &net.OpError{Op: "read", Net: "tcp", Err: syscall.ECONNRESET}
			body := io.MultiReader(strings.NewReader(partial), iotest.ErrReader(reset))
			return &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: io.NopCloser(body)}, nil
		case 3:
			return budgetResponse(textSSE("finding after retry")), nil
		default:
			return budgetResponse(textSSE("parent done")), nil
		}
	})
	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancel()
	answer, usage, err := c.Run(ctx, []llm.Message{{Role: "user", Content: "work"}})
	if err != nil || answer != "parent done" || calls.Load() != 4 {
		t.Fatalf("requests=%d answer=%q err=%v", calls.Load(), answer, err)
	}
	if report := savedSubtask(t, c); report.Status != "completed" || report.Result != "finding after retry" {
		t.Fatalf("wrong child receipt: %+v", report)
	}
	if usage.TotalTokens != 66 {
		t.Fatalf("usage=%+v", usage)
	}
}

func TestProviderExchangePreservesDNSNotFoundForWorkerBudget(t *testing.T) {
	frames := make(chan *providerFrame, 1)
	frames <- &providerFrame{Error: "Post \"https://nonexistent.invalid/v1\": dial tcp: lookup nonexistent.invalid: no such host", Retryable: true, DNSNotFound: true}
	x := &providerExchange{ctx: context.Background(), frames: frames}
	_, err := x.next()
	if !llm.IsDNSNotFound(err) || !llm.IsRetryable(err) {
		t.Fatalf("relayed DNS not-found = %T %v, want a retryable DNSNotFoundTransportError", err, err)
	}
}

func TestProviderExchangePreservesConnectionRefusedForWorkerBudget(t *testing.T) {
	frames := make(chan *providerFrame, 1)
	frames <- &providerFrame{Error: "Post \"http://127.0.0.1:1/v1\": dial tcp: connect: connection refused", Retryable: true, ConnectionRefused: true}
	x := &providerExchange{ctx: context.Background(), frames: frames}
	_, err := x.next()
	if !llm.IsConnectionRefused(err) || !llm.IsRetryable(err) {
		t.Fatalf("relayed connection refused = %T %v, want a retryable ConnectionRefusedTransportError", err, err)
	}
}
