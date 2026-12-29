package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"nook/internal/approvalmode"
	"nook/internal/llm"
	"nook/internal/tools"
)

// countingRoundTripper wraps the supervisor's real HTTP transport so tests can
// prove that every nested provider request was issued by the root process.
type countingRoundTripper struct {
	next http.RoundTripper
	hits atomic.Int64
}

func (c *countingRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	c.hits.Add(1)
	next := c.next
	if next == nil {
		next = http.DefaultTransport
	}
	return next.RoundTrip(req)
}

type relayTestPayload struct {
	Messages []struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	} `json:"messages"`
}

func firstUserContent(body string) string {
	var p relayTestPayload
	if json.Unmarshal([]byte(body), &p) != nil {
		return ""
	}
	for _, m := range p.Messages {
		if m.Role == "user" {
			return m.Content
		}
	}
	return ""
}

// TestConcurrentNestedDelegateRelayThroughRoot launches four background
// children that each spawn a foreground grandchild at depth 2. All four
// grandchildren must reach the local provider concurrently through the root
// supervisor's pipe relay, through the root's custom HTTP transport, and the
// root run's usage must equal the sum of every provider response exactly once.
func TestConcurrentNestedDelegateRelayThroughRoot(t *testing.T) {
	dir := t.TempDir()
	c := &Config{
		Exec:                  &tools.Executor{Root: dir},
		Tools:                 ToolDefs(),
		Mode:                  approvalmode.Auto,
		SubtaskMaxDepth:       2,
		MaxBackgroundSubtasks: 4,
	}
	openSubtaskTestSession(t, c)

	var mu sync.Mutex
	var bodies []string
	var grandSeen [5]int
	activeGrand, maxGrand := 0, 0
	var rootCalls atomic.Int64
	barrier := make(chan struct{})
	var barrierOnce sync.Once
	var barrierTimedOut atomic.Bool
	releaseBarrier := func() { barrierOnce.Do(func() { close(barrier) }) }
	timer := time.AfterFunc(15*time.Second, func() {
		barrierTimedOut.Store(true)
		releaseBarrier()
	})
	defer timer.Stop()

	var wantPrompt, wantCompletion, wantTotal atomic.Int64
	recordUsage := func(prompt, completion int) {
		wantPrompt.Add(int64(prompt))
		wantCompletion.Add(int64(completion))
		wantTotal.Add(int64(prompt + completion))
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		body := string(raw)
		mu.Lock()
		bodies = append(bodies, body)
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		first := firstUserContent(body)
		switch {
		case strings.Contains(first, "root-concurrent-start"):
			n := rootCalls.Add(1)
			if n <= 4 {
				recordUsage(10, 5)
				fmt.Fprintf(w, "%s", toolCallSSE(fmt.Sprintf("bg-delegate-%d", n), tools.DelegateTool, fmt.Sprintf(`{"task":"childjob-%d","context":"","background":true}`, n)))
				return
			}
			recordUsage(20, 3)
			fmt.Fprint(w, textSSE("root final answer"))
		case strings.Contains(first, "grandjob-"):
			m := regexp.MustCompile(`grandjob-(\d+)`).FindStringSubmatch(first)
			k := 0
			if len(m) == 2 {
				fmt.Sscanf(m[1], "%d", &k)
			}
			mu.Lock()
			activeGrand++
			if activeGrand > maxGrand {
				maxGrand = activeGrand
			}
			if activeGrand == 4 {
				releaseBarrier()
			}
			mu.Unlock()
			select {
			case <-barrier:
			case <-r.Context().Done():
			}
			mu.Lock()
			activeGrand--
			if k >= 1 && k < len(grandSeen) {
				grandSeen[k]++
			}
			mu.Unlock()
			recordUsage(20, 3)
			fmt.Fprintf(w, "%s", textSSE(fmt.Sprintf("grand answer %d", k)))
		case strings.Contains(first, "childjob-"):
			m := regexp.MustCompile(`childjob-(\d+)`).FindStringSubmatch(first)
			k := 0
			if len(m) == 2 {
				fmt.Sscanf(m[1], "%d", &k)
			}
			if strings.Contains(body, fmt.Sprintf("grand answer %d", k)) {
				recordUsage(20, 3)
				fmt.Fprintf(w, "%s", textSSE(fmt.Sprintf("child summary %d", k)))
				return
			}
			recordUsage(10, 5)
			fmt.Fprintf(w, "%s", toolCallSSE(fmt.Sprintf("fg-delegate-%d", k), tools.DelegateTool, fmt.Sprintf(`{"task":"grandjob-%d","context":"","profile":"explore"}`, k)))
		default:
			t.Errorf("unexpected nested relay request first user message %q body=%s", first, body)
			http.Error(w, "unexpected", http.StatusInternalServerError)
		}
	}))
	defer srv.Close()

	rt := &countingRoundTripper{next: http.DefaultTransport}
	c.Client = &llm.Client{API: "chat", APIKey: "k", Provider: "p", Model: "m", BaseURL: srv.URL, MaxTokens: 128, HTTP: &http.Client{Transport: rt}}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	ans, usage, err := c.Run(ctx, []llm.Message{{Role: "user", Content: "root-concurrent-start"}})
	if err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if barrierTimedOut.Load() {
		t.Fatal("timed out waiting for 4 concurrent grandchild relay requests; nested relay is serialized or deadlocked")
	}
	if ans != "root final answer" {
		t.Fatalf("answer = %q, want root final answer", ans)
	}
	mu.Lock()
	seen := grandSeen
	maxActive := maxGrand
	requestCount := len(bodies)
	mu.Unlock()
	for k := 1; k <= 4; k++ {
		if seen[k] != 1 {
			t.Fatalf("grandchild %d reached the provider %d times, want 1", k, seen[k])
		}
	}
	if maxActive < 4 {
		t.Fatalf("max concurrent grandchild provider requests = %d, want 4", maxActive)
	}
	if int(rt.hits.Load()) != requestCount {
		t.Fatalf("root custom transport saw %d requests but provider handled %d; nested requests bypassed the supervisor", rt.hits.Load(), requestCount)
	}
	if usage.PromptTokens != int(wantPrompt.Load()) || usage.CompletionTokens != int(wantCompletion.Load()) || usage.TotalTokens != int(wantTotal.Load()) {
		t.Fatalf("aggregated usage = %+v, want prompt=%d completion=%d total=%d (no double counting)", usage, wantPrompt.Load(), wantCompletion.Load(), wantTotal.Load())
	}
}
