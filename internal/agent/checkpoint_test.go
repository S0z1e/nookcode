package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"nook/internal/checkpoint"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

func appendFixtureBatch(msgs []llm.Message, i, size int) []llm.Message {
	id := fmt.Sprint(i)
	return append(msgs,
		llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: id, Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: fmt.Sprintf(`{"path":"fixture-%d"}`, i)}}}},
		llm.Message{Role: "tool", ToolCallID: id, Content: strings.Repeat("x", size)})
}

func TestPromptViewIsAppendOnlyUntilCheckpoint(t *testing.T) {
	cfg := &Config{ToolOutputPruning: newBool(false)}
	msgs := []llm.Message{{Role: "user", Kind: "task", Content: "task"}}
	previous := cfg.promptView(msgs)
	for i := 0; i < 100; i++ {
		msgs = appendFixtureBatch(msgs, i, 16*1024)
		current := cfg.promptView(msgs)
		if !isPrefixExtension(previous, current) {
			t.Fatalf("ordinary rendering rewrote sent history at batch %d", i)
		}
		previous = current
	}
}

func TestPruneCheckpointPersistsAndPreservesNewestBatch(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	store, err := session.New("prune-checkpoint")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	msgs := []llm.Message{{Role: "user", Kind: "task", Content: "finish the task"}}
	for i := 0; i < 8; i++ {
		msgs = appendFixtureBatch(msgs, i, 16000)
	}
	for _, m := range msgs {
		if err := store.Append(m); err != nil {
			t.Fatal(err)
		}
	}
	original := append([]llm.Message(nil), msgs...)
	archive := ""
	cfg := &Config{Session: store, ContextLimit: 40000, OnCompact: func(_ []llm.Message, _ llm.Usage, path string) { archive = path }, CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
		t.Fatal("sufficient old tool output should be pruned without a summary call")
		return "", llm.Usage{}, nil
	}}
	if !cfg.needsCompact(msgs) {
		t.Fatal("fixture did not reach context budget")
	}
	out, _, err := cfg.compactInLoop(context.Background(), msgs, nil)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.needsCompact(out) {
		t.Fatal("checkpoint did not reclaim context")
	}
	if !reflect.DeepEqual(out[len(out)-2:], original[len(original)-2:]) {
		t.Fatal("newest tool batch changed")
	}
	if !reflect.DeepEqual(msgs, original) {
		t.Fatal("checkpoint mutated its input")
	}
	resumed, err := session.Load(store.ID)
	if err != nil || !reflect.DeepEqual(resumed, out) {
		t.Fatalf("resumed checkpoint differs: %v", err)
	}
	data, err := os.ReadFile(archive)
	if err != nil || !strings.Contains(string(data), strings.Repeat("x", 16000)) {
		t.Fatal("archive did not retain the full observations")
	}
	previous := cfg.promptView(out)
	out = appendFixtureBatch(out, 9, 1000)
	if !isPrefixExtension(previous, cfg.promptView(out)) {
		t.Fatal("view changed immediately after a checkpoint")
	}
}

func TestCheckpointFallsBackToSummaryWithoutEnoughHeadroom(t *testing.T) {
	msgs := []llm.Message{{Role: "user", Kind: "task", Content: "keep the sources"}, {Role: "assistant", Content: strings.Repeat("decision", 5000)}}
	msgs = appendFixtureBatch(msgs, 0, 1000)
	calls := 0
	cfg := &Config{ContextLimit: 20000, CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
		calls++
		return "task remains", llm.Usage{}, nil
	}}
	if _, _, err := cfg.compactInLoop(context.Background(), msgs, nil); err != nil {
		t.Fatal(err)
	}
	if calls != 1 {
		t.Fatal("insufficient headroom did not fall back to summary")
	}
}

func TestPruneCheckpointDoesNotPersistTransientContext(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	store, err := session.New("transient-context")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	msgs := []llm.Message{{Role: "user", Kind: "task", Content: "task"}}
	for i := 0; i < 8; i++ {
		msgs = appendFixtureBatch(msgs, i, 16000)
	}
	for _, m := range msgs {
		if err := store.Append(m); err != nil {
			t.Fatal(err)
		}
	}
	msgs = append(msgs, llm.Message{Role: "user", Content: "transient context hook instruction"})
	cfg := &Config{Session: store, ContextLimit: 40000}
	if _, ok := cfg.pruneCheckpoint(msgs, cfg.Tools); ok {
		t.Fatal("transient context must not be committed as raw history")
	}
	saved, err := session.Load(store.ID)
	if err != nil || len(saved) != len(msgs)-1 {
		t.Fatal("transient context reached the session")
	}
}

func TestCheckpointLargeRawResultsFallBackToSummary(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	store, err := session.New("large-checkpoint")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	msgs := []llm.Message{{Role: "user", Kind: "task", Content: "task"}}
	// Each raw result stays under session's 4 MiB per-message limit (2.25 MiB),
	// renders truncated to 32 KiB in promptView, and leaves 2 unpruned raw
	// results (~4.5 MiB) even after pruning down to 35% headroom — exceeding
	// the 4 MiB checkpoint record limit and forcing summary fallback.
	for i := 0; i < 9; i++ {
		msgs = appendFixtureBatch(msgs, i, 2<<20+256<<10)
	}
	for _, m := range msgs {
		if err := store.Append(m); err != nil {
			t.Fatal(err)
		}
	}
	called := false
	cfg := &Config{Session: store, ContextLimit: DefaultContextLimit, CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
		called = true
		return "summary", llm.Usage{}, nil
	}}
	if _, _, err := cfg.compactInLoop(context.Background(), msgs, nil); err != nil {
		t.Fatal(err)
	}
	if !called {
		t.Fatal("oversized raw checkpoint did not use summary")
	}
	if _, err := session.Load(store.ID); err != nil {
		t.Fatalf("checkpoint cannot be resumed: %v", err)
	}
}

func TestPruneCheckpointAcceptsHydratedImages(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	store, err := session.New("image-checkpoint")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	msgs := []llm.Message{{Role: "user", Kind: "task", Content: "task", Images: []llm.Image{{Path: "image.png", MediaType: "image/png", Data: "aGVsbG8="}}}}
	for i := 0; i < 8; i++ {
		msgs = appendFixtureBatch(msgs, i, 16000)
	}
	for _, m := range msgs {
		if err := store.Append(m); err != nil {
			t.Fatal(err)
		}
	}
	cfg := &Config{Session: store, ContextLimit: 40000}
	out, ok := cfg.pruneCheckpoint(msgs, cfg.Tools)
	if !ok || out[0].Images[0].Data != msgs[0].Images[0].Data {
		t.Fatal("hydrated image blocked pruning or lost its data")
	}
}

func TestGraceCallCheckpointsNewResultsBeforeFinalRequest(t *testing.T) {
	msgs := []llm.Message{{Role: "user", Kind: "task", Content: "task"}}
	for i := 0; i < 30; i++ {
		msgs = appendFixtureBatch(msgs, i, 32000)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Messages []llm.Message `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Error(err)
		}
		if estimatePromptTokens(request.Messages, nil) >= DefaultContextLimit {
			t.Error("grace request exceeds context limit")
		}
		fmt.Fprint(w, textSSE("final report"))
	}))
	defer srv.Close()
	cfg := &Config{Client: &llm.Client{BaseURL: srv.URL, Model: "mock", APIKey: "fake"}, ContextLimit: DefaultContextLimit}
	text, _, err := cfg.graceCall(context.Background(), msgs, "summarize now", nil)
	if err != nil || text != "final report" {
		t.Fatalf("grace call=%q, %v", text, err)
	}
}

func TestGraceCheckpointUsageIncludesFinalAttempt(t *testing.T) {
	for _, finish := range []string{"stop", "length"} {
		t.Run(finish, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":\"final\"},\"finish_reason\":%q}],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":3}}\n\ndata: [DONE]\n\n", finish)
			}))
			defer srv.Close()
			var events llm.Usage
			cfg := &Config{Client: &llm.Client{BaseURL: srv.URL, Model: "mock", APIKey: "fake"}, ContextLimit: 10000,
				OnEvent: func(e Event) {
					if e.Kind == EventStepUsage {
						events.Add(e.Usage)
					}
				},
				CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
					return "summary", llm.Usage{PromptTokens: 5, CompletionTokens: 2, TotalTokens: 7}, nil
				},
			}
			cfg.LastPromptTokens = 8000
			_, usage, err := cfg.graceCall(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "finish"}}, "summarize now", nil)
			if usage.TotalTokens != 30 || events.TotalTokens != 30 || (err == nil) != (finish == "stop") {
				t.Fatalf("usage=%d events=%d err=%v", usage.TotalTokens, events.TotalTokens, err)
			}
		})
	}
}

func TestCheckpointRewriteFrequency(t *testing.T) {
	cfg := &Config{ContextLimit: DefaultContextLimit, ToolOutputPruning: newBool(false)}
	msgs := []llm.Message{{Role: "user", Kind: "task", Content: "task"}}
	checkpoints := 0
	for i := 0; i < 100; i++ {
		msgs = appendFixtureBatch(msgs, i, 16*1024)
		if cfg.needsCompact(msgs) {
			var err error
			msgs, _, err = cfg.compactInLoop(context.Background(), msgs, nil)
			if err != nil {
				t.Fatal(err)
			}
			checkpoints++
		}
		if cfg.needsCompact(msgs) {
			t.Fatal("checkpoint left context over budget")
		}
	}
	if checkpoints == 0 || checkpoints > 15 {
		t.Fatalf("100 batches caused %d rewrites, want occasional checkpoints", checkpoints)
	}
	t.Logf("100 x 16 KiB batches: %d checkpoints", checkpoints)
}

func TestCheckpointKeepsWireRequestsStableBetweenRewrites(t *testing.T) {
	root := t.TempDir()
	for i := 0; i < 100; i++ {
		if err := os.WriteFile(filepath.Join(root, fmt.Sprintf("fixture-%d", i)), []byte(strings.Repeat("x", 16*1024)), 0600); err != nil {
			t.Fatal(err)
		}
	}
	defs := ToolDefs()
	calls, checkpoints := 0, 0
	var traces []llm.RequestTrace
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Messages []llm.Message `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Error(err)
		}
		input := estimatePromptTokens(request.Messages, defs)
		if calls < 100 {
			call := llm.ToolCall{ID: fmt.Sprint(calls), Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: fmt.Sprintf(`{"path":"fixture-%d"}`, calls)}}
			chunk, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"tool_calls": []any{map[string]any{"index": 0, "id": call.ID, "function": call.Function}}}}}})
			fmt.Fprintf(w, "data: %s\n\n", chunk)
		} else {
			fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"done\"}}]}\n\n")
		}
		calls++
		fmt.Fprintf(w, "data: {\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n", input)
	}))
	defer srv.Close()
	cfg := &Config{Client: &llm.Client{BaseURL: srv.URL, Model: "mock", APIKey: "fake"}, Exec: &tools.Executor{Root: root}, Tools: defs, Mode: "auto", MaxSteps: -1, ContextLimit: DefaultContextLimit, TraceRequests: true, ToolOutputPruning: newBool(false),
		OnEvent: func(e Event) {
			if e.Request != nil {
				traces = append(traces, *e.Request)
			}
		},
		OnCompact: func(_ []llm.Message, _ llm.Usage, _ string) { checkpoints++ },
		CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
			t.Fatal("tool output checkpoints should suffice")
			return "", llm.Usage{}, nil
		},
	}
	text, _, err := cfg.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "read all fixtures"}})
	if err != nil || text != "done" || len(traces) != 101 {
		t.Fatalf("Run=%q, %v, requests=%d", text, err, len(traces))
	}
	rewrites := 0
	for _, trace := range traces[1:] {
		if trace.Relation == "rewrite" {
			rewrites++
		} else if trace.Relation != "append" {
			t.Fatalf("unexpected relation %s", trace.Relation)
		}
	}
	if rewrites != checkpoints || rewrites == 0 || rewrites > 15 {
		t.Fatalf("wire rewrites=%d checkpoints=%d", rewrites, checkpoints)
	}
	t.Logf("101 wire requests: %d checkpoints, %d append-only transitions", checkpoints, 100-rewrites)
}

func TestBlockedGraceCheckpointIncludesDrainedJob(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("BASH_ENV", "")
	root := t.TempDir()
	store, err := session.New("blocked-drain-checkpoint")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	task := llm.Message{Role: "user", Kind: "task", Content: "run checks"}
	if err := store.Append(task); err != nil {
		t.Fatal(err)
	}
	ex := &tools.Executor{Root: root, Plugins: &fakePluginRunner{result: map[string]string{"read": strings.Repeat("x", 2000)}}}
	job, err := ex.BashBackground(context.Background(), tools.BashArgs{Command: "while [ ! -f release ]; do sleep 0.01; done; echo UNIQUE-JOB-RESULT", Background: true})
	if err != nil {
		t.Fatal(err)
	}
	defer job.Cancel()
	calls := 0
	compacts := 0
	summarySawJob := false
	cfg := &Config{Exec: ex, Session: store, Tools: ToolDefs(), Mode: "auto", ContextLimit: 10000, DrainTimeout: time.Second}
	cfg.OnEvent = func(e Event) {
		if e.Kind == EventBackgroundWait {
			if err := os.WriteFile(filepath.Join(root, "release"), nil, 0600); err != nil {
				t.Fatal(err)
			}
			<-job.Done()
		}
	}
	cfg.CompactHistory = func(_ context.Context, h []llm.Message) (string, llm.Usage, error) {
		compacts++
		for _, m := range h {
			if strings.Contains(m.Content, "UNIQUE-JOB-RESULT") {
				summarySawJob = true
			}
		}
		return "summary of available history", llm.Usage{}, nil
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body := func() string {
			calls++
			if calls > 3 {
				return textSSE("blocked report")
			}
			msg := llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: fmt.Sprint(calls), Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: fmt.Sprintf(`{"path":"missing-%d"}`, calls)}}}}
			b, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"tool_calls": []any{map[string]any{"index": 0, "id": msg.ToolCalls[0].ID, "function": msg.ToolCalls[0].Function}}}}}})
			prompt := 10
			if calls == 3 {
				// Leave 100 tokens before the tool-less prompt hits its
				// trigger; the drained job and closing instruction exceed it.
				prompt = 6900 + estimatePromptTokens(nil, cfg.Tools) - estimatePromptTokens(nil, nil)
			}
			return fmt.Sprintf("data: %s\n\ndata: {\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n", b, prompt)
		}()
		fmt.Fprint(w, body)
	}))
	defer srv.Close()
	cfg.Client = &llm.Client{BaseURL: srv.URL, Model: "mock", APIKey: "fake"}
	_, _, err = cfg.Run(context.Background(), []llm.Message{task})
	if err == nil || cfg.LastTerminalReason != TerminalBlocked {
		t.Fatalf("err=%v reason=%s", err, cfg.LastTerminalReason)
	}
	saved, err := session.Load(store.ID)
	if err != nil {
		t.Fatal(err)
	}
	savedSawJob := false
	for _, m := range saved {
		if strings.Contains(m.Content, "UNIQUE-JOB-RESULT") {
			savedSawJob = true
		}
	}
	t.Logf("compacts=%d job delivered=%v summarizer saw job=%v saved history retains job=%v", compacts, job.Delivered(), summarySawJob, savedSawJob)
	if compacts != 1 {
		t.Fatalf("expected grace checkpoint; got %d", compacts)
	}
	if job.Delivered() && !summarySawJob && !savedSawJob {
		t.Error("checkpoint lost delivered job result without summarizing it")
	}
}

func TestPruneCheckpointReclaimsDeepHeadroom(t *testing.T) {
	cfg := &Config{ContextLimit: 50000, ToolOutputPruning: newBool(false)}
	budget := cfg.contextBudget()
	reclaimTarget := budget * 7 / 20
	acceptCeiling := budget * 3 / 5

	msgs := []llm.Message{{Role: "user", Kind: "task", Content: "inspect files"}}
	for i := 0; i < 16; i++ {
		msgs = appendFixtureBatch(msgs, i, 8192)
	}
	if !cfg.needsCompact(msgs) {
		t.Fatal("fixture did not reach compaction budget")
	}
	out, ok := cfg.pruneCheckpoint(msgs, cfg.Tools)
	if !ok {
		t.Fatal("expected pruneCheckpoint to succeed")
	}
	toks := cfg.contextTokens(cfg.promptView(out), cfg.Tools)
	if toks > reclaimTarget {
		t.Fatalf("pruneCheckpoint stopped early: got %d tokens, want <= %d (35%% reclaim target; 60%% ceiling=%d)", toks, reclaimTarget, acceptCeiling)
	}
	if !reflect.DeepEqual(out[len(out)-2:], msgs[len(msgs)-2:]) {
		t.Fatal("newest tool batch was modified")
	}
	// Once reclaimTarget is reached, newer eligible batches before newestBatch
	// should stay unpruned rather than pruning unnecessarily past the 35% target.
	prunedCount, keptOlder := 0, 0
	for i := 0; i < len(out)-2; i++ {
		if out[i].Role != "tool" {
			continue
		}
		if out[i].Content == prunedToolResultPlaceholder {
			prunedCount++
		} else {
			keptOlder++
		}
	}
	if prunedCount < 10 || keptOlder == 0 {
		t.Fatalf("unexpected prune depth: pruned=%d keptOlder=%d tokens=%d target=%d", prunedCount, keptOlder, toks, reclaimTarget)
	}
}

func TestPruneCheckpointAcceptsBetweenReclaimTargetAndCeiling(t *testing.T) {
	cfg := &Config{
		ContextLimit: 50000,
		CompactHistory: func(context.Context, []llm.Message) (string, llm.Usage, error) {
			t.Fatal("raw pruning between 35% and 60% must not fall back to summary compaction")
			return "", llm.Usage{}, nil
		},
	}
	budget := cfg.contextBudget()
	reclaimTarget := budget * 7 / 20
	acceptCeiling := budget * 3 / 5

	// Irreducible assistant narration (~13,500 tokens) plus newestBatch (~2,000 tokens)
	// keeps post-prune size near ~45% of trigger budget (between 35% reclaimTarget and 60% acceptCeiling).
	msgs := []llm.Message{
		{Role: "user", Kind: "task", Content: "analyze"},
		{Role: "assistant", Content: strings.Repeat("analysis-", 4500)},
	}
	for i := 0; i < 8; i++ {
		msgs = appendFixtureBatch(msgs, i, 12000)
	}
	msgs = appendFixtureBatch(msgs, 8, 6000)
	if !cfg.needsCompact(msgs) {
		t.Fatal("fixture did not reach compaction budget")
	}
	out, ok := cfg.pruneCheckpoint(msgs, cfg.Tools)
	if !ok {
		t.Fatal("expected pruneCheckpoint to accept result between 35% reclaim target and 60% ceiling")
	}
	toks := cfg.contextTokens(cfg.promptView(out), cfg.Tools)
	if toks <= reclaimTarget || toks > acceptCeiling {
		t.Fatalf("post-prune tokens = %d, want in (%d, %d]", toks, reclaimTarget, acceptCeiling)
	}
	if _, _, err := cfg.compactInLoop(context.Background(), msgs, nil); err != nil {
		t.Fatalf("compactInLoop failed: %v", err)
	}
}

func TestPruneCheckpointPreservesProtectedOutputsAndRequiresChange(t *testing.T) {
	cfg := &Config{ContextLimit: 60000, ToolOutputPruning: newBool(false)}
	budget := cfg.contextBudget()
	reclaimTarget := budget * 7 / 20
	acceptCeiling := budget * 3 / 5

	failure, err := checkpoint.Observe("background command failed", 4096)
	if err != nil {
		t.Fatal(err)
	}
	receipt := session.SubtaskResult{
		InvocationID: "sub-1",
		Status:       "completed", Transcript: "transcripts/sub.jsonl",
		Result: strings.Repeat("r", 256),
	}
	msgs := []llm.Message{{Role: "user", Kind: "task", Content: "verify invariants"}}
	// Protected batch 0: ToolError
	msgs = append(msgs,
		llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "err-1", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{}`}}}},
		llm.Message{Role: "tool", ToolCallID: "err-1", ToolError: true, Content: strings.Repeat("E", 4000)},
	)
	// Protected batch 1: SubtaskResultKind (already bounded, single latest receipt)
	msgs = append(msgs,
		llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "sub-1", Type: "function", Function: llm.FunctionCall{Name: "delegate", Arguments: `{}`}}}},
		llm.Message{Role: "tool", Kind: session.SubtaskResultKind, ToolCallID: "sub-1", InvocationID: "sub-1", Content: receipt.Text(), Observation: &llm.ToolObservation{Tool: "delegate", OutputFile: "transcripts/sub.jsonl"}},
	)
	// Protected batch 2: ask_user
	msgs = append(msgs,
		llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "ask-1", Type: "function", Function: llm.FunctionCall{Name: "ask_user", Arguments: `{}`}}}},
		llm.Message{Role: "tool", ToolCallID: "ask-1", Content: strings.Repeat("U", 4000)},
	)
	// Protected batch 3: stoppedFailure
	msgs = append(msgs,
		llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "stop-1", Type: "function", Function: llm.FunctionCall{Name: "bash", Arguments: `{"killJobId":"bg-1"}`}}}},
		llm.Message{Role: "tool", ToolCallID: "stop-1", Content: strings.Repeat("S", 4000), Observation: &llm.ToolObservation{Tool: "bash", CompletedJob: &llm.JobCompletion{Failure: &failure}}},
	)
	// Prunable batches 0..13 + newestBatch (14)
	for i := 0; i < 15; i++ {
		msgs = appendFixtureBatch(msgs, i, 10000)
	}
	if !cfg.needsCompact(msgs) {
		t.Fatal("fixture did not reach compaction budget")
	}
	out, ok := cfg.pruneCheckpoint(msgs, cfg.Tools)
	if !ok {
		t.Fatal("expected pruneCheckpoint to succeed")
	}
	for _, idx := range []int{2, 4, 6, 8, len(msgs) - 1} {
		if out[idx].Content != msgs[idx].Content {
			t.Fatalf("protected message %d was modified: got %q", idx, out[idx].Content)
		}
	}
	toks := cfg.contextTokens(cfg.promptView(out), cfg.Tools)
	if toks > reclaimTarget || toks > acceptCeiling {
		t.Fatalf("post-prune tokens = %d, want <= %d", toks, reclaimTarget)
	}

	// Never return true when nothing actually changed (even if already <= reclaimTarget).
	unprunable := []llm.Message{
		{Role: "user", Kind: "task", Content: "tiny"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "short", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{}`}}}},
		{Role: "tool", ToolCallID: "short", Content: "ok"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "last", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{}`}}}},
		{Role: "tool", ToolCallID: "last", Content: strings.Repeat("x", 1000)},
	}
	if _, ok := cfg.pruneCheckpoint(unprunable, cfg.Tools); ok {
		t.Fatal("pruneCheckpoint returned true when neither receipts nor tool outputs changed")
	}
}

func TestPruneCheckpointPreservesOutputFilePointer(t *testing.T) {
	cfg := &Config{ContextLimit: 20000}
	outFile := "/tmp/session/bash-output/bash-123.log"
	msgs := []llm.Message{
		{Role: "user", Kind: "task", Content: "check logs"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "b1", Type: "function", Function: llm.FunctionCall{Name: "bash", Arguments: `{"command":"go test ./..."}`}}}},
		{Role: "tool", ToolCallID: "b1", Content: strings.Repeat("x", 32000), Observation: &llm.ToolObservation{Tool: "bash", OutputFile: outFile}},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "b2", Type: "function", Function: llm.FunctionCall{Name: "bash", Arguments: `{"command":"echo ok"}`}}}},
		{Role: "tool", ToolCallID: "b2", Content: "ok", Observation: &llm.ToolObservation{Tool: "bash", OutputFile: outFile}},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "last", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{}`}}}},
		{Role: "tool", ToolCallID: "last", Content: strings.Repeat("y", 12000)},
	}
	if !cfg.needsCompact(msgs) {
		t.Fatal("fixture did not reach compaction budget")
	}
	out, ok := cfg.pruneCheckpoint(msgs, cfg.Tools)
	if !ok {
		t.Fatal("expected pruneCheckpoint to succeed")
	}
	if !strings.Contains(out[2].Content, outFile) || !strings.Contains(out[2].Content, "bash") {
		t.Fatalf("pruned bash placeholder lost output pointer: %q", out[2].Content)
	}
	if out[4].Content != "ok" {
		t.Fatalf("short message should never grow to placeholder: %q", out[4].Content)
	}
	// Pathological >320B path falls back to the plain placeholder.
	longMsg := llm.Message{Role: "tool", Observation: &llm.ToolObservation{Tool: "bash", OutputFile: "/" + strings.Repeat("a", 400)}}
	if got := prunedToolPlaceholder(longMsg, false); got != prunedToolResultPlaceholder {
		t.Fatalf("long OutputFile fallback = %q, want %q", got, prunedToolResultPlaceholder)
	}
}

func TestPruneCheckpointPrunesResolvedFailuresOnly(t *testing.T) {
	cfg := &Config{ContextLimit: 35000}
	fpResolved := factDigest("bash:test-a")
	fpUnresolved := factDigest("bash:test-b")
	fpRelapsed := factDigest("bash:test-c")
	msgs := []llm.Message{
		{Role: "user", Kind: "task", Content: "fix tests"},
		// Resolved failure (later succeeded at index 4).
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "f1", Type: "function", Function: llm.FunctionCall{Name: "bash", Arguments: `{"command":"test-a"}`}}}},
		{Role: "tool", ToolCallID: "f1", ToolError: true, Content: strings.Repeat("A", 32000), Observation: &llm.ToolObservation{Tool: "bash", Fingerprint: fpResolved, OutputFile: "/s/bash-a.log"}},
		// Success resolving test-a.
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "s1", Type: "function", Function: llm.FunctionCall{Name: "bash", Arguments: `{"command":"test-a"}`}}}},
		{Role: "tool", ToolCallID: "s1", Content: "PASS", Observation: &llm.ToolObservation{Tool: "bash", Fingerprint: fpResolved}},
		// Unresolved failure.
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "f2", Type: "function", Function: llm.FunctionCall{Name: "bash", Arguments: `{"command":"test-b"}`}}}},
		{Role: "tool", ToolCallID: "f2", ToolError: true, Content: strings.Repeat("B", 30000), Observation: &llm.ToolObservation{Tool: "bash", Fingerprint: fpUnresolved, OutputFile: "/s/bash-b.log"}},
		// Earlier success followed by a later failure of test-c (must NOT prune the later failure).
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "s3", Type: "function", Function: llm.FunctionCall{Name: "bash", Arguments: `{"command":"test-c"}`}}}},
		{Role: "tool", ToolCallID: "s3", Content: "PASS", Observation: &llm.ToolObservation{Tool: "bash", Fingerprint: fpRelapsed}},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "f3", Type: "function", Function: llm.FunctionCall{Name: "bash", Arguments: `{"command":"test-c"}`}}}},
		{Role: "tool", ToolCallID: "f3", ToolError: true, Content: strings.Repeat("C", 12000), Observation: &llm.ToolObservation{Tool: "bash", Fingerprint: fpRelapsed, OutputFile: "/s/bash-c.log"}},
		// Newest batch.
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "last", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{}`}}}},
		{Role: "tool", ToolCallID: "last", Content: "ok"},
	}
	if !cfg.needsCompact(msgs) {
		t.Fatal("fixture did not reach compaction budget")
	}
	out, ok := cfg.pruneCheckpoint(msgs, cfg.Tools)
	if !ok {
		t.Fatal("expected Pass 2 to prune resolved failure and avoid summary compaction")
	}
	if !strings.Contains(out[2].Content, "later resolved") || !strings.Contains(out[2].Content, "/s/bash-a.log") {
		t.Fatalf("resolved failure was not pruned with pointer: %q", out[2].Content)
	}
	if out[6].Content != msgs[6].Content {
		t.Fatalf("unresolved failure must remain intact, got %q", out[6].Content)
	}
	if out[10].Content != msgs[10].Content {
		t.Fatalf("relapsed failure after earlier success must remain intact, got %q", out[10].Content)
	}
}

func TestPruneCheckpointPrunesOldCompletedBackgroundJobs(t *testing.T) {
	cfg := &Config{ContextLimit: 20000}
	now := time.Now().UTC()
	exitZero := 0
	exitFail := 1
	msgs := []llm.Message{
		{Role: "user", Kind: "task", Content: "monitor background builds"},
		// Older completed successful background job -> prunable.
		{
			Role:    "user",
			Kind:    "job",
			Content: "Background job bg-1 finished (exit 0).\n" + strings.Repeat("build log line\n", 3000),
			Observation: &llm.ToolObservation{
				Tool:       "bash",
				OutputFile: "/tmp/session/bash-output/bg-1.log",
				Jobs: []checkpoint.Job{{
					ID: "bg-1", Started: now, Command: "make", OutputFile: "/tmp/session/bash-output/bg-1.log",
					Status: checkpoint.Done, ExitCode: &exitZero, Delivered: true,
				}},
			},
		},
		// Older failed background job -> MUST remain intact.
		{
			Role:      "user",
			Kind:      "job",
			ToolError: true,
			Content:   "Background job bg-2 finished with error (exit 1).\n" + strings.Repeat("err\n", 400),
			Observation: &llm.ToolObservation{
				Tool:       "bash",
				OutputFile: "/tmp/session/bash-output/bg-2.log",
				Jobs: []checkpoint.Job{{
					ID: "bg-2", Started: now, Command: "make test", OutputFile: "/tmp/session/bash-output/bg-2.log",
					Status: checkpoint.Done, ExitCode: &exitFail, Error: "exit status 1", Delivered: true,
				}},
			},
		},
		// Older still-running job notice -> MUST remain intact.
		{
			Role:    "user",
			Kind:    "job",
			Content: "Background job bg-3 is still running.\n" + strings.Repeat("info\n", 200),
			Observation: &llm.ToolObservation{
				Tool: "bash",
				Jobs: []checkpoint.Job{{
					ID: "bg-3", Started: now, Command: "sleep 60", Status: checkpoint.Running,
				}},
			},
		},
		// Newest batch -> MUST remain intact.
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "last", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: `{}`}}}},
		{Role: "tool", ToolCallID: "last", Content: "latest output"},
	}
	if !cfg.needsCompact(msgs) {
		t.Fatal("fixture did not reach compaction budget")
	}
	out, _, err := cfg.compactInLoop(context.Background(), msgs, nil)
	if err != nil {
		t.Fatalf("compactInLoop failed: %v", err)
	}
	if !strings.Contains(out[1].Content, "bg-1") || !strings.Contains(out[1].Content, "/tmp/session/bash-output/bg-1.log") || len(out[1].Content) > 200 {
		t.Fatalf("old successful background job was not pruned cleanly: %q", out[1].Content)
	}
	if out[2].Content != msgs[2].Content {
		t.Fatalf("failed background job was pruned: %q", out[2].Content)
	}
	if out[3].Content != msgs[3].Content {
		t.Fatalf("running background job was pruned: %q", out[3].Content)
	}
	if cfg.LastCompactStats == nil || cfg.LastCompactStats.Mode != "prune" || cfg.LastCompactStats.PrunedOutputs != 1 || cfg.LastCompactStats.AfterTokens >= cfg.LastCompactStats.BeforeTokens {
		t.Fatalf("unexpected LastCompactStats for prune: %+v", cfg.LastCompactStats)
	}
}

func TestSessionMatchesRepairedCachesRichMessages(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	store, err := session.New("rich-sync-cache")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	now := time.Now().UTC().Truncate(time.Millisecond)
	exitZero := 0
	msgs := []llm.Message{
		{
			Role:    "user",
			Kind:    "task",
			Content: "check rich fields",
			Files:   []llm.TextAttachment{{Path: "notes.txt", Content: "hello"}},
		},
		{
			Role: "assistant",
			ToolCalls: []llm.ToolCall{{
				ID: "c1", Type: "function", Function: llm.FunctionCall{Name: "bash", Arguments: `{"command":"echo hi"}`},
			}},
			ToolInvocations: []llm.ToolInvocation{{
				ID: "inv-1", CallIndex: 0, ToolCallID: "c1", ToolName: "bash",
				OriginalArguments: `{"command":"echo hi"}`, Arguments: `{"command":"echo hi"}`,
			}},
			GeminiThoughtSignatures: map[string]string{"c1": "sig-abc"},
		},
		{
			Role:         "tool",
			ToolCallID:   "c1",
			InvocationID: "inv-1",
			Content:      "hi",
			Observation: &llm.ToolObservation{
				Tool:        "bash",
				Fingerprint: factDigest("bash:echo hi"),
				Command:     "echo hi",
				OutputFile:  "/tmp/out.log",
				Jobs: []checkpoint.Job{{
					ID: "j1", Started: now, Command: "echo hi", Status: checkpoint.Done, ExitCode: &exitZero, Delivered: true,
				}},
			},
		},
	}
	for _, m := range msgs {
		if err := store.Append(m); err != nil {
			t.Fatal(err)
		}
	}

	cfg := &Config{Session: store}
	if _, _, hashable := hashPersistedHistory(msgs); !hashable {
		t.Fatal("hashPersistedHistory returned hashable=false for realistic messages with Observation/ToolInvocations")
	}
	if !cfg.sessionMatchesRepaired(msgs) {
		t.Fatal("first sessionMatchesRepaired failed on identical history")
	}
	if cfg.sessionSync == nil {
		t.Fatal("sessionSync cache was not populated after match")
	}
	// Second check should hit sessionSync cache without failing.
	if !cfg.sessionMatchesRepaired(msgs) {
		t.Fatal("cached sessionMatchesRepaired failed")
	}
	// Mutating an Observation field in memory MUST bust the hash and fail match.
	mutated := append([]llm.Message(nil), msgs...)
	obsCopy := *mutated[2].Observation
	obsCopy.OutputFile = "/tmp/tampered.log"
	mutated[2].Observation = &obsCopy
	if cfg.sessionMatchesRepaired(mutated) {
		t.Fatal("sessionMatchesRepaired matched after in-memory Observation mutation")
	}
}
