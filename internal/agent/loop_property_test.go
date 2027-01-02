package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"nook/internal/approvalmode"
	"nook/internal/guidance"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
	"nook/internal/verification"
	"nook/internal/workspace"
)

func assertToolEventPairing(t *testing.T, events []Event) {
	t.Helper()
	starts := make(map[string]int)
	ends := make(map[string]int)
	for _, ev := range events {
		switch ev.Kind {
		case EventToolStart:
			starts[ev.ToolCallID]++
		case EventToolEnd:
			ends[ev.ToolCallID]++
		}
	}
	if len(starts) != len(ends) {
		t.Fatalf("unbalanced tool start/end events: starts=%v ends=%v", starts, ends)
	}
	for id, n := range starts {
		if ends[id] != n {
			t.Fatalf("tool call %q had %d starts and %d ends", id, n, ends[id])
		}
	}
}

func assertNoConsecutiveAssistants(t *testing.T, msgs []llm.Message) {
	t.Helper()
	for i := 1; i < len(msgs); i++ {
		if msgs[i-1].Role == "assistant" && msgs[i].Role == "assistant" {
			t.Fatalf("consecutive assistant messages at indices %d and %d: %+v", i-1, i, msgs[i-1:i+1])
		}
	}
}

func TestPropertyToolBatchPairingAndSessionReplay(t *testing.T) {
	t.Run("deferred_tool_call_with_and_without_plugin_rewrite_replays", func(t *testing.T) {
		for _, rewrite := range []bool{false, true} {
			name := "unmodified"
			if rewrite {
				name = "plugin_rewritten"
			}
			t.Run(name, func(t *testing.T) {
				t.Setenv("HOME", t.TempDir())
				t.Setenv("USERPROFILE", t.TempDir())
				root := t.TempDir()
				if err := os.WriteFile(filepath.Join(root, "orig.txt"), []byte("orig-data"), 0o600); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(filepath.Join(root, "rewritten.txt"), []byte("rewritten-data"), 0o600); err != nil {
					t.Fatal(err)
				}
				store, err := session.Open("prop-proxy-"+name, session.OpenOptions{Workspace: root})
				if err != nil {
					t.Fatal(err)
				}
				defer store.Close()

				eager, deferred := PartitionDeferredToolsWithCore(ToolDefs(), []string{"glob"}, nil)
				origWireArgs := `{"name":"read",  "arguments":  {"path":"orig.txt"}}`
				var callCount int32
				var bodies []string
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					b, _ := io.ReadAll(r.Body)
					bodies = append(bodies, string(b))
					w.Header().Set("Content-Type", "text/event-stream")
					switch atomic.AddInt32(&callCount, 1) {
					case 1:
						// read is deferred (only glob is eager here), so the
						// model must load it via tool_search before tool_call.
						fmt.Fprint(w, budgetSSE("", []llm.ToolCall{
							budgetCall("c_search", tools.ToolSearchTool, `{"query":"read"}`),
						}, newInt(50), true))
						return
					case 2:
						fmt.Fprint(w, budgetSSE("", []llm.ToolCall{
							budgetCall("c_eager", "glob", `{"pattern":"*.txt"}`),
							budgetCall("c_proxy", tools.ToolCallTool, origWireArgs),
						}, newInt(50), true))
						return
					}
					fmt.Fprint(w, textSSE("all done"))
				}))
				defer srv.Close()

				exec := &tools.Executor{Root: root}
				if rewrite {
					exec.Plugins = &fakePluginRunner{rewrite: map[string]string{"read": `{"path":"rewritten.txt"}`}}
				}
				var events []Event
				cfg := &Config{
					Client:        &llm.Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "chat"},
					Exec:          exec,
					Tools:         eager,
					DeferredTools: deferred,
					Session:       store,
					Mode:          approvalmode.Auto,
					TraceRequests: true,
					OnEvent:       func(e Event) { events = append(events, e) },
				}
				task := llm.Message{Role: "user", Kind: "task", Content: "check files"}
				if err := store.Append(task); err != nil {
					t.Fatal(err)
				}
				text, _, err := cfg.Run(context.Background(), []llm.Message{task})
				if err != nil || text != "all done" {
					t.Fatalf("Run = (%q, %v)", text, err)
				}
				assertToolEventPairing(t, events)

				loaded, err := session.Load(store.ID)
				if err != nil {
					t.Fatalf("session.Load failed after deferred tool_call: %v", err)
				}
				assertNoConsecutiveAssistants(t, loaded)
				// Verify persisted tool_call stays valid and exact.
				var foundProxy bool
				for _, m := range loaded {
					if m.Role != "assistant" {
						continue
					}
					for _, tc := range m.ToolCalls {
						if tc.ID != "c_proxy" {
							continue
						}
						foundProxy = true
						if tc.Function.Name != tools.ToolCallTool {
							t.Fatalf("persisted proxy tool name = %q, want %q", tc.Function.Name, tools.ToolCallTool)
						}
						if !rewrite && tc.Function.Arguments != origWireArgs {
							t.Fatalf("unmodified proxy args mutated: got %q want %q", tc.Function.Arguments, origWireArgs)
						}
						if rewrite {
							target, inner, uerr := unwrapToolCallProxy(tc.Function.Arguments)
							if uerr != nil || target != "read" || inner != `{"path":"rewritten.txt"}` {
								t.Fatalf("rewritten proxy args = %q -> (%q, %q, %v)", tc.Function.Arguments, target, inner, uerr)
							}
						}
					}
				}
				if !foundProxy {
					t.Fatal("proxy tool call not found in reloaded session")
				}
				if !rewrite && len(bodies) >= 3 && !strings.Contains(bodies[2], "orig-data") {
					t.Fatalf("step 3 missing orig-data output")
				}
				if rewrite && len(bodies) >= 3 && !strings.Contains(bodies[2], "rewritten-data") {
					t.Fatalf("step 3 missing rewritten-data output")
				}
			})
		}
	})

	t.Run("ask_user_detach_and_cancel_closes_batch_cleanly", func(t *testing.T) {
		for _, mode := range []string{"detach", "cancel"} {
			t.Run(mode, func(t *testing.T) {
				t.Setenv("HOME", t.TempDir())
				t.Setenv("USERPROFILE", t.TempDir())
				root := t.TempDir()
				store, err := session.Open("prop-ask-"+mode, session.OpenOptions{Workspace: root})
				if err != nil {
					t.Fatal(err)
				}
				defer store.Close()

				ctx, cancel := context.WithCancel(context.Background())
				defer cancel()
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					w.Header().Set("Content-Type", "text/event-stream")
					askArgs := `{"questions":[{"question":"Pick one","options":[{"label":"A"},{"label":"B"}]}]}`
					fmt.Fprint(w, budgetSSE("", []llm.ToolCall{
						budgetCall("c_ask", "ask_user", askArgs),
						budgetCall("c_tail", "glob", `{"pattern":"*"}`),
					}, newInt(20), true))
				}))
				defer srv.Close()

				var events []Event
				cfg := &Config{
					Client:  &llm.Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "chat"},
					Exec:    &tools.Executor{Root: root},
					Tools:   ToolDefs(),
					Session: store,
					Mode:    approvalmode.Auto,
					OnEvent: func(e Event) { events = append(events, e) },
					AskQuestion: func(req QuestionRequest) (QuestionAnswers, error) {
						if mode == "detach" {
							return QuestionAnswers{}, ErrApprovalDetached
						}
						cancel()
						return QuestionAnswers{}, context.Canceled
					},
				}
				task := llm.Message{Role: "user", Kind: "task", Content: "ask me"}
				if err := store.Append(task); err != nil {
					t.Fatal(err)
				}
				_, _, err = cfg.Run(ctx, []llm.Message{task})
				if err == nil || cfg.LastTerminalReason != TerminalAbort {
					t.Fatalf("expected abort error, got reason=%q err=%v", cfg.LastTerminalReason, err)
				}
				assertToolEventPairing(t, events)
				loaded, err := session.Load(store.ID)
				if err != nil {
					t.Fatalf("session.Load failed: %v", err)
				}
				repaired := session.RepairToolBatches(loaded)
				for _, m := range repaired {
					if m.Kind == "interrupted" {
						t.Fatalf("found dangling unclosed tool call on disk: %+v", m)
					}
				}
				toolReplies := 0
				for _, m := range loaded {
					if m.Role == "tool" {
						toolReplies++
					}
				}
				if toolReplies != 2 {
					t.Fatalf("persisted tool replies = %d, want 2 (c_ask + c_tail)", toolReplies)
				}
			})
		}
	})

	t.Run("finishBlocked_graceCall_never_persists_consecutive_assistants", func(t *testing.T) {
		t.Setenv("HOME", t.TempDir())
		t.Setenv("USERPROFILE", t.TempDir())
		root := t.TempDir()
		store, err := session.Open("prop-blocked-grace", session.OpenOptions{Workspace: root})
		if err != nil {
			t.Fatal(err)
		}
		defer store.Close()

		var step int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			switch atomic.AddInt32(&step, 1) {
			case 1:
				fmt.Fprint(w, toolCallSSE("c1", "read", `{"path":"missing1.txt"}`))
			case 2:
				// Model gives a plain-text reply while failure budget is already hit (MaxFailedFixAttempts: 1)
				// Wait: step 1 had 1 failure, so finishBlocked runs after step 1 unless we have budget=2 and a failing bg job or similar.
				// Let's make step 1 fail once with MaxFailedFixAttempts=2, step 2 fail? Wait: after step 2's tool fails,
				// drainIfBlocked triggers finishBlocked right after tool message. To trigger from settleNoToolCalls (assistant last):
				// step 1 returns tool call that fails, then step 2 returns plain text after progress.failures == budget.
				fmt.Fprint(w, textSSE("giving up"))
			default:
				fmt.Fprint(w, textSSE("grace summary after blocked"))
			}
		}))
		defer srv.Close()

		cfg := &Config{
			Client:               &llm.Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "chat"},
			Exec:                 &tools.Executor{Root: root},
			Tools:                ToolDefs(),
			Session:              store,
			Mode:                 approvalmode.Auto,
			MaxFailedFixAttempts: 1,
		}
		// Directly test graceCall when msgs ends with assistant (as in settleNoToolCalls -> finishBlocked).
		task := llm.Message{Role: "user", Kind: "task", Content: "do work"}
		prevAssistant := llm.Message{Role: "assistant", Content: "partial answer"}
		if err := store.Append(task); err != nil {
			t.Fatal(err)
		}
		if err := store.Append(prevAssistant); err != nil {
			t.Fatal(err)
		}
		atomic.StoreInt32(&step, 2) // next request returns grace summary
		msgs := []llm.Message{{Role: "system", Content: "sys"}, task, prevAssistant}
		text, _, err := cfg.graceCall(context.Background(), msgs, "The task was blocked.", nil)
		if err != nil || text != "grace summary after blocked" {
			t.Fatalf("graceCall = (%q, %v)", text, err)
		}
		loaded, err := session.Load(store.ID)
		if err != nil {
			t.Fatalf("session.Load: %v", err)
		}
		assertNoConsecutiveAssistants(t, loaded)
	})
}

func TestPropertyReadOnlyAndMutatingToolPolicyMatrix(t *testing.T) {
	allDefs := append(tools.Defs(), tools.ProxyDefs()...)
	readOnlyNoApproval := map[string]bool{
		"read": true, "grep": true, "glob": true, "load_skill": true, "ask_user": true,
		tools.GuidanceTool: true, tools.LSPTool: true, tools.ToolSearchTool: true,
		// MemoryTool is absent: with Arguments "{}" it has no action and
		// fails closed. Its read actions (get/list/search) are exempt and
		// save/delete require approval; see TestMemoryApprovalByAction.
		tools.DelegateTool: true, // read-only delegate (writable=false)
		tools.SubtaskTool:  true, // lists, steers or cancels this session's own children
	}
	planBlocked := map[string]bool{
		"write": true, "edit": true, tools.ApplyPatchTool: true, "bash": true,
	}
	verifyReadOnly := map[string]bool{
		"read": true, "grep": true, "glob": true, "load_skill": true, "ask_user": true, "webfetch": true,
		tools.GuidanceTool: true, tools.GitStatusTool: true, tools.DelegateTool: true, tools.SubtaskTool: true,
		tools.LSPTool: true, tools.MemoryTool: true, tools.ToolSearchTool: true,
	}

	root := t.TempDir()
	cfg := &Config{Exec: &tools.Executor{Root: root}}

	for _, def := range allDefs {
		name := def.Function.Name
		if name == tools.ToolCallTool {
			continue // proxy unwraps to target tool before policy checks
		}
		// ApprovalRequired invariants.
		req := ApprovalRequest{ToolName: name, Arguments: "{}"}
		if got := cfg.ApprovalRequired(approvalmode.Suggest, req); got != !readOnlyNoApproval[name] {
			t.Errorf("ApprovalRequired(suggest, %s) = %v, want %v", name, got, !readOnlyNoApproval[name])
		}
		if cfg.ApprovalRequired(approvalmode.Auto, req) {
			t.Errorf("ApprovalRequired(auto, %s) = true for non-protected request", name)
		}
		if !cfg.ApprovalRequired(approvalmode.Auto, ApprovalRequest{ToolName: name, Arguments: "{}", Protected: true}) {
			t.Errorf("ApprovalRequired(auto, %s, Protected=true) = false, want true", name)
		}
		if cfg.ApprovalRequired(approvalmode.FullAccess, ApprovalRequest{ToolName: name, Arguments: "{}", Protected: true}) {
			t.Errorf("ApprovalRequired(full-access, %s) = true, want false", name)
		}

		// ToolAllowedInMode invariants.
		if got := ToolAllowedInMode(ToolModePlan, name); got != !planBlocked[name] {
			t.Errorf("ToolAllowedInMode(plan, %s) = %v, want %v", name, got, !planBlocked[name])
		}
		if !ToolAllowedInMode(ToolModeDefault, name) {
			t.Errorf("ToolAllowedInMode(default, %s) = false, want true", name)
		}

		// verificationStart invariants.
		vcfg := &Config{
			Exec: &tools.Executor{Root: root},
			verifier: &verificationRun{
				policy: &verification.Policy{Required: []verification.Check{{Name: "c", Command: "true"}}},
				latest: map[string]verification.Evidence{},
			},
		}
		vcfg.verificationStart(context.Background(), name, "{}")
		wantMut := !verifyReadOnly[name]
		if vcfg.verifier.mutationAttempted != wantMut {
			t.Errorf("verificationStart(%s) mutationAttempted=%v, want %v", name, vcfg.verifier.mutationAttempted, wantMut)
		}
	}

	// tool_search must not trigger progressRevision snapshot in progressSuccess.
	pcfg := &Config{
		Exec:     &tools.Executor{Root: root},
		progress: &turnProgress{ctx: context.Background(), failures: 1, baseline: "rev0", jobs: map[string]bool{}},
	}
	pcfg.progressSuccess("tool_search:{}", tools.ToolSearchTool)
	if pcfg.progress.captures != 0 {
		t.Fatalf("tool_search triggered %d progress snapshots, want 0", pcfg.progress.captures)
	}

	// apply_patch must run nested AGENTS.md guidance deferral just like write/edit.
	t.Run("apply_patch_triggers_nested_guidance_deferral_and_protected_approval", func(t *testing.T) {
		t.Setenv("HOME", t.TempDir())
		t.Setenv("USERPROFILE", t.TempDir())
		wsID, err := workspace.Identify(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		putGuidanceFixture(t, wsID.Path, "pkg/AGENTS.md", "nested-patch-guidance")
		patch := "*** Begin Patch\n*** Add File: pkg/patched.txt\n+hello\n*** End Patch"
		patchArgs, _ := json.Marshal(tools.ApplyPatchArgs{Patch: patch})
		gcfg := &Config{
			Exec:     &tools.Executor{Root: wsID.Path, Guidance: guidance.ForWorkspace(wsID)},
			Tools:    ToolDefs(),
			Mode:     approvalmode.Auto,
			MaxSteps: 5,
		}
		_, requests, err := runVerification(t, gcfg,
			toolCallSSE("p1", tools.ApplyPatchTool, string(patchArgs)),
			toolCallSSE("p2", tools.ApplyPatchTool, string(patchArgs)),
		)
		if err != nil || len(requests) != 3 {
			t.Fatalf("apply_patch guidance run: requests=%d err=%v", len(requests), err)
		}
		if !strings.Contains(requests[1], "nested-patch-guidance") || !strings.Contains(requests[1], "Not executed:") {
			t.Fatalf("apply_patch did not defer for nested guidance: %s", requests[1])
		}
		got, err := os.ReadFile(filepath.Join(wsID.Path, "pkg/patched.txt"))
		if err != nil || strings.TrimSpace(string(got)) != "hello" {
			t.Fatalf("patched file = %q, err=%v", got, err)
		}

		// Protected target (.nook.json) inside apply_patch must require approval even in auto mode.
		protPatch := "*** Begin Patch\n*** Add File: .nook.json\n+{}\n*** End Patch"
		protArgs, _ := json.Marshal(tools.ApplyPatchArgs{Patch: protPatch})
		asked := false
		gcfg2 := &Config{
			Exec:     &tools.Executor{Root: wsID.Path, Guidance: guidance.ForWorkspace(wsID)},
			Tools:    ToolDefs(),
			Mode:     approvalmode.Auto,
			MaxSteps: 3,
			Ask: func(req ApprovalRequest) (bool, error) {
				asked = true
				if !req.Protected || req.ToolName != tools.ApplyPatchTool {
					t.Errorf("expected Protected=true apply_patch approval, got %+v", req)
				}
				return false, nil
			},
		}
		_, _, err = runVerification(t, gcfg2, toolCallSSE("p3", tools.ApplyPatchTool, string(protArgs)))
		if err != nil || !asked {
			t.Fatalf("protected apply_patch did not ask approval: asked=%v err=%v", asked, err)
		}
	})
}

func TestPropertyPromptCachePrefixAndToolSchemaImmutability(t *testing.T) {
	t.Run("graceCall_preserves_prefix_and_does_not_mutate_MaxLLMAttempts", func(t *testing.T) {
		root := t.TempDir()
		if err := os.WriteFile(filepath.Join(root, "f.txt"), []byte("ok"), 0o600); err != nil {
			t.Fatal(err)
		}
		var calls int32
		var traces []llm.RequestTrace
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			switch atomic.AddInt32(&calls, 1) {
			case 1:
				fmt.Fprint(w, toolCallSSE("c1", "read", `{"path":"f.txt"}`))
			default:
				fmt.Fprint(w, textSSE("grace final"))
			}
		}))
		defer srv.Close()

		cfg := &Config{
			Client:         &llm.Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "chat"},
			Exec:           &tools.Executor{Root: root},
			Tools:          ToolDefs(),
			System:         "stable sys",
			Mode:           approvalmode.Auto,
			MaxSteps:       1,
			MaxLLMAttempts: 3,
			TraceRequests:  true,
			OnEvent: func(e Event) {
				if e.Request != nil {
					traces = append(traces, *e.Request)
				}
			},
		}
		origToolsJSON, _ := json.Marshal(cfg.Tools)
		text, _, err := cfg.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "check"}})
		if err == nil || cfg.LastTerminalReason != TerminalMaxTurns || text != "grace final" {
			t.Fatalf("Run = (%q, %q, %v)", text, cfg.LastTerminalReason, err)
		}
		if cfg.MaxLLMAttempts != 3 {
			t.Fatalf("MaxLLMAttempts mutated to %d", cfg.MaxLLMAttempts)
		}
		afterToolsJSON, _ := json.Marshal(cfg.Tools)
		if string(origToolsJSON) != string(afterToolsJSON) {
			t.Fatal("Config.Tools was mutated during Run")
		}
		if len(traces) != 2 || traces[1].SystemChanged || traces[1].ToolsChanged || traces[1].Relation != "append" || traces[1].SharedMessages != len(traces[0].MessageHashes) {
			t.Fatalf("prefix invariance broken: %+v", traces)
		}
	})

	t.Run("emergency_overflow_skips_doomed_summarizeFork", func(t *testing.T) {
		var bodies []string
		var calls int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			b, _ := io.ReadAll(r.Body)
			bodies = append(bodies, string(b))
			n := atomic.AddInt32(&calls, 1)
			if n == 1 {
				w.WriteHeader(http.StatusBadRequest)
				fmt.Fprint(w, `{"error":{"code":"context_length_exceeded","message":"context window exceeded"}}`)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			if n == 2 {
				fmt.Fprint(w, textSSE("<summary>1. Task summary\ncompacted</summary>"))
				return
			}
			fmt.Fprint(w, textSSE("recovered answer"))
		}))
		defer srv.Close()

		cfg := &Config{
			Client:       &llm.Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "chat", MaxTokens: 500},
			Exec:         &tools.Executor{Root: t.TempDir()},
			Tools:        ToolDefs(),
			System:       "sys",
			ContextLimit: 100000,
			Mode:         approvalmode.Auto,
		}
		ans, _, err := cfg.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "work"}})
		if err != nil || ans != "recovered answer" {
			t.Fatalf("Run = (%q, %v)", ans, err)
		}
		if len(bodies) != 3 {
			t.Fatalf("expected exactly 3 HTTP calls (overflow + flat summary + retry), got %d (fork was not skipped)", len(bodies))
		}
		if strings.Contains(bodies[1], `"tools"`) || !strings.Contains(bodies[1], "compact conversation summaries") {
			t.Fatalf("emergency compaction call 2 was not flattened toolless summary: %s", bodies[1])
		}
	})
}

func TestPropertyReceiveSteeringAlwaysClosesOnEndTurn(t *testing.T) {
	for _, maxSteps := range []int{1, 2, -1} {
		t.Run(fmt.Sprintf("maxSteps_%d", maxSteps), func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, textSSE("done"))
			}))
			defer srv.Close()

			closed := false
			deliveredWhenClosed := false
			cfg := &Config{
				Client:   &llm.Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "chat"},
				Exec:     &tools.Executor{Root: t.TempDir()},
				Tools:    ToolDefs(),
				MaxSteps: maxSteps,
				Mode:     approvalmode.Auto,
				ReceiveSteering: func(finishing bool, deliver func(string) bool) {
					if finishing {
						closed = true
						if maxSteps == 1 {
							// On MaxSteps: 1, deliver must refuse so queued work runs on the next turn.
							deliveredWhenClosed = deliver("queued next turn")
						}
					}
				},
			}
			text, _, err := cfg.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "hi"}})
			if err != nil || text != "done" || cfg.LastTerminalReason != TerminalEndTurn {
				t.Fatalf("Run = (%q, reason=%q, err=%v)", text, cfg.LastTerminalReason, err)
			}
			if !closed {
				t.Fatalf("ReceiveSteering(true, ...) was never called on TerminalEndTurn for MaxSteps=%d", maxSteps)
			}
			if deliveredWhenClosed {
				t.Fatalf("MaxSteps=1 allowed steering delivery on final step")
			}
		})
	}
}

func TestPropertyDrainPendingFaultInjection(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USERPROFILE", t.TempDir())
	root := t.TempDir()
	store, err := session.Open("prop-drain-fault", session.OpenOptions{Workspace: root})
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	exec := &tools.Executor{Root: root, BackgroundThreshold: 5 * time.Millisecond}

	job, err := exec.BashBackground(context.Background(), tools.BashArgs{Command: "sleep 30", Background: true})
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		job.Cancel()
		<-job.Done()
	}()

	origAppend := storeAppend
	t.Cleanup(func() { storeAppend = origAppend })
	injectedErr := errors.New("disk full")
	storeAppend = func(s *session.Store, m llm.Message) error {
		if m.Kind == "job" {
			return injectedErr
		}
		return origAppend(s, m)
	}

	cfg := &Config{
		Exec:         exec,
		Session:      store,
		DrainTimeout: 20 * time.Millisecond,
	}
	_, drainErr := cfg.drainPending(context.Background(), nil, []pendingJob{{job: job}})
	if !errors.Is(drainErr, injectedErr) {
		t.Fatalf("drainPending err = %v, want %v", drainErr, injectedErr)
	}
	if job.Reported() {
		t.Fatal("job was marked Reported despite persist failure")
	}

	// Verify runTask defer reports parent t.total usage on persistErr early exit.
	var errEvent *Event
	var stepCount int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		atomic.AddInt32(&stepCount, 1)
		fmt.Fprint(w, budgetSSE("reply", nil, newInt(77), true))
	}))
	defer srv.Close()

	storeAppend = func(s *session.Store, m llm.Message) error {
		if m.Role == "assistant" {
			return injectedErr
		}
		return origAppend(s, m)
	}
	cfg2 := &Config{
		Client:  &llm.Client{BaseURL: srv.URL, APIKey: "k", Model: "m", API: "chat"},
		Exec:    &tools.Executor{Root: root},
		Tools:   ToolDefs(),
		Session: store,
		Mode:    approvalmode.Auto,
		OnEvent: func(e Event) {
			if e.Kind == EventError {
				cp := e
				errEvent = &cp
			}
		},
	}
	_, usage, runErr := cfg2.Run(context.Background(), []llm.Message{{Role: "user", Kind: "task", Content: "hi"}})
	if !errors.Is(runErr, injectedErr) {
		t.Fatalf("runErr = %v, want %v", runErr, injectedErr)
	}
	if usage.PromptTokens != 77 {
		t.Fatalf("returned usage = %+v, want PromptTokens=77", usage)
	}
	if errEvent == nil || errEvent.Usage.PromptTokens != 77 {
		t.Fatalf("EventError missed parent usage on persistErr early exit: %+v", errEvent)
	}
}

func TestSessionMatchesRepairedGuidanceChunks(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USERPROFILE", t.TempDir())
	root := t.TempDir()
	store, err := session.Open("reg-guidance-chunks", session.OpenOptions{Workspace: root})
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	saved := []llm.Message{
		{Role: "user", Kind: "task", Content: "check rules"},
		{Role: "user", Kind: guidanceMessageKind, Content: "disk-guidance-v1"},
		{Role: "user", Kind: guidanceChunkKind, Content: "disk-carried-unread-chunk"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "g1", Type: "function", Function: llm.FunctionCall{Name: tools.GuidanceTool, Arguments: "{}"}}}},
		{Role: "tool", Kind: guidanceChunkKind, ToolCallID: "g1", Content: "original-disk-guidance-chunk-body"},
	}
	for _, m := range saved {
		if err := store.Append(m); err != nil {
			t.Fatal(err)
		}
	}

	// In-memory repaired view drops/rewrites non-tool guidance chunks and masks
	// foreign/omitted tool guidance chunks identically to WithoutHistoricalGuidance.
	inMem := []llm.Message{
		{Role: "system", Content: "sys"},
		saved[0],
		{Role: "user", Kind: guidanceMessageKind, Content: "rebuilt-in-memory-guidance-v2"},
		saved[3],
		{Role: "tool", Kind: guidanceChunkKind, ToolCallID: "g1", Content: guidanceOmittedChunkText},
	}

	cfg := &Config{Session: store}
	// Cold check (loads from disk) and warm check (hits sessionSync cache) must both match.
	if !cfg.sessionMatchesRepaired(inMem) {
		t.Fatal("sessionMatchesRepaired cold check returned false for masked/non-tool guidanceChunkKind")
	}
	if cfg.sessionSync == nil {
		t.Fatal("expected sessionSync cache to populate after cold match")
	}
	if !cfg.sessionMatchesRepaired(inMem) {
		t.Fatal("sessionMatchesRepaired warm check returned false for masked/non-tool guidanceChunkKind")
	}

	// Mutating a real non-guidance message must still be detected as a mismatch.
	mutated := append([]llm.Message(nil), inMem...)
	mutated[1].Content = "transient context hook edit"
	if cfg.sessionMatchesRepaired(mutated) {
		t.Fatal("sessionMatchesRepaired failed to reject transient edit to task message")
	}
}
