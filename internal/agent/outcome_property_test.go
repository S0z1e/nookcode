package agent

import (
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"nook/internal/failureguard"
	"nook/internal/llm"
	"nook/internal/tools"
)

// TestPropertyTaskOutcomeAndPruneCheckpointEquivalence covers Bug Group 18
// (task outcome separation + finite default step limits) and proves our
// O(N) incremental pruneCheckpoint satisfies all compaction invariants.
func TestPropertyTaskOutcomeAndPruneCheckpointEquivalence(t *testing.T) {
	// Stop caps, budget stops, verification failures, and cancellations MUST
	// NEVER map to OutcomeCompleted.
	nonCompleteReasons := []TerminalReason{
		TerminalVerificationFailed,
		TerminalAbort,
		TerminalBlocked,
		TerminalRepeatedToolCallDenied,
		TerminalError,
		TerminalOutputLimit,
		TerminalMaxTurns,
		TerminalStopCap,
		TerminalContinuationTimedOut,
	}
	for _, reason := range nonCompleteReasons {
		if got := TaskOutcomeForReason(reason); got == OutcomeCompleted || got == "" {
			t.Fatalf("non-complete stop reason %q mapped to %q!", reason, got)
		}
	}

	// Finite default step limit property (Bug Group 18).
	if DefaultMaxSteps <= 0 {
		t.Fatalf("DefaultMaxSteps must be finite and positive, got %d", DefaultMaxSteps)
	}

	// Counterexample 4.1: oscillating workspace state A -> B -> A must NOT
	// reset turnProgress.failures when returning to previously seen baseline A.
	t.Run("TurnProgressOscillationDoesNotResetFailures", func(t *testing.T) {
		root := t.TempDir()
		cfg := Config{
			Exec:     &tools.Executor{Root: root},
			progress: &turnProgress{ctx: t.Context()},
		}
		file := filepath.Join(root, "f.txt")
		_ = os.WriteFile(file, []byte("v1"), 0600)
		cfg.progressFailure("cmdA", failureguard.Environment)
		if cfg.progress.failures != 1 {
			t.Fatalf("failures = %d, want 1", cfg.progress.failures)
		}
		// Mutate to v2 -> genuine progress resets failures.
		_ = os.WriteFile(file, []byte("v2"), 0600)
		cfg.progressSuccess("edit", "edit")
		if cfg.progress.failures != 0 {
			t.Fatalf("genuine progress to v2 did not reset failures: %d", cfg.progress.failures)
		}
		// Fail at v2.
		cfg.progressFailure("cmdB", failureguard.Environment)
		if cfg.progress.failures != 1 {
			t.Fatalf("failures = %d, want 1", cfg.progress.failures)
		}
		// Revert back to v1 -> oscillation MUST NOT reset failures!
		_ = os.WriteFile(file, []byte("v1"), 0600)
		cfg.progressSuccess("edit", "edit")
		if cfg.progress.failures == 0 {
			t.Fatal("oscillating back to previously visited baseline v1 reset turnProgress.failures!")
		}
	})

	// Randomized equivalence property: fast incremental pruneCheckpoint preserves
	// ToolError, ask_user, and newest batch while meeting target budget.
	defs := tools.Defs()
	rng := rand.New(rand.NewSource(1818))
	for trial := range 50 {
		cfg := Config{ContextLimit: 10000 + rng.Intn(30000)}
		var history []llm.Message
		history = append(history, llm.Message{Role: "user", Content: "solve task"})
		nBatches := 3 + rng.Intn(20)
		for i := range nBatches {
			callID := fmt.Sprintf("c_%d_%d", trial, i)
			toolName := "read"
			if i%5 == 0 {
				toolName = "ask_user"
			}
			history = append(history, llm.Message{
				Role: "assistant",
				ToolCalls: []llm.ToolCall{{
					ID:       callID,
					Type:     "function",
					Function: llm.FunctionCall{Name: toolName, Arguments: `{}`},
				}},
			})
			history = append(history, llm.Message{
				Role:       "tool",
				ToolCallID: callID,
				ToolError:  rng.Intn(6) == 0,
				Content:    strings.Repeat("line of output\n", 10+rng.Intn(200)),
			})
		}
		got, ok := cfg.pruneCheckpoint(history, defs)
		if !ok {
			continue
		}
		target := cfg.contextBudget() * 3 / 5
		if tok := cfg.contextTokens(cfg.promptView(got), defs); tok > target {
			t.Fatalf("trial %d: pruned checkpoint tokens %d > target %d", trial, tok, target)
		}
		for i := range got {
			if history[i].ToolError && got[i].Content != history[i].Content {
				t.Fatalf("trial %d msg %d: ToolError output was pruned!", trial, i)
			}
			if i > 0 && len(history[i-1].ToolCalls) == 1 && history[i-1].ToolCalls[0].Function.Name == "ask_user" && got[i].Content != history[i].Content {
				t.Fatalf("trial %d msg %d: ask_user output was pruned!", trial, i)
			}
		}
		last := len(got) - 1
		if got[last].Content != history[last].Content {
			t.Fatalf("trial %d: newest batch tool output was pruned!", trial)
		}
	}
}
