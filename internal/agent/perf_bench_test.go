package agent

import (
	"fmt"
	"strings"
	"testing"

	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

func BenchmarkPruneCheckpoint500(b *testing.B) {
	defs := tools.Defs()
	cfg := Config{ContextLimit: 120000}
	var history []llm.Message
	history = append(history, llm.Message{Role: "user", Content: "refactor the codebase"})
	payload := strings.Repeat("output line with data\n", 180)
	for i := range 250 {
		callID := fmt.Sprintf("call_%04d", i)
		history = append(history, llm.Message{
			Role: "assistant",
			ToolCalls: []llm.ToolCall{{
				ID:   callID,
				Type: "function",
				Function: llm.FunctionCall{
					Name:      "read",
					Arguments: `{"path":"README.md"}`,
				},
			}},
		})
		history = append(history, llm.Message{
			Role:       "tool",
			ToolCallID: callID,
			Content:    payload,
		})
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		out, ok := cfg.pruneCheckpoint(history, defs)
		if !ok || len(out) != len(history) {
			b.Fatalf("pruneCheckpoint: ok=%v len=%d", ok, len(out))
		}
	}
}

func BenchmarkPruneCheckpointSession200(b *testing.B) {
	b.Setenv("HOME", b.TempDir())
	b.Setenv("USERPROFILE", b.TempDir())
	root := b.TempDir()
	store, err := session.Open("bench-prune-sess", session.OpenOptions{Workspace: root})
	if err != nil {
		b.Fatal(err)
	}
	defer store.Close()
	defs := tools.Defs()
	cfg := Config{ContextLimit: 60000, Session: store, Exec: &tools.Executor{Root: root}}
	var history []llm.Message
	first := llm.Message{Role: "user", Kind: "task", Content: "refactor the codebase"}
	history = append(history, first)
	if err := store.Append(first); err != nil {
		b.Fatal(err)
	}
	payload := strings.Repeat("output line with data\n", 180)
	for i := range 100 {
		callID := fmt.Sprintf("call_%04d", i)
		a := llm.Message{
			Role: "assistant",
			ToolCalls: []llm.ToolCall{{
				ID:   callID,
				Type: "function",
				Function: llm.FunctionCall{
					Name:      "read",
					Arguments: `{"path":"README.md"}`,
				},
			}},
		}
		tr := llm.Message{
			Role:       "tool",
			ToolCallID: callID,
			Content:    payload,
		}
		history = append(history, a, tr)
		if err := store.Append(a); err != nil {
			b.Fatal(err)
		}
		if err := store.Append(tr); err != nil {
			b.Fatal(err)
		}
	}
	msgs := append([]llm.Message{{Role: "system", Content: "sys"}}, history...)
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		out, ok := cfg.pruneCheckpoint(msgs, defs)
		if !ok || len(out) != len(msgs) {
			b.Fatalf("pruneCheckpoint: ok=%v len=%d", ok, len(out))
		}
	}
}

func BenchmarkEstimatePromptTokens50Msgs(b *testing.B) {
	defs := tools.Defs()
	history := make([]llm.Message, 0, 50)
	history = append(history,
		llm.Message{Role: "system", Content: strings.Repeat("system instruction ", 40)},
		llm.Message{Role: "user", Kind: "task", Content: "implement feature"},
	)
	payload := strings.Repeat("code line output\n", 80)
	for i := range 24 {
		callID := fmt.Sprintf("call_%03d", i)
		history = append(history,
			llm.Message{
				Role: "assistant",
				ToolCalls: []llm.ToolCall{{
					ID:       callID,
					Type:     "function",
					Function: llm.FunctionCall{Name: "read", Arguments: `{"path":"main.go"}`},
				}},
			},
			llm.Message{Role: "tool", ToolCallID: callID, Content: payload},
		)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if n := estimatePromptTokens(history, defs); n <= 0 {
			b.Fatalf("unexpected token count %d", n)
		}
	}
}

func BenchmarkPromptView50Steps(b *testing.B) {
	cfg := Config{ContextLimit: 120000, Tools: tools.Defs()}
	payload := strings.Repeat("step output line with context\n", 140)
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		t := &taskRun{
			c: &cfg,
			msgs: []llm.Message{
				{Role: "system", Content: "system prompt"},
				{Role: "user", Kind: "task", Content: "run 50 steps"},
			},
		}
		for i := range 50 {
			callID := fmt.Sprintf("call_%03d", i)
			t.msgs = append(t.msgs,
				llm.Message{
					Role: "assistant",
					ToolCalls: []llm.ToolCall{{
						ID:       callID,
						Type:     "function",
						Function: llm.FunctionCall{Name: "read", Arguments: `{"path":"file.go"}`},
					}},
				},
				llm.Message{Role: "tool", ToolCallID: callID, Content: payload},
			)
			v1 := t.promptView()
			v2 := t.promptView()
			if len(v1) != len(v2) {
				b.Fatalf("view length mismatch: %d != %d", len(v1), len(v2))
			}
		}
	}
}

func BenchmarkJobResultMessage1MiB(b *testing.B) {
	job := &tools.Job{ID: "job-1", OutputFile: "/tmp/out.log"}
	chunk := "log line with utf8 中文字段 and invalid \xff byte\n"
	output := strings.Repeat(chunk, (1024*1024)/len(chunk)+1)
	res := tools.JobResult{Output: output, ExitCode: 0}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		msg, err := jobResultMessage(job, res)
		if err != nil || len(msg) == 0 {
			b.Fatalf("jobResultMessage: err=%v len=%d", err, len(msg))
		}
	}
}
