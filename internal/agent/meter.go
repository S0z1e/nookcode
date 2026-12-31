package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"sync/atomic"
	"time"

	"nook/internal/llm"
	"nook/internal/tools"
)

const notExecutedKind = "not_executed"

type sessionEffortState struct {
	value atomic.Pointer[string]
}

// SetSessionEffort changes the request-level effort override. The state is
// shared with delegated configs, and is read again for every LLM request.
func (c *Config) SetSessionEffort(effort string) {
	if c.sessionEffort == nil {
		c.sessionEffort = &sessionEffortState{}
	}
	if effort == "" {
		c.sessionEffort.value.Store(nil)
		return
	}
	c.sessionEffort.value.Store(&effort)
}

// SessionEffort returns the session override, or empty for the model default.
func (c *Config) SessionEffort() string {
	if c == nil || c.sessionEffort == nil {
		return ""
	}
	if effort := c.sessionEffort.value.Load(); effort != nil {
		return *effort
	}
	return ""
}

func (c *Config) addObservedUsage(dst *llm.Usage, u llm.Usage) {
	if dst == nil || !u.Valid() {
		return
	}
	if dst.CanAdd(u) {
		dst.Add(u)
	}
}

func (c *Config) noteStorageErr(err error) {
	if err == nil || c.persistErr != nil {
		return
	}
	c.persistErr = err
}

func (c *Config) notePersistErr(err error) {
	c.noteStorageErr(err)
}

func (c *Config) requestContext(ctx context.Context, operation string, attempt int, spent *llm.Usage) context.Context {
	if c.worker != nil {
		op := "Subtask " + operation
		ctx = llm.WithRequestStart(ctx, func(tr llm.RequestTrace) error {
			reply := c.worker.call(investigationRequest{Kind: "begin", ID: tr.ID, Operation: op, Attempt: attempt})
			if reply.StorageError != "" {
				c.noteStorageErr(fmt.Errorf("%s", reply.StorageError))
				return c.persistErr
			}
			return reply.err()
		})
		ctx = llm.WithRequestAbort(ctx, func(id string) {
			c.worker.call(investigationRequest{Kind: "undispatched", ID: id})
		})
	}
	// Compaction summaries force their own low effort via summaryCtx (including
	// tag-validation retries, which also pass operation "Compaction"); a session
	// effort override must not override their reasoning budget.
	if effort := c.SessionEffort(); effort != "" && operation != "Compaction" {
		ctx = llm.WithGenerationOverrides(ctx, 0, effort)
	}
	return llm.WithRequestObserver(ctx, func(tr llm.RequestTrace) {
		if tr.Usage != nil && tr.Usage.Valid() {
			c.addObservedUsage(spent, *tr.Usage)
		}
		if c.worker != nil {
			op := "Subtask " + operation
			reply := c.worker.call(investigationRequest{Kind: "usage", ID: tr.ID, Operation: op, Attempt: attempt, Trace: &tr})
			if reply.StorageError != "" {
				c.noteStorageErr(fmt.Errorf("%s", reply.StorageError))
			}
		}
		if c.TraceRequests {
			if c.Session != nil && c.worker == nil {
				if raw, err := json.Marshal(tr); err == nil {
					_ = c.Session.Audit(tools.AuditEntry{
						TS:       time.Now(),
						Kind:     "llm_request",
						Tool:     operation,
						Args:     string(raw),
						ExitCode: -1,
					})
				}
			}
			c.emit(Event{
				Kind:      EventLLMRequest,
				Operation: operation,
				Attempt:   attempt,
				Request:   &tr,
			})
		}
	})
}

func (c *Config) rejectSkippedTools(calls []llm.ToolCall, err error, startedInvocation ...string) []llm.Message {
	results := make([]llm.Message, 0, len(calls))
	for i, tc := range calls {
		obs := fmt.Sprintf("Not executed: %v", err)
		invocation := ""
		emitStart := true
		if i == 0 && len(startedInvocation) > 0 {
			invocation = startedInvocation[0]
			emitStart = false
		}
		results = c.appendToolError(results, tc, invocation, obs, err, emitStart)
	}
	return results
}
