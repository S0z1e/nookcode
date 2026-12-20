package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"

	"nook/internal/tools"
)

// Doom-loop guard, after Qwen Code 1.0 Preview
// (packages/core/src/core/doom-loop-guard.ts and
// tool-executor/streaming/repeated-tool-call.ts).
//
// The model asking for the exact same tool invocation over and over
// is a loop shape, not a permission question, so the guard is
// deliberately NOT routed through the approval system: there is no
// tool check to run and no mode that should skip it. It has its own
// seam (Config.ConfirmContinuation) which shares the UI the approval
// prompts use — the CLI reads a key, the RPC server sends a
// continuation_request event — while the decision path stays separate.
//
// Threshold: 5 consecutive identical calls, like Qwen's default.
// A call is identical when the tool name and the canonical form of
// its arguments match: a different file, a different command, a
// different error all break the streak, so productive repetition
// (polling, retrying with a new argument) is not flagged. A tool
// result that differs from the previous result for the same call
// also breaks the streak (Observe, below): the call is making
// progress, even if its arguments have not changed yet.
//
// On the Threshold-th identical call (default 5) the loop asks the
// user once / for the session / deny, and the user may supply updated
// arguments.
//
// In -p print mode (Headless is true and no prompt is available or
// DenyInsteadOfPrompt is set), the first trip records a denied
// tool-error observation and clears the streak so the model has one
// soft chance to change approach or summarize progress; a second trip
// in the same turn ends the turn with TerminalRepeatedToolCallDenied.
// Outside -p mode (Headless is false, including REPL, TUI, and RPC
// with --deny-instead-of-prompt, or programmatic runs with
// ConfirmContinuation nil), the first trip denies and ends the turn
// immediately with TerminalRepeatedToolCallDenied — it must never
// assume approval.
//
// When ConfirmContinuation times out (ErrApprovalTimedOut), the turn
// ends with TerminalContinuationTimedOut and preserves the timeout
// error rather than reporting a user denial.
//
// ErrRepeatedToolCallDenied is the Run error when the user denies
// (or nobody can be asked). It is a terminal reason, not a crash:
// the turn ends, the session stays usable.

const (
	// RepeatedToolCallThreshold is the consecutive identical calls
	// that trip the guard.
	RepeatedToolCallThreshold = 5
	// SessionAllowedKeyLimit caps the per-session allowlist, like
	// Qwen's 128.
	SessionAllowedKeyLimit = 128
	// SessionAllowedRepeatCap bounds how many extra identical calls an
	// AllowSession decision permits before re-checking, so a session
	// exemption cannot turn into an infinite loop.
	SessionAllowedRepeatCap = 20
)

// ErrRepeatedToolCallDenied is returned by Run when a repeated tool
// call is denied at the continuation prompt (or no prompt is
// available in a headless run).
var ErrRepeatedToolCallDenied = errors.New("repeated tool call denied")

// ContinuationRequest is what the guard asks the user to confirm.
type ContinuationRequest struct {
	// Context bounds the prompt; implementations must stop waiting when it ends.
	Context     context.Context `json:"-"`
	SubtaskID   string
	StepID      string
	ToolName    string
	RepeatCount int
	Threshold   int
	// InputPreview is the canonical arguments, capped for display.
	InputPreview string
}

// ContinuationOutcome is how the user answered: "once", "session"
// or "deny".
type ContinuationOutcome string

const (
	ContinuationOnce    ContinuationOutcome = "once"
	ContinuationSession ContinuationOutcome = "session"
	ContinuationDeny    ContinuationOutcome = "deny"
)

// ContinuationDecision is the answer to a ContinuationRequest.
// UpdatedArgs, when non-empty, replaces the repeated call's
// arguments (the user edited the input, as in Qwen's
// updatedInput). It must be a JSON object string.
type ContinuationDecision struct {
	Outcome     ContinuationOutcome
	UpdatedArgs string
}

// RepeatedToolCallDetection is the guard's report when a call trips
// it.
type RepeatedToolCallDetection struct {
	ToolName     string
	InputKey     string
	RepeatCount  int
	Threshold    int
	InputPreview string
}

// DoomLoopGuard tracks one streak of identical tool calls plus the
// per-session allowlist. It is not safe for concurrent use; the
// agent loop calls it from its single goroutine.
type DoomLoopGuard struct {
	threshold int
	lastKey   string
	count     int
	// lastObs is the observation of the most recent execution of
	// lastKey, used by Observe to tell progress from a loop.
	lastObs string
	hasObs  bool
	allowed map[string]int
	order   []string
}

func NewDoomLoopGuard(threshold int) *DoomLoopGuard {
	if threshold <= 0 {
		threshold = RepeatedToolCallThreshold
	}
	return &DoomLoopGuard{threshold: threshold, allowed: map[string]int{}}
}

// CanonicalToolKey is the identity of one tool invocation: the tool
// name plus the canonical (key-sorted) form of its arguments JSON.
// Non-JSON arguments fall back to the raw string, so they still get
// a stable key.
func CanonicalToolKey(toolName, argsJSON string) string {
	var v any
	if err := json.Unmarshal([]byte(argsJSON), &v); err != nil {
		return toolName + ":" + argsJSON
	}
	b, err := json.Marshal(v)
	if err != nil {
		return toolName + ":" + argsJSON
	}
	return toolName + ":" + string(b)
}

// Check records one requested call. It returns detected=true with a
// detection when the call is the threshold-th identical consecutive
// one; otherwise the call may run. A session-allowed key never
// trips, and clears the streak.
func (g *DoomLoopGuard) Check(toolName, argsJSON string) (detected bool, det *RepeatedToolCallDetection) {
	key := CanonicalToolKey(toolName, argsJSON)
	if rem, ok := g.allowed[key]; ok && rem > 0 {
		if rem == 1 {
			delete(g.allowed, key)
			g.order = slices.DeleteFunc(g.order, func(allowed string) bool { return allowed == key })
		} else {
			g.allowed[key] = rem - 1
		}
		g.clearStreak()
		return false, nil
	}
	count := 1
	if key == g.lastKey {
		count = g.count + 1
	}
	g.lastKey = key
	g.count = count
	// A new key invalidates the stored observation.
	if count == 1 {
		g.hasObs = false
		g.lastObs = ""
	}
	if count < g.threshold {
		return false, nil
	}
	preview := argsJSON
	if len(preview) > 500 {
		preview = preview[:497] + "..."
	}
	return true, &RepeatedToolCallDetection{
		ToolName: toolName, InputKey: key, RepeatCount: count,
		Threshold: g.threshold, InputPreview: preview,
	}
}

// AllowOnce lets this exact call run one more time, then the streak
// restarts from 1: it takes threshold-1 further repeats to trip
// again.
func (g *DoomLoopGuard) AllowOnce(key string) {
	g.lastKey = key
	g.count = 1
	g.hasObs = false
	g.lastObs = ""
}

// AllowSession adds key to the session allowlist with a bounded repeat
// budget (SessionAllowedRepeatCap) and clears the streak.
func (g *DoomLoopGuard) AllowSession(key string) {
	if _, ok := g.allowed[key]; !ok {
		g.order = append(g.order, key)
		for len(g.order) > SessionAllowedKeyLimit {
			delete(g.allowed, g.order[0])
			g.order = g.order[1:]
		}
	}
	g.allowed[key] = SessionAllowedRepeatCap
	g.clearStreak()
}

// Observe records a finished execution's observation. When the
// observation differs from the previous one for the same call, the
// call is making progress and the streak is cleared — this is
// Qwen's repeatNeutral, generalised: a polling call whose output
// changes is not a doom loop.
func (g *DoomLoopGuard) Observe(key, obs string) {
	if key != g.lastKey {
		return
	}
	if g.hasObs && obs != g.lastObs {
		g.clearStreak()
		return
	}
	g.lastObs = obs
	g.hasObs = true
}

func (g *DoomLoopGuard) clearStreak() {
	g.lastKey = ""
	g.count = 0
	g.hasObs = false
	g.lastObs = ""
}

// Threshold returns the guard's configured repetition threshold.
func (g *DoomLoopGuard) Threshold() int {
	return g.threshold
}

// RepeatedToolCallMessage is the observation / error text when a
// repeated call is denied.
func RepeatedToolCallMessage(toolName string, repeatCount int) string {
	return fmt.Sprintf("Repeated tool call detected: %s was requested %d times with identical input and the continuation was denied. Do not retry this tool call; explain what is stuck and propose a different approach.", toolName, repeatCount)
}

// ContinuationTimedOutMessage is the observation text when a
// continuation prompt times out.
func ContinuationTimedOutMessage(toolName string, repeatCount int) string {
	return fmt.Sprintf("Repeated tool call detected: %s was requested %d times with identical input and the continuation prompt timed out before a response arrived.", toolName, repeatCount)
}

// checkRepeatedCall runs the doom-loop guard for one requested
// call. It returns the arguments to execute (possibly the user's
// edited version), whether the call may run, the outcome source when
// not allowed, and any prompt error. A denied call must end the turn:
// the caller reports it with TerminalRepeatedToolCallDenied.
func (c *Config) checkRepeatedCall(ctx context.Context, toolName, argsJSON string) (string, bool, string, error) {
	guard := c.DoomLoop()
	detected, det := guard.Check(toolName, argsJSON)
	if !detected {
		return argsJSON, true, "", nil
	}
	if ctx.Err() != nil {
		return argsJSON, false, tools.AuditSourceCancelled, ctx.Err()
	}
	if c.ConfirmContinuation == nil || c.DenyInsteadOfPrompt {
		return argsJSON, false, tools.AuditSourcePolicy, nil
	}
	dec, err := c.ConfirmContinuation(ContinuationRequest{
		Context:  ctx,
		StepID:   c.stepID,
		ToolName: det.ToolName, RepeatCount: det.RepeatCount,
		Threshold: det.Threshold, InputPreview: det.InputPreview,
	})
	if err != nil {
		switch {
		case errors.Is(err, ErrApprovalTimedOut):
			return argsJSON, false, tools.AuditSourceTimeout, err
		case errors.Is(err, ErrApprovalDetached):
			return argsJSON, false, tools.AuditSourceDetached, err
		case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
			return argsJSON, false, tools.AuditSourceCancelled, err
		default:
			return argsJSON, false, tools.AuditSourceUser, err
		}
	}
	key := det.InputKey
	useArgs := argsJSON
	if dec.UpdatedArgs != "" {
		useArgs = c.verificationArguments(toolName, dec.UpdatedArgs)
		key = CanonicalToolKey(toolName, useArgs)
	}
	switch dec.Outcome {
	case ContinuationSession:
		guard.AllowSession(key)
		return useArgs, true, "", nil
	case ContinuationOnce:
		guard.AllowOnce(key)
		return useArgs, true, "", nil
	default:
		return argsJSON, false, tools.AuditSourceUser, nil
	}
}
