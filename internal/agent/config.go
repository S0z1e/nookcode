// Package agent runs the single loop: LLM -> tool calls -> observe -> repeat.
// Approval is a commitment/UX boundary, not a sandbox: with bash available,
// denying write/edit can be bypassed. Run on disposable copies or in a container.
package agent

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/subagents"
	"nook/internal/textutil"
	"nook/internal/tools"
	"nook/internal/verification"
)

const (
	// DefaultMaxSteps bounds agent steps per turn when Config.MaxSteps is 0 (omitted).
	DefaultMaxSteps = 50
	// MaxStopBlocks caps consecutive turn-end vetoes by stop hooks, after Claude
	// Code's Stop hook (8): after that many blocks the turn ends so a broken
	// check cannot trap the model forever.
	MaxStopBlocks = 8
	// DefaultMaxFailedFixAttempts bounds failed tool attempts without proven state
	// change or a successful rerun of a previously failing invocation when
	// Config.MaxFailedFixAttempts is 0 (omitted).
	DefaultMaxFailedFixAttempts = 3
)

// CompactBreakdown holds estimated token counts by category for a compaction
// snapshot, using the same byte/image estimator as estimatePromptTokens.
type CompactBreakdown struct {
	System     int `json:"system,omitempty"`
	Tools      int `json:"tools,omitempty"`
	Checkpoint int `json:"checkpoint,omitempty"`
	Summary    int `json:"summary,omitempty"`
	Retained   int `json:"retained,omitempty"`
	Other      int `json:"other,omitempty"`
}

// CompactStats summarizes the most recent compaction so CLI/RPC callers can
// distinguish LLM-free pruning from fork/flat summarization and report savings.
type CompactStats struct {
	Mode           string
	Reason         string // "auto" or "manual"
	BeforeMessages int
	Steps          int // ledger-able steps replaced
	AfterMessages  int
	BeforeTokens   int
	AfterTokens    int
	PrunedOutputs  int
	SummaryTokens  int
	DurationMS     int64
	SummaryText    string            // bounded rendered summary/ledger message (UTF-8 safe)
	SummaryTrunc   bool              // true when SummaryText was truncated
	BeforeParts    *CompactBreakdown // pre-compaction estimated token breakdown
	AfterParts     *CompactBreakdown // post-compaction estimated token breakdown
	RetainedCount  int               // number of retained verbatim messages
	Archive        string            // pre-compaction archive path, if written
}

type Config struct {
	worker         *investigationPeer
	selectedModel  bool // this child applied investigationModel
	activeSubtasks activeSubtasks
	worktrees      worktreeRegistry
	keptWorktrees  worktreeRegistry  // keep_worktree without a team task; removed with the session
	childMsgs      childMessageQueue // messages from running children, drained at step boundaries
	teamRuns       teamRuns
	background     *backgroundSubtasks
	providerRelays providerRelaySlots
	eventMu        sync.Mutex
	Client         *llm.Client
	sessionEffort  atomic.Pointer[string] // see SetSessionEffort
	// ProviderName is the Select key of the provider this client is using.
	// Empty means the top-level shorthand from startup: delegation keeps the
	// parent model and does not follow a provider added later. A non-empty
	// key is looked up again, so a later defaultProvider does not retarget it.
	// ConfigPath is an explicit config file; empty reloads the trust-filtered
	// global and project files at delegation time.
	ProviderName  string
	ConfigPath    string
	Exec          *tools.Executor
	Tools         []llm.ToolDef
	DeferredTools []llm.ToolDef
	// toolsMu guards Tools, DeferredTools, System and searchedDeferred.
	// Writers replace the slices wholesale (ReplaceToolRegistry /
	// SetEagerTools); readers snapshot the slice headers under the lock
	// and treat the definitions as immutable. searchedDeferred records
	// deferred tools whose schemas tool_search has returned in this
	// session; the tool_call gate requires membership. It is cleared by
	// ResetSessionState and whenever the registry is replaced
	// (ReloadPlugins), so a same-name tool with a changed schema must be
	// searched again.
	toolsMu          sync.Mutex
	searchedDeferred map[string]bool
	// registryGen increments whenever the searched set is cleared by a
	// registry replacement, session reset or MCP schema drift. A
	// tool_search captures it and only records searched names after
	// result hooks run, if the generation is unchanged.
	registryGen    uint64
	mcpToolNames   map[string]bool
	System         string
	modeMu         sync.RWMutex
	Mode           string   // see internal/approvalmode
	ToolMode       ToolMode // see toolmode.go (default when empty)
	ContextLimit   int
	CompactHistory func(context.Context, []llm.Message) (string, llm.Usage, error)
	OnCompact      func(history []llm.Message, usage llm.Usage, archive string)
	// MaxSteps bounds model steps per turn: 0 applies DefaultMaxSteps (50),
	// positive values set that cap, and negative values disable the cap (unlimited).
	MaxSteps int
	// EmptyReplyRetries bounds extra re-prompts for an empty non-refusal reply.
	// Nil defaults to 3; a pointer to 0 (or a negative value) disables them;
	// values above 5 clamp to 5.
	EmptyReplyRetries *int
	// EmptyReplyDelay overrides the pause before an empty-reply retry
	// (<=0 uses 500ms; capped at 30s).
	EmptyReplyDelay time.Duration
	// Sleep waits for d or until ctx is done and reports whether it completed.
	// Nil uses sleepCtx; tests inject a recorder to avoid real waits.
	Sleep func(ctx context.Context, d time.Duration) bool
	// MaxBackgroundSubtasks bounds concurrent background delegate slots.
	// 0 or negative uses the default (maxBackgroundSubtasks = 2).
	MaxBackgroundSubtasks int
	// SubtaskMaxSteps overrides per-profile delegate step caps; a zero field
	// keeps that profile's default. The parent's step cap still applies.
	SubtaskMaxSteps SubtaskSteps
	// SubtaskTimeout bounds each delegated child's active run time; zero or
	// negative uses the default (5 minutes).
	SubtaskTimeout time.Duration
	// SubagentTypes are the named delegate agent types (delegate agent=<name>).
	SubagentTypes []subagents.Type
	Session       *session.Store
	Verification  *verification.Policy
	verifier      *verificationRun
	// OnEvent receives every loop event; the caller renders them.
	// (There is no OnText: streamed text arrives as TextDelta events.)
	OnEvent func(Event)
	// ReceiveSteering delivers user follow-ups at model or tool boundaries.
	// When finishing is true and nothing is delivered, it closes intake.
	ReceiveSteering func(finishing bool, deliver func(string) bool)
	// HasPendingSteering reports whether a steering message is queued without
	// consuming it, allowing foreground delegate calls to promote to background.
	HasPendingSteering func() bool
	// relayedSteer is set by a child worker while delivering a message another
	// agent wrote, so it is not recorded as the user's intent.
	relayedSteer bool
	// TraceRequests emits content-free request diagnostics and audits each attempt.
	TraceRequests bool
	Ask           func(ApprovalRequest) (bool, error) // nil = use stdin prompt
	// ConfirmContinuation is the doom-loop guard's seam: it asks the
	// user whether a tool call repeated Threshold times may continue,
	// with "once" / "session" / "deny" (and optionally updated
	// arguments). It is deliberately separate from Ask: the question
	// is about the shape of the conversation, not whether a tool
	// may act, so no approval rule or mode may answer it. Nil means
	// nobody can be asked (headless): the guard denies.
	ConfirmContinuation func(req ContinuationRequest) (ContinuationDecision, error)
	// DoomLoopThreshold overrides RepeatedToolCallThreshold (0 = default).
	DoomLoopThreshold int
	// MaxLLMAttempts caps LLM calls per step, including retries of
	// transient failures (0 = default 4: the first attempt plus up
	// to 3 retries; 1 = no retry).
	MaxLLMAttempts int
	// MaxFailedFixAttempts bounds consecutive failed tool attempts
	// without proven state change or a successful rerun of a
	// previously failing invocation (0 = default 3).
	MaxFailedFixAttempts int
	// DrainTimeout bounds how long drainPending waits for still-
	// running background jobs when a turn would otherwise end
	// (0 = default 30s). After the bound the turn ends with the
	// jobs still running, and their output paths are reported so
	// the model can read partial output; a job already reported
	// still-running in an earlier turn is not waited on again.
	DrainTimeout time.Duration
	// AskQuestion is the structured-question seam for the ask_user
	// tool: it asks the user the request's questions and returns
	// their answers. Nil means nobody can be asked (headless): the
	// loop tells the model to proceed on its best judgement.
	AskQuestion func(req QuestionRequest) (QuestionAnswers, error)
	// DenyInsteadOfPrompt refuses any tool call that needs approval.
	DenyInsteadOfPrompt bool
	// Headless means there is no interactive approval prompt.
	Headless bool

	// LastPromptTokens is the prompt-token count of the most recent LLM
	// call in the last Run: the current context size, since history is
	// resent in full each time. Used for the compaction trigger.
	LastPromptTokens   int
	lastPromptEstimate int
	// LastTerminalReason is why the most recent Run ended, in the
	// structured form the RPC server reports as agent_settled.reason.
	LastTerminalReason TerminalReason
	LastTaskOutcome    TaskOutcome
	// LastCompactStats records telemetry for the most recent successful
	// compaction, populated just before OnCompact fires.
	LastCompactStats *CompactStats

	// doomLoop is the per-Config guard: its streak and session
	// allowlist outlive one turn, like Qwen's agent-context guard.
	doomLoop          *DoomLoopGuard
	stepID            string
	persistErr        error
	persistErrEmitted bool
	progress          *turnProgress
	sessionSync       *sessionSyncState
	lastSummaryMode   string
	compactThrash     compactThrashState
}

// ApprovalMode returns the current approval policy safely across goroutines.
func (c *Config) ApprovalMode() string {
	if c.worker != nil {
		return c.worker.call(investigationRequest{Kind: "approval_mode"}).Mode
	}
	c.modeMu.RLock()
	m := c.Mode
	c.modeMu.RUnlock()
	return m
}

// SetApprovalMode updates the approval policy safely across goroutines.
func (c *Config) SetApprovalMode(mode string) {
	c.modeMu.Lock()
	c.Mode = mode
	c.modeMu.Unlock()
}

// ActiveToolMode returns the loop's active tool policy safely across goroutines.
// Empty defaults to ToolModeDefault.
func (c *Config) ActiveToolMode() ToolMode {
	if c == nil {
		return ToolModeDefault
	}
	c.modeMu.RLock()
	m := c.ToolMode
	c.modeMu.RUnlock()
	if m == "" {
		return ToolModeDefault
	}
	return m
}

// SetToolMode updates the loop's active tool policy safely across goroutines
// without mutating Config.Tools on the wire.
func (c *Config) SetToolMode(mode ToolMode) {
	c.modeMu.Lock()
	c.ToolMode = mode
	c.modeMu.Unlock()
}

// DoomLoop returns the Config's guard, creating it on first use.
func (c *Config) DoomLoop() *DoomLoopGuard {
	if c.doomLoop == nil {
		c.doomLoop = NewDoomLoopGuard(c.DoomLoopThreshold)
	}
	return c.doomLoop
}

// EffectiveMaxSteps resolves MaxSteps into the active per-turn step limit.
// Zero (omitted) applies DefaultMaxSteps; negative values disable the cap.
func (c *Config) EffectiveMaxSteps() (limit int, limited bool) {
	if c == nil || c.MaxSteps == 0 {
		return DefaultMaxSteps, true
	}
	if c.MaxSteps < 0 {
		return 0, false
	}
	return c.MaxSteps, true
}

func (c *Config) effectiveEmptyReplyRetries() int {
	if c == nil || c.EmptyReplyRetries == nil {
		return 3
	}
	n := *c.EmptyReplyRetries
	if n < 0 {
		return 0
	}
	return min(n, 5)
}

func (c *Config) effectiveEmptyReplyDelay() time.Duration {
	if c != nil && c.EmptyReplyDelay > 0 {
		return min(c.EmptyReplyDelay, 30*time.Second)
	}
	return 500 * time.Millisecond
}

func (c *Config) sleep(ctx context.Context, d time.Duration) bool {
	if c != nil && c.Sleep != nil {
		return c.Sleep(ctx, d)
	}
	return sleepCtx(ctx, d)
}

func (c *Config) waitEmptyReplyRetry(ctx context.Context, attempt, maxRetries int) bool {
	if ctx.Err() != nil {
		return false
	}
	delay := c.effectiveEmptyReplyDelay()
	c.emit(Event{Kind: EventNotice, Text: fmt.Sprintf("Model returned an empty response; retrying (%d/%d) in %s.", attempt, maxRetries, delay)})
	return c.sleep(ctx, delay)
}

func (c *Config) emit(e Event) {
	e.StepID = c.stepID
	if e.Kind == EventDone || e.Kind == EventError {
		if c.background != nil {
			c.settleBackgroundSubtasks(nil)
			c.addObservedUsage(&e.Usage, c.background.usage)
		}
		if c.persistErr != nil {
			e.Kind, e.Err, e.TerminalReason, e.TaskOutcome = EventError, c.persistErr, TerminalError, OutcomeIncomplete
			c.LastTerminalReason = TerminalError
			c.persistErrEmitted = true
		}
	}
	if e.Kind == EventDone || e.Kind == EventError {
		if e.TaskOutcome == "" {
			e.TaskOutcome = TaskOutcomeForReason(e.TerminalReason)
		}
		c.LastTaskOutcome = e.TaskOutcome
	}
	if e.Kind == EventToolEnd || e.Kind == EventToolBackgroundDone {
		if e.ToolErr != nil && e.ToolStatus != tools.ResultDeferred {
			e.ToolStatus = tools.ResultError
		} else if e.ToolStatus == "" {
			e.ToolStatus = tools.ResultSuccess
		}
	}
	c.publishEvent(e)
}

// Child steps keep their original step IDs. Renderers receive one callback at
// a time, even when multiple provider streams finish together.
func (c *Config) publishEvent(e Event) {
	c.eventMu.Lock()
	defer c.eventMu.Unlock()
	if c.OnEvent != nil {
		c.OnEvent(e)
	}
}

// ResetPromptTokenState clears measured and estimated prompt token counters
// after history replacement (compaction, clear, rollback) or model switches.
func (c *Config) ResetPromptTokenState() {
	c.LastPromptTokens = 0
	c.lastPromptEstimate = 0
	c.sessionSync = nil
}

// ClearWorktrees drops in-memory references to team task worktrees without
// deleting their directories on disk so resumed sessions can still inspect or
// settle them. Worktrees kept by keep_worktree without a team task have no
// persisted owner and are removed.
func (c *Config) ClearWorktrees() {
	if c == nil {
		return
	}
	c.worktrees.clear()
	c.keptWorktrees.removeAll()
	c.childMsgs.drain()
}

// ResetCompactThrash clears the auto-compaction suspension guard without
// discarding measured prompt-token history (e.g., when the context window grows).
func (c *Config) ResetCompactThrash() {
	c.compactThrash = compactThrashState{}
}

// ResetSessionState clears guards and token accounting owned by one session.
func (c *Config) ResetSessionState() {
	c.toolsMu.Lock()
	c.searchedDeferred = nil
	c.registryGen++
	c.toolsMu.Unlock()
	c.doomLoop = nil
	c.worktrees.clear()
	c.keptWorktrees.removeAll()
	c.childMsgs.drain()
	c.ResetPromptTokenState()
	c.LastTerminalReason = ""
	c.LastTaskOutcome = ""
	c.LastCompactStats = nil
	c.verifier = nil
	c.sessionSync = nil
	c.lastSummaryMode = ""
	c.compactThrash = compactThrashState{}
	c.sessionEffort.Store(nil)
}

// storeAppend is the session write persist uses. Tests replace it to fail one record.
var storeAppend = func(s *session.Store, m llm.Message) error { return s.Append(m) }

// persist latches a storage failure. The loop stops before its next action;
// continuing without a durable tool-call record would make recovery unsafe.
func (c *Config) persist(m llm.Message) bool {
	if c.Session == nil || c.persistErr != nil {
		return false
	}
	if err := storeAppend(c.Session, m); err != nil {
		c.noteStorageErr(fmt.Errorf("save session: %w", err))
		return false
	}
	return true
}

func truncate(s string, n int) string {
	if len(s) > n {
		return textutil.Prefix(s, n) + "…"
	}
	return s
}

// appendToolError emits EventToolEnd, persists a not-executed tool error message,
// and appends it to msgs. When emitStart is true, EventToolStart is emitted first.
func (c *Config) appendToolError(msgs []llm.Message, tc llm.ToolCall, invID, obs string, toolErr error, emitStart bool) []llm.Message {
	if emitStart {
		c.emit(Event{Kind: EventToolStart, ToolName: tc.Function.Name, ToolArgs: tc.Function.Arguments, ToolCallID: tc.ID, InvocationID: invID})
	}
	c.emit(Event{Kind: EventToolEnd, ToolName: tc.Function.Name, ToolCallID: tc.ID, InvocationID: invID, ToolOutput: obs, ToolErr: toolErr})
	m := llm.Message{Role: "tool", Kind: notExecutedKind, Content: obs, ToolCallID: tc.ID, InvocationID: invID, ToolError: true}
	c.persist(m)
	return append(msgs, m)
}

func (c *Config) invalidArgs(msgs []llm.Message, tc llm.ToolCall, err error) []llm.Message {
	obs := fmt.Sprintf("Error: invalid %s arguments: %v", tc.Function.Name, err)
	return c.appendToolError(msgs, tc, "", obs, err, true)
}

func (c *Config) recordDeniedTool(msgs []llm.Message, tc llm.ToolCall, invID, outcomeSource, auditErr, obs string, toolErr error) []llm.Message {
	if c.Session != nil {
		_ = c.Session.Audit(tools.AuditEntry{
			ToolCallID:    tc.ID,
			InvocationID:  invID,
			TS:            time.Now(),
			Kind:          tools.AuditKindDenied,
			Tool:          tc.Function.Name,
			Args:          truncate(tc.Function.Arguments, 500),
			Decision:      tools.AuditDispositionDenied,
			Disposition:   tools.AuditDispositionDenied,
			OutcomeSource: outcomeSource,
			ExitCode:      -1,
			Error:         auditErr,
		})
	}
	return c.appendToolError(msgs, tc, invID, obs, toolErr, false)
}
