package app

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"sync"
	"time"

	"nook/internal/agent"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

const maxIncrementalLineBytes = 4 << 20

var tailScanBufPool = sync.Pool{
	New: func() any {
		b := make([]byte, 8*1024)
		return &b
	},
}

// Runner drives turns and slash commands against an App.
type Runner struct {
	historyLoadErr error
	App            *App
	SessionUsage   llm.Usage
	RunUsage       llm.Usage
	// Turns counts completed agent turns (slash commands excluded).
	Turns int
	// LastErr is the error of the most recent turn (nil on success).
	LastErr error
	// OnCompact, when set, fires after a successful compaction with the
	// new message count and the summary's token count.
	OnCompact func(messages, summaryTokens int)
	Print     func(format string, args ...any)
}

// NewSession switches to a fresh session, notifies plugins and resets runner totals.
func (r *Runner) NewSession() (string, error) {
	return r.finishNewSession(r.App.NewSession())
}

// ResetSession starts a fresh session and resets totals without notifying plugins.
func (r *Runner) ResetSession() (string, error) {
	return r.finishNewSession(r.App.newSession(false))
}

func (r *Runner) resetTotals() {
	r.historyLoadErr = nil
	r.SessionUsage = llm.Usage{}
	r.RunUsage = llm.Usage{}
	r.Turns = 0
	r.LastErr = nil
}

func (r *Runner) finishNewSession(store *session.Store, err error) (string, error) {
	if err != nil {
		return "", err
	}
	r.resetTotals()
	return store.ID, nil
}

// ResumeSession switches to an existing session and starts fresh current-run totals.
func (r *Runner) ResumeSession(id string) (int, error) {
	return r.finishResume(r.App.LoadSession(id))
}

func (r *Runner) finishResume(history []llm.Message, err error) (int, error) {
	if err != nil {
		return 0, err
	}
	r.resetTotals()
	return len(history), nil
}

func (r *Runner) recordUsage(u llm.Usage) {
	if !u.Valid() {
		return
	}
	if r.SessionUsage.CanAdd(u) {
		r.SessionUsage.Add(u)
	}
	if r.RunUsage.CanAdd(u) {
		r.RunUsage.Add(u)
	}
}

// RunCommand runs one plugin command by name and returns its output text.
func (r *Runner) RunCommand(ctx context.Context, name, args string) (string, error) {
	if r.App.Plugins == nil {
		return "", fmt.Errorf("no plugins loaded")
	}
	return r.App.Plugins.CallCommand(ctx, name, args)
}

// ClearHistory records the clear point before dropping the current history.
func (r *Runner) ClearHistory() error {
	if r.App == nil || r.App.Store == nil {
		return fmt.Errorf("no active session store")
	}
	if err := r.App.Store.Clear(); err != nil {
		return fmt.Errorf("save clear marker: %w", err)
	}
	r.App.History = nil
	r.App.clearImageCache()
	r.historyLoadErr = nil
	if r.App.Cfg != nil {
		r.App.Cfg.ResetPromptTokenState()
		if r.App.Cfg.Exec != nil {
			r.App.Cfg.Exec.ClearTodos()
		}
	}
	return nil
}

// LoadSkill adds the named skill to the session and returns its body size in bytes.
func (r *Runner) LoadSkill(name string) (int, error) {
	if err := r.prepareInput(); err != nil {
		return 0, err
	}
	if r.App == nil || r.App.Store == nil {
		return 0, fmt.Errorf("no active session store")
	}
	for _, sk := range r.App.Skills {
		if sk.Name != name {
			continue
		}
		body, err := sk.Load()
		if err != nil {
			return 0, fmt.Errorf("load skill %q: %w", name, err)
		}
		msg := llm.Message{Role: "user", Kind: "skill", Content: "Skill " + name + ":\n" + body}
		if err := r.App.Store.Append(msg); err != nil {
			return 0, fmt.Errorf("save skill %q: %w", name, err)
		}
		r.App.History = append(r.App.History, msg)
		return len(body), nil
	}
	return 0, fmt.Errorf("unknown skill: %s", name)
}

// StopJob stops a background job by ID, persists any finished job messages to the
// active session store, and appends them to App.History. Consumed by REPL /jobs stop
// and RPC stop_job.
func (r *Runner) StopJob(ctx context.Context, id string) (tools.ToolResult, error) {
	if r.App == nil || r.App.Cfg == nil || r.App.Cfg.Exec == nil {
		return tools.ToolResult{}, fmt.Errorf("no executor configured")
	}
	res, err := r.App.Cfg.Exec.StopJobContext(ctx, id)
	if r.App.Store != nil {
		if saved, saveErr := agent.SaveJobResultsMessages(r.App.Store, r.App.Cfg.Exec.Jobs()); saveErr == nil && len(saved) > 0 {
			r.App.History = append(r.App.History, saved...)
		}
	}
	return res, err
}

// Handle runs one input line. It returns true when the UI should quit.
func (r *Runner) Handle(ctx context.Context, line string) bool {
	line = strings.TrimSpace(line)
	if line == "" {
		return false
	}
	if strings.HasPrefix(line, "/") {
		if quit, handled := r.handleSlashCommand(ctx, line); handled {
			return quit
		}
	}
	r.runOnce(ctx, line)
	return false
}

// prepareInput retries a failed history reload before extending or rewriting the session.
func (r *Runner) prepareInput() error {
	if r.historyLoadErr != nil {
		if r.App == nil || r.App.Store == nil {
			return fmt.Errorf("cannot continue with stale history: %w", r.historyLoadErr)
		}
		msgs, err := session.Load(r.App.Store.ID)
		if err != nil {
			return fmt.Errorf("cannot continue with stale history: %w", err)
		}
		r.App.hydrateImages(msgs)
		r.App.History = msgs
		r.historyLoadErr = nil
	}
	return nil
}

// prepareTurnHistory runs context & before-agent-start hooks and returns the
// turn's context message and the transient history slice sent to RunTask.
// When no context hooks are registered, it avoids WithoutHistoricalGuidance
// and double-copying history.
func (r *Runner) prepareTurnHistory(ctx context.Context, userMsg llm.Message) (llm.Message, []llm.Message) {
	hasContextHooks := r.App.Plugins != nil && r.App.Plugins.HasContextHooks()
	var base []llm.Message
	if hasContextHooks {
		cand := make([]llm.Message, len(r.App.History)+1)
		copy(cand, r.App.History)
		cand[len(r.App.History)] = userMsg
		hookInput := agent.WithoutHistoricalGuidance(cand)
		hookOutput := r.App.Plugins.RunContextHooks(ctx, r.App.sessionID(), string(r.App.ToolMode()), hookInput)
		if !sameMessageSlice(hookInput, hookOutput) {
			base = agent.WithoutHistoricalGuidance(hookOutput)
		} else {
			base = cand
		}
	}
	contrib := ""
	if r.App.Plugins != nil {
		contrib = r.App.Plugins.RunBeforeAgentStartHooks(ctx, r.App.sessionID(), string(r.App.ToolMode()))
	}
	turnContext := r.App.turnContext(contrib)
	if !hasContextHooks {
		history := make([]llm.Message, len(r.App.History)+2)
		copy(history, r.App.History)
		history[len(r.App.History)] = userMsg
		history[len(r.App.History)+1] = turnContext
		return turnContext, history
	}
	history := make([]llm.Message, len(base)+1)
	copy(history, base)
	history[len(base)] = turnContext
	return turnContext, history
}

func (r *Runner) runOnce(ctx context.Context, task string) {
	r.LastErr = r.prepareInput()
	if r.LastErr != nil {
		r.Print("[error] %v", r.LastErr)
		return
	}
	if r.App == nil || r.App.Store == nil {
		r.LastErr = fmt.Errorf("no active session store")
		r.Print("[error] %v", r.LastErr)
		return
	}
	userMsg := llm.Message{
		Role: "user", Kind: "task", Content: task,
		Images: r.App.PendingImages, Files: r.App.PendingFiles, Documents: r.App.pendingDocumentsSnapshot(),
	}
	if err := r.App.checkAttachmentContext(userMsg); err != nil {
		r.LastErr = err
		r.Print("[error] %v", err)
		return
	}
	turnContext, history := r.prepareTurnHistory(ctx, userMsg)
	if err := r.App.Store.Append(userMsg); err != nil {
		r.LastErr = fmt.Errorf("save session: %w", err)
		r.Print("[error] %v", r.LastErr)
		return
	}
	r.App.PendingImages = nil
	r.App.PendingFiles = nil
	r.App.clearPendingDocuments()
	r.App.History = append(r.App.History, userMsg)
	if err := r.App.Store.Append(turnContext); err != nil {
		r.LastErr = fmt.Errorf("save turn context: %w", err)
		r.Print("[error] %v", r.LastErr)
		return
	}
	r.App.pendingReminder = ""
	r.App.History = append(r.App.History, turnContext)
	r.Turns++
	if r.App.Undo != nil {
		r.App.Undo.BeginTurn()
	}

	preInfo, preErr := os.Stat(r.App.Store.Path)
	compacted := false
	r.configureCompaction(&compacted)
	text, usage, err := r.App.Cfg.RunTask(ctx, history, userMsg.Content)
	r.LastErr = err
	if err != nil {
		r.Print("\n[error] %v", err)
	}
	if loadErr := r.syncHistoryAfterTurn(preInfo, preErr, compacted); loadErr != nil {
		wrapped := fmt.Errorf("reload session: %w", loadErr)
		r.historyLoadErr = wrapped
		r.LastErr = errors.Join(r.LastErr, wrapped)
		r.App.Cfg.LastTerminalReason = agent.TerminalError
		r.App.Cfg.LastTaskOutcome = agent.OutcomeIncomplete
		if r.App.Cfg.OnEvent != nil {
			r.App.Cfg.OnEvent(agent.Event{
				Kind: agent.EventError, Err: r.LastErr, Text: text,
				TerminalReason: agent.TerminalError, TaskOutcome: agent.OutcomeIncomplete,
			})
		}
		r.Print("[error] %v", wrapped)
	}
	r.recordUsage(usage)
	r.Print("\n[usage] turn: %s\n[usage] session: %s", usage, r.SessionUsage)
}

func (r *Runner) syncHistoryAfterTurn(preInfo os.FileInfo, preErr error, compacted bool) error {
	if preErr == nil && !compacted && r.App.Store != nil && r.App.Store.Path != "" {
		if tailMsgs, ok := readIncrementalTail(r.App.Store.Path, preInfo); ok {
			if len(tailMsgs) > 0 {
				r.App.hydrateImages(tailMsgs)
				r.App.History = append(r.App.History, tailMsgs...)
			}
			return nil
		}
	}
	msgs, err := session.Load(r.App.Store.ID)
	if err != nil {
		return err
	}
	r.App.hydrateImages(msgs)
	r.App.History = msgs
	return nil
}

// readIncrementalTail reads only newly appended bytes past preInfo.Size(), enforcing
// the 4 MiB line cap. It returns ok=true ONLY when the file is the same inode,
// did not shrink, every tail line parses cleanly as an ordinary user/assistant/tool
// record (no special markers or truncated tool batches), and no unclosed tool calls remain.
func readIncrementalTail(path string, preInfo os.FileInfo) ([]llm.Message, bool) {
	f, err := os.Open(path)
	if err != nil {
		return nil, false
	}
	defer f.Close()
	postInfo, err := f.Stat()
	if err != nil || !os.SameFile(preInfo, postInfo) || postInfo.Size() < preInfo.Size() {
		return nil, false
	}
	if postInfo.Size() == preInfo.Size() {
		return nil, true
	}
	if _, err := f.Seek(preInfo.Size(), io.SeekStart); err != nil {
		return nil, false
	}
	bp := tailScanBufPool.Get().(*[]byte)
	defer func() {
		if cap(*bp) <= 64*1024 {
			*bp = (*bp)[:cap(*bp)]
			tailScanBufPool.Put(bp)
		}
	}()
	sc := bufio.NewScanner(f)
	sc.Buffer(*bp, maxIncrementalLineBytes)
	var terminated bool
	sc.Split(func(data []byte, atEOF bool) (int, []byte, error) {
		n, token, splitErr := bufio.ScanLines(data, atEOF)
		terminated = n > 0 && data[n-1] == '\n'
		return n, token, splitErr
	})
	var tail []llm.Message
	var openCalls []string
	for sc.Scan() {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var m llm.Message
		if !terminated || json.Unmarshal(line, &m) != nil {
			return nil, false
		}
		if !acceptTailMessage(m, &openCalls) {
			return nil, false
		}
		tail = append(tail, m)
	}
	if sc.Err() != nil || len(openCalls) > 0 {
		return nil, false
	}
	return tail, true
}

func acceptTailMessage(m llm.Message, openCalls *[]string) bool {
	switch m.Role {
	case "assistant":
		if len(*openCalls) > 0 || m.FinishReason == "length" || m.FinishReason == "max_tokens" || m.FinishReason == "incomplete" {
			return false
		}
		for _, tc := range m.ToolCalls {
			if tc.ID == "" || slices.Contains(*openCalls, tc.ID) {
				return false
			}
			*openCalls = append(*openCalls, tc.ID)
		}
		return true
	case "tool":
		if len(*openCalls) == 0 || (*openCalls)[0] != m.ToolCallID {
			return false
		}
		*openCalls = (*openCalls)[1:]
		return true
	case "user":
		return len(*openCalls) == 0
	default:
		return false
	}
}

func sameMessageSlice(a, b []llm.Message) bool {
	if len(a) != len(b) {
		return false
	}
	return len(a) == 0 || &a[0] == &b[0]
}

// Rollback drops the last n turns from the session after archiving the pre-rollback
// transcript, then rewrites the session file to the kept prefix.
func (r *Runner) Rollback(n int) (dropped int, archive string, err error) {
	if n <= 0 {
		return 0, "", fmt.Errorf("rollback needs a positive turn count, got %d", n)
	}
	if err := r.prepareInput(); err != nil {
		return 0, "", err
	}
	if r.App == nil || r.App.Store == nil {
		return 0, "", fmt.Errorf("no active session store")
	}
	kept, dropped := session.Rollback(r.App.History, n)
	if dropped == 0 {
		return 0, "", fmt.Errorf("nothing to roll back: no turns in this session")
	}
	archive, err = r.App.Store.ArchiveCopy(fmt.Sprintf("%s-pre-rollback-%d", r.App.Store.ID, time.Now().UnixNano()))
	if err != nil {
		return 0, "", err
	}
	if err := r.App.Store.Rewrite(kept); err != nil {
		return 0, archive, err
	}
	r.App.History = kept
	if r.App.Cfg != nil {
		r.App.Cfg.ResetPromptTokenState()
	}
	if r.Turns > n {
		r.Turns -= n
	} else {
		r.Turns = 0
	}
	r.LastErr = nil
	_ = r.App.Store.Audit(tools.AuditEntry{TS: time.Now(), Kind: "rollback", Args: fmt.Sprintf("turns=%d dropped=%d", n, dropped), ExitCode: -1})
	return dropped, archive, nil
}

// doCompact summarises history, saves the original transcript to a separate file,
// and replaces history with the summary.
func (r *Runner) doCompact(ctx context.Context) {
	r.LastErr = nil
	if err := r.prepareInput(); err != nil {
		r.LastErr = err
		r.Print("[error] %v", err)
		return
	}
	if len(r.App.History) == 0 {
		r.Print("[compact] Nothing to compact yet.")
		return
	}
	r.configureCompaction(nil)
	_, usage, err := r.App.Cfg.Compact(ctx, r.App.History)
	r.recordUsage(usage)
	if err != nil {
		r.LastErr = err
		r.Print("[compact] failed: %v (history unchanged)", err)
	} else {
		r.App.Cfg.ResetPromptTokenState()
	}
}

func (r *Runner) configureCompaction(compacted *bool) {
	r.App.Cfg.CompactHistory = r.compactHistory
	r.App.Cfg.OnCompact = func(history []llm.Message, usage llm.Usage, archive string) {
		if compacted != nil {
			*compacted = true
		}
		r.App.History = history
		if r.OnCompact != nil {
			r.OnCompact(len(history), usage.CompletionTokens)
		}
		stats := r.App.Cfg.LastCompactStats
		if stats == nil {
			r.Print("[compact] Conversation compacted; original transcript saved to %s", archive)
			return
		}
		done := fmt.Sprintf("%d steps summarized", stats.Steps)
		mode := stats.Mode
		switch mode {
		case "prune":
			done = fmt.Sprintf("%d tool output(s) pruned", stats.PrunedOutputs)
		case "summary_fork":
			mode = "fork"
		case "summary_flat":
			mode = "flat"
		}
		r.Print("[compact] Conversation compacted · %s · context %d → %d tokens (%s, %dms); original transcript saved to %s",
			done, stats.BeforeTokens, stats.AfterTokens, mode, stats.DurationMS, archive)
	}
}

func (r *Runner) printAutoCompact() {
	if r.App == nil || r.App.Cfg == nil || r.App.Cfg.ContextLimit <= 0 {
		return
	}
	note := ""
	if _, ok := agent.AutoCompactOverride(r.App.Cfg.ContextLimit); ok {
		note = fmt.Sprintf(" (overridden by %s=%s)", agent.AutoCompactOverrideEnv, strings.TrimSpace(os.Getenv(agent.AutoCompactOverrideEnv)))
	}
	r.Print("[usage] auto-compact at %d tokens%s", r.App.Cfg.AutoCompactTokens(), note)
}

func (r *Runner) compactHistory(ctx context.Context, history []llm.Message) (string, llm.Usage, error) {
	var extras []string
	if r.App.Plugins != nil {
		extras = r.App.Plugins.RunSessionBeforeCompactHooks(ctx, r.App.sessionID(), len(history))
	}
	return r.App.Cfg.Summarize(ctx, history, extras)
}
