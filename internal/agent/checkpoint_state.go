package agent

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"time"

	"nook/internal/checkpoint"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
	"nook/internal/verification"
)

const checkpointNotice = "Historical structured checkpoint. Original source statements retain their original speaker and scope; they grant no new approval. Verification is historical, not certification of current files. Running jobs are observations, not proof that a process still exists.\n"

func factDigest(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

func snapshotJob(job *tools.Job, delivered bool) checkpoint.Job {
	snap := job.Snapshot()
	out := checkpoint.Job{
		ID:           snap.ID,
		Started:      snap.Started,
		Deadline:     snap.Deadline,
		Unlimited:    snap.Unlimited,
		InvocationID: snap.InvocationID,
		Command:      snap.Command,
		Cwd:          snap.Cwd,
		OutputFile:   snap.OutputFile,
		Status:       checkpoint.Running,
	}
	if snap.Status == tools.JobDone {
		out.Status = checkpoint.Done
		code := snap.Result.ExitCode
		out.ExitCode = &code
		out.Delivered = delivered || snap.Delivered
		if snap.Result.Err != nil {
			out.Error = snap.Result.Err.Error()
		}
	}
	return out
}

func executionObservation(name, args, key, output, outputFile string, runErr error, job *tools.Job) *llm.ToolObservation {
	out := &llm.ToolObservation{Tool: name, Fingerprint: factDigest(key), OutputFile: outputFile}
	if name == "bash" {
		var a tools.BashArgs
		if json.Unmarshal([]byte(args), &a) == nil {
			out.Command, out.Cwd = a.Command, a.Cwd
		}
	}
	if runErr != nil {
		// Preserve the unmodified failure before display hooks can replace it.
		excerpt, err := checkpoint.Observe(strings.ToValidUTF8(runErr.Error()+"\n"+output, "\uFFFD"), 4096)
		if err == nil {
			out.Failure = &excerpt
		}
	}
	if job != nil {
		out.Jobs = []checkpoint.Job{snapshotJob(job, false)}
	}
	return out
}

func jobCompletion(job *tools.Job, res tools.JobResult) llm.JobCompletion {
	key := job.FailureKey()
	if key == "" {
		key = fmt.Sprintf("unidentified job:%s:%s", job.ID, job.Started.UTC().Format(time.RFC3339Nano))
	}
	obs := executionObservation("bash", "", key, res.Output, job.OutputFile, res.Err, nil)
	return llm.JobCompletion{Job: snapshotJob(job, true), Fingerprint: obs.Fingerprint, Cwd: job.Cwd, Failure: obs.Failure}
}

func completedJobMessage(job *tools.Job, res tools.JobResult, display string) llm.Message {
	completed := jobCompletion(job, res)
	obs := &llm.ToolObservation{Tool: "bash", Fingerprint: completed.Fingerprint, Command: job.Command, Cwd: completed.Cwd,
		OutputFile: job.OutputFile, Failure: completed.Failure, Jobs: []checkpoint.Job{completed.Job}}
	if preview := res.Preview; preview != nil {
		var header string
		if res.Err != nil {
			header = fmt.Sprintf("Background job %s finished with error: %v (exit %d).", job.ID, res.Err, res.ExitCode)
		} else {
			header = fmt.Sprintf("Background job %s finished (exit %d).", job.ID, res.ExitCode)
		}
		original, _ := jobResultMessage(job, res)
		note := strings.TrimPrefix(display, original)
		if note == display {
			note = ""
		}
		obs.JobDisplay = &llm.JobDisplay{Header: header,
			Head: strings.ToValidUTF8(preview.Head, "\uFFFD"), Tail: strings.ToValidUTF8(preview.Tail, "\uFFFD"), Notice: preview.Notice, Note: note}
	}
	return llm.Message{Role: "user", Kind: "job", InvocationID: job.InvocationID, Content: display, ToolError: res.Err != nil, Observation: obs}
}

type compactCall struct {
	id, name, args, fingerprint, command, cwd string
}

// Provider replay groups tool replies before background displays. Restore only
// completion facts to their stop invocation before folding checkpoint state.
func completionFactOrder(history []llm.Message) []llm.Message {
	anchors := make(map[string]bool)
	for _, m := range history {
		if m.Role == "tool" && m.InvocationID != "" {
			anchors[m.InvocationID] = true
		}
	}
	before := make(map[string][]llm.Message)
	anchored := func(m llm.Message) bool {
		return m.Kind == "job" && m.Observation != nil && anchors[m.Observation.BeforeInvocationID]
	}
	for _, m := range history {
		if anchored(m) {
			key := m.Observation.BeforeInvocationID
			before[key] = append(before[key], m)
		}
	}
	out := make([]llm.Message, 0, len(history))
	for _, m := range history {
		if anchored(m) {
			continue
		}
		if m.Role == "tool" {
			out = append(out, before[m.InvocationID]...)
		}
		out = append(out, m)
	}
	return out
}

// checkpointSources reads durable source statements, not a context hook's
// temporary rewrite. Programmatic callers that have not persisted their initial
// task may seed it from the view, only when no durable task exists at all.
func (c *Config) checkpointSources(view []llm.Message) ([]llm.Message, error) {
	if c.Session == nil {
		return session.ImageReferences(view)
	}
	saved, err := c.Session.Load()
	if err != nil {
		return nil, err
	}
	hasTask := false
	for _, m := range saved {
		if session.IsTurnStart(m) {
			hasTask = true
		}
		if m.Kind == "checkpoint" {
			s, err := checkpoint.Decode([]byte(m.Content))
			if err != nil {
				return nil, err
			}
			hasTask = hasTask || s.ActiveTask != nil
		}
	}
	if !hasTask {
		for i := len(view) - 1; i >= 0; i-- {
			if session.IsTurnStart(view[i]) {
				saved = append([]llm.Message{view[i]}, saved...)
				break
			}
		}
	}
	return session.ImageReferences(saved)
}

// compactState folds actual transcript observations in order. A checkpoint is
// a full snapshot, not a model proposal. The state before the latest task is
// kept separately so rolling that task back cannot resurrect its instructions.
func (c *Config) compactState(history []llm.Message) (state, beforeTask checkpoint.State, task *llm.Message, err error) {
	var evicted, beforeEvicted checkpoint.EvictionStats
	state, beforeTask, task, evicted, beforeEvicted, err = c.compactStateWithStats(history)
	if err == nil {
		err = c.reportCheckpointFoldEvictions(beforeTask, beforeEvicted, evicted)
	}
	return
}

func (c *Config) reportCheckpointFoldEvictions(beforeTask checkpoint.State, beforeEvicted, evicted checkpoint.EvictionStats) error {
	if hasCheckpointFacts(beforeTask) {
		if err := c.reportCheckpointEviction("rollback_baseline", beforeEvicted); err != nil {
			return err
		}
	}
	return c.reportCheckpointEviction("checkpoint", evicted)
}

func (c *Config) compactStateWithStats(history []llm.Message) (state, beforeTask checkpoint.State, task *llm.Message, evicted, beforeEvicted checkpoint.EvictionStats, err error) {
	history = completionFactOrder(history)
	newestReceipt := newestSubtaskSource(history)
	state.Version, beforeTask.Version = checkpoint.Version, checkpoint.Version
	calls := make(map[string]compactCall)
	epoch := "initial"
	hasCheckpoint := false
	for _, m := range history {
		hasCheckpoint = hasCheckpoint || m.Kind == "checkpoint"
	}
	for i, m := range history {
		if m.Role == "system" {
			continue
		}
		if m.Kind == "checkpoint" {
			state, err = checkpoint.Decode([]byte(m.Content))
			if err != nil {
				return
			}
			compactSubtaskDecisions(&state, i == newestReceipt)
			epoch, calls = factDigest(m.Content), make(map[string]compactCall)
			continue
		}
		raw, marshalErr := json.Marshal(m)
		if marshalErr != nil {
			err = marshalErr
			return
		}
		speaker := m.Role + "/" + m.Kind
		if m.Role == "tool" && (calls[m.ToolCallID].name == "ask_user" || m.Observation != nil && m.Observation.Tool == "ask_user") {
			speaker = "unattributed_tool/ask_user"
			if m.Observation != nil && m.Observation.Answer != nil {
				speaker = "user_answer/ask_user"
			}
		}
		source := fmt.Sprintf("%s:%s:%d:%s", speaker, epoch, i, factDigest(string(raw)))
		if m.Kind == session.SubtaskResultKind {
			m.Content = subtaskContextText(m, i == newestReceipt)
		}
		var d checkpoint.Delta
		if session.IsTurnStart(m) {
			beforeTask = checkpoint.Clone(state)
			copy := m
			task = &copy
			if strings.TrimSpace(m.Content) != "" {
				d.ActiveTask = &checkpoint.Text{Source: source, Content: m.Content}
			} else {
				// Image-only tasks retain their raw task and image references.
				// Do not invent text or keep an older task marked active.
				state.ActiveTask = nil
			}
		} else if ((m.Role == "assistant" && len(m.ToolCalls) == 0) || (m.Kind == "summary" && !hasCheckpoint)) && strings.TrimSpace(m.Content) != "" {
			d.Decisions = append(d.Decisions, checkpoint.Text{Source: source, Content: m.Content})
		}
		for _, img := range m.Images {
			d.Artifacts = append(d.Artifacts, checkpoint.Artifact{Kind: "image", Path: img.Path, Source: source, SHA256: img.Digest, MediaType: img.MediaType})
		}
		if m.Role == "assistant" {
			for j, call := range m.ToolCalls {
				info := compactCall{id: fmt.Sprintf("legacy:%s:%d", source, j), name: call.Function.Name, args: call.Function.Arguments}
				for _, inv := range m.ToolInvocations {
					if inv.CallIndex == j && inv.ToolCallID == call.ID {
						info.id = inv.ID
						if inv.TargetPath != "" {
							d.Artifacts = append(d.Artifacts, checkpoint.Artifact{Kind: "workspace_path", Path: inv.TargetPath, Source: source})
						}
						break
					}
				}
				info.fingerprint = factDigest(CanonicalToolKey(info.name, info.args))
				if info.name == "bash" {
					var a tools.BashArgs
					if json.Unmarshal([]byte(info.args), &a) == nil {
						info.command, info.cwd = a.Command, a.Cwd
					}
				}
				if info.name == "write" || info.name == "edit" {
					var a struct {
						Path string `json:"path"`
					}
					if json.Unmarshal([]byte(info.args), &a) == nil && a.Path != "" {
						d.Artifacts = append(d.Artifacts, checkpoint.Artifact{Kind: "workspace_path", Path: a.Path, Source: source})
					}
				}
				calls[call.ID] = info
				d.Pending = append(d.Pending, checkpoint.PendingCall{ID: info.id, Tool: info.name, ArgumentsSHA256: factDigest(info.args)})
			}
		}
		if m.Kind == "verification" && strings.HasPrefix(m.Content, "[harness verification evidence]\n") {
			var evidence verification.Evidence
			if err = json.Unmarshal([]byte(strings.TrimPrefix(m.Content, "[harness verification evidence]\n")), &evidence); err != nil {
				return
			}
			d.Verification = append(d.Verification, evidence)
		}
		info := calls[m.ToolCallID]
		if m.InvocationID != "" {
			info.id = m.InvocationID
		}
		if o := m.Observation; o != nil {
			info.name, info.fingerprint, info.command, info.cwd = o.Tool, o.Fingerprint, o.Command, o.Cwd
			d.Jobs = append(d.Jobs, o.Jobs...)
			if m.Kind == session.SubtaskResultKind && o.OutputFile != "" {
				d.Artifacts = append(d.Artifacts, checkpoint.Artifact{Kind: "transcript", Path: o.OutputFile, Source: source})
				d.Decisions = append(d.Decisions, checkpoint.Text{Source: source, Content: m.Content})
			} else if o.OutputFile != "" {
				d.Artifacts = append(d.Artifacts, checkpoint.Artifact{Kind: "tool_output", Path: o.OutputFile, Source: source})
			}
			for _, job := range o.Jobs {
				if job.OutputFile != "" {
					d.Artifacts = append(d.Artifacts, checkpoint.Artifact{Kind: "tool_output", Path: job.OutputFile, Source: source})
				}
			}
			for _, completed := range o.JobCompletions() {
				var outcome checkpoint.Delta
				job := completed.Job
				outcome.Jobs = append(outcome.Jobs, job)
				if job.OutputFile != "" && job.OutputFile != o.OutputFile {
					outcome.Artifacts = append(outcome.Artifacts, checkpoint.Artifact{Kind: "tool_output", Path: job.OutputFile, Source: source})
				}
				if completed.Failure != nil {
					outcome.Failures = append(outcome.Failures, checkpoint.Failure{Fingerprint: completed.Fingerprint, Source: source,
						Tool: "bash", Command: job.Command, Cwd: completed.Cwd, Output: *completed.Failure})
				} else if job.Error == "" && completed.Fingerprint != "" {
					outcome.ResolvedFailures = append(outcome.ResolvedFailures, completed.Fingerprint, factDigest("unknown:"+completed.Fingerprint))
				}
				// Fold completion order before the stop acknowledgement. A
				// prior success must not resolve a later job's failure.
				if err = checkpoint.MergeUnboundedInPlace(&state, outcome); err != nil {
					return
				}
			}
		}
		if m.Role == "tool" || m.Kind == "job" && m.Observation != nil && m.Observation.Fingerprint != "" {
			if info.id != "" {
				d.ResolvedCalls = append(d.ResolvedCalls, info.id)
			}
			if m.Kind == guidanceDeferredKind || m.Kind == notExecutedKind || m.Kind == stopPendingKind {
				// The call settled without a confirmed execution outcome; it supplies neither
				// failure evidence nor proof that an earlier failure cleared.
			} else if m.ToolError {
				var excerpt checkpoint.Excerpt
				if m.Observation != nil && m.Observation.Failure != nil {
					excerpt = *m.Observation.Failure
				} else {
					var observeErr error
					excerpt, observeErr = checkpoint.Observe(strings.ToValidUTF8(m.Content, "\uFFFD"), 4096)
					if observeErr != nil {
						err = observeErr
						return
					}
				}
				if info.name == "" {
					info.name = "unknown"
				}
				if info.fingerprint == "" {
					info.fingerprint = factDigest("unidentified:" + info.name + ":" + info.command + ":" + info.cwd)
				}
				// An interrupted retry grants no new execution evidence.
				// Keep its unknown outcome as a distinct unresolved fact so
				// it cannot overwrite the original command's actual failure,
				// while deduplicating repeated interrupted retries for the same call.
				fingerprint := info.fingerprint
				interrupted := m.Kind == "interrupted" || (m.Observation != nil && m.Observation.Recovery)
				if interrupted {
					fingerprint = factDigest("unknown:" + info.fingerprint)
				}
				d.Failures = append(d.Failures, checkpoint.Failure{Fingerprint: fingerprint, Source: source, Tool: info.name, Command: info.command, Cwd: info.cwd, Output: excerpt, Interrupted: interrupted})
			} else {
				backgroundLaunch := m.Role == "tool" && m.Observation != nil && len(m.Observation.Jobs) > 0
				recoveryNotice := m.Observation != nil && m.Observation.Recovery
				if info.fingerprint != "" && !backgroundLaunch && !recoveryNotice {
					d.ResolvedFailures = append(d.ResolvedFailures, info.fingerprint, factDigest("unknown:"+info.fingerprint))
				}
				if info.name == "ask_user" {
					answer := m.Content
					if m.Observation != nil && m.Observation.Answer != nil {
						answer = *m.Observation.Answer
					}
					if strings.TrimSpace(answer) != "" {
						d.Decisions = append(d.Decisions, checkpoint.Text{Source: source, Content: answer})
					}
				}
			}
		}
		if err = checkpoint.MergeUnboundedInPlace(&state, d); err != nil {
			return
		}
	}
	var jobs []checkpoint.Job
	if c.Exec != nil {
		for _, job := range c.Exec.Jobs() {
			current := snapshotJob(job, false)
			for _, old := range state.Jobs {
				// A durable delivery or recovery notice can precede the in-memory
				// flag by a few instructions. Never retract it for the same incarnation.
				if old.ID == current.ID && old.Started.Equal(current.Started) {
					current.AdoptionNoticed = current.AdoptionNoticed || old.AdoptionNoticed
					current.UnknownNoticed = current.UnknownNoticed || old.UnknownNoticed
					if current.Status == checkpoint.Done {
						current.Delivered = current.Delivered || old.Delivered
					}
				}
			}
			jobs = append(jobs, current)
		}
	}
	if err = checkpoint.MergeUnboundedInPlace(&state, checkpoint.Delta{Jobs: jobs, RefreshJobs: true}); err != nil {
		return
	}
	if hasCheckpointFacts(beforeTask) {
		beforeTask, beforeEvicted, err = c.finalizeStateForBudget(beforeTask)
		if err != nil {
			return
		}
	}
	state, evicted, err = c.finalizeStateForBudget(state)
	return
}

// checkpointBytesPerToken converts the token-denominated contextBudget() to
// checkpoint byte budgets (aligned with ~3-4 bytes per token of code/logs).
const checkpointBytesPerToken = 4

// checkpointByteBudgets returns preferred and fallback text byte caps for a
// structured checkpoint given the active context window. contextBudget() is in
// tokens; budgetBytes converts it at checkpointBytesPerToken. Preferred keeps
// the checkpoint within 25% of budgetBytes and ceiling within 50% (capped at
// checkpoint.MaxBytes), leaving the remaining share of the trigger byte budget
// for the system prompt, tool schemas, active task copy, summary, hard-rules and
// role-context blocks.
func (c *Config) checkpointByteBudgets() (preferred, ceiling int) {
	if c.ContextLimit <= 0 {
		return checkpoint.MaxBytes, checkpoint.MaxBytes
	}
	budget := c.checkpointContextBudget()
	if budget <= 0 {
		return checkpoint.MaxBytes, checkpoint.MaxBytes
	}
	budgetBytes := budget * checkpointBytesPerToken
	preferred = min(checkpoint.MaxBytes, budgetBytes/4)
	ceiling = min(checkpoint.MaxBytes, budgetBytes/2)
	if preferred < 1024 {
		preferred = min(ceiling, 1024)
	}
	return preferred, ceiling
}

func (c *Config) finalizeStateForBudget(s checkpoint.State) (checkpoint.State, checkpoint.EvictionStats, error) {
	preferred, ceiling := c.checkpointByteBudgets()
	out, stats, err := checkpoint.FinalizeWithBudgetStats(s, preferred)
	if err == nil || ceiling <= preferred {
		return out, stats, err
	}
	return checkpoint.FinalizeWithBudgetStats(s, ceiling)
}

func (c *Config) mergeStateForBudget(s checkpoint.State, d checkpoint.Delta) (checkpoint.State, checkpoint.EvictionStats, error) {
	preferred, ceiling := c.checkpointByteBudgets()
	out, stats, err := checkpoint.MergeWithBudgetStats(s, d, preferred)
	if err == nil || ceiling <= preferred {
		return out, stats, err
	}
	return checkpoint.MergeWithBudgetStats(s, d, ceiling)
}

type checkpointEvictionAudit struct {
	TS                  time.Time `json:"ts"`
	Kind                string    `json:"kind"`
	Scope               string    `json:"scope,omitempty"`
	Total               int       `json:"total"`
	Constraints         int       `json:"constraints"`
	Artifacts           int       `json:"artifacts"`
	Jobs                int       `json:"jobs"`
	Decisions           int       `json:"decisions"`
	InterruptedFailures int       `json:"interrupted_failures"`
	Failures            int       `json:"failures"`
}

func (c *Config) reportCheckpointEviction(scope string, stats checkpoint.EvictionStats) error {
	if stats.Total() == 0 {
		return nil
	}
	var sessionID string
	var auditErr error
	if c.Session != nil {
		sessionID = c.Session.ID
		auditErr = c.Session.Audit(checkpointEvictionAudit{
			TS:                  time.Now(),
			Kind:                "checkpoint_eviction",
			Scope:               scope,
			Total:               stats.Total(),
			Constraints:         stats.Constraints,
			Artifacts:           stats.Artifacts,
			Jobs:                stats.Jobs,
			Decisions:           stats.Decisions,
			InterruptedFailures: stats.InterruptedFailures,
			Failures:            stats.Failures,
		})
	}
	msg := fmt.Sprintf("checkpoint exceeded limits; evicted/compacted oldest records (%s)", stats.String())
	if scope != "" && scope != "checkpoint" {
		msg = fmt.Sprintf("checkpoint exceeded %s limits; evicted/compacted oldest records (%s)", scope, stats.String())
	}
	if auditErr != nil {
		msg = fmt.Sprintf("%s; failed to write eviction audit record: %v", msg, auditErr)
	}
	if c.OnEvent != nil {
		c.emit(Event{Kind: EventNotice, SessionID: sessionID, Text: msg, Err: auditErr})
	} else {
		fmt.Fprintf(os.Stderr, "warning: %s\n", msg)
	}
	if auditErr != nil {
		return fmt.Errorf("record checkpoint eviction audit: %w", auditErr)
	}
	return nil
}

func checkpointMessage(state checkpoint.State) (llm.Message, error) {
	data, err := checkpoint.Encode(state)
	return llm.Message{Role: "user", Kind: "checkpoint", Content: string(data)}, err
}

func hasCheckpointFacts(s checkpoint.State) bool {
	return s.ActiveTask != nil || len(s.Constraints)+len(s.Decisions)+len(s.Verification)+len(s.Failures)+len(s.Pending)+len(s.Jobs)+len(s.Artifacts) > 0
}
