package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"

	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

type preparedMutations struct {
	single    *tools.Mutation // non-nil only for write/edit (passed via tools.WithMutation)
	all       []*tools.Mutation
	protected bool
	target    string
}

func (p *preparedMutations) close() {
	if p.single != nil {
		_ = p.single.Close()
		p.single = nil
	}
	for i, m := range p.all {
		if m != nil {
			_ = m.Close()
			p.all[i] = nil
		}
	}
	p.all = nil
}

func (t *taskRun) prepareToolMutations(toolName, argsJSON string) (preparedMutations, error) {
	var pm preparedMutations
	if t.c.Exec == nil {
		return pm, nil
	}
	switch toolName {
	case "write", "edit":
		var target struct {
			Path string `json:"path"`
		}
		_ = json.Unmarshal([]byte(argsJSON), &target)
		m, err := t.c.Exec.PrepareMutation(target.Path)
		if err != nil {
			return pm, err
		}
		pm.single = m
		pm.all = []*tools.Mutation{m}
		pm.protected = m.Protected
		pm.target = m.TargetPath
	case tools.ApplyPatchTool:
		var patchArgs tools.ApplyPatchArgs
		if json.Unmarshal([]byte(argsJSON), &patchArgs) != nil {
			return pm, nil
		}
		for _, p := range tools.PatchTargetPaths(patchArgs.Patch) {
			m, err := t.c.Exec.PrepareMutation(p)
			if err != nil {
				pm.close()
				return preparedMutations{}, err
			}
			pm.all = append(pm.all, m)
			if pm.target == "" || (!pm.protected && m.Protected) {
				pm.target = m.TargetPath
			}
			if m.Protected {
				pm.protected = true
			}
		}
	}
	return pm, nil
}

func (t *taskRun) dispatchTool(toolCtx context.Context, tc *llm.ToolCall, argsJSON string, inv llm.ToolInvocation, attempt *verificationAttempt, remainingCalls []llm.ToolCall) (toolExecOutcome, bool, error) {
	var o toolExecOutcome
	switch tc.Function.Name {
	case tools.ToolSearchTool:
		o.res, o.pendingSearched, o.err = t.c.searchDeferredTools(argsJSON)
	case tools.DelegateTool:
		o.res, o.background, o.promoted, o.subtaskPersistErr, o.err = t.c.delegate(toolCtx, inv, argsJSON, t.reviewIntent, &t.total)
	case tools.MessageParentTool:
		o.res, o.err = t.c.messageParent(argsJSON)
	case tools.SubtaskTool:
		o.res, o.err = t.c.subtaskControl(argsJSON)
	case tools.TeamTaskTool:
		o.res, o.err = t.c.teamTask(argsJSON)
	case tools.TeamSendTool:
		o.res, o.err = t.c.teamSend(argsJSON)
	case tools.TeamMailboxTool:
		o.res, o.err = t.c.teamMailbox(argsJSON)
	case tools.TeamStatusTool:
		o.res, o.err = t.c.teamStatus(argsJSON)
	case "ask_user":
		o.res.Text, o.humanAnswer, o.err = t.c.askUser(t.ctx, argsJSON)
		if errors.Is(o.err, ErrApprovalDetached) || t.ctx.Err() != nil {
			err := o.err
			if err == nil {
				err = t.ctx.Err()
			}
			t.c.rejectSkippedTools(remainingCalls, err, inv.ID)
			_, _, _ = t.fail(TerminalAbort, err)
			return o, true, err
		}
		if o.humanAnswer != nil {
			t.reviewIntent.Answers = append(t.reviewIntent.Answers, json.RawMessage(*o.humanAnswer))
		}
	case "bash":
		if attempt != nil && attempt.foreground {
			o.res, o.err = t.c.Exec.Dispatch(toolCtx, "bash", argsJSON)
		} else {
			o.res, o.job, o.err = t.c.execBash(toolCtx, *tc)
		}
		if o.job != nil {
			t.pending = append(t.pending, pendingJob{job: o.job})
		}
	default:
		if res, err, ok := t.takePrefetched(inv.CallIndex, argsJSON); ok {
			o.res, o.err = res, err
		} else {
			o.res, o.err = t.c.Exec.Dispatch(toolCtx, tc.Function.Name, argsJSON)
		}
	}
	return o, false, nil
}

func (t *taskRun) deliverStoppedJobs(deliveries []jobDelivery, beforeInvID string) {
	for _, d := range deliveries {
		delivery := pendingStopCompletion(t.msgs, d.job, d.result, d.output)
		if delivery.Observation.BeforeInvocationID == "" {
			delivery.Observation.BeforeInvocationID = beforeInvID
		}
		t.msgs = append(t.msgs, delivery)
		t.c.persist(delivery)
		if t.c.persistErr != nil {
			return
		}
		d.job.MarkDelivered()
		t.pending = slices.DeleteFunc(t.pending, func(p pendingJob) bool { return p.job == d.job })
		t.c.emit(backgroundDoneEvent(d.job, d.result, d.output, d.result.Err))
	}
}

func (t *taskRun) recordToolOutcome(tc *llm.ToolCall, argsJSON, guardArgs, callKey string, inv llm.ToolInvocation, attempt *verificationAttempt, o toolExecOutcome, tailCalls []llm.ToolCall) (toolCallAction, error) {
	res, err := o.res, o.err
	var bashArgs tools.BashArgs
	isStop := tc.Function.Name == "bash" && json.Unmarshal([]byte(argsJSON), &bashArgs) == nil && bashArgs.KillJobID != ""
	var stopped *tools.Job
	if target := res.StoppedJob; target != nil && !target.Delivered() {
		stopped = target
		if outcome, done := target.Result(); done {
			res.Text = fmt.Sprintf("Stopped background job %s (exit %d).", target.ID, outcome.ExitCode)
			res.ExitCode = &outcome.ExitCode
		} else if target.Status() == tools.JobRunning {
			if !slices.ContainsFunc(t.pending, func(p pendingJob) bool { return p.job == target }) {
				t.pending = append(t.pending, pendingJob{job: target})
			}
			err = fmt.Errorf("stop requested for %s; completion is not confirmed yet", target.ID)
			res.Status = tools.ResultDeferred
		}
	}
	notExecuted := res.Status == tools.ResultNotExecuted
	var obs string
	if err != nil {
		if res.Status != tools.ResultDeferred && !notExecuted {
			res.Status = tools.ResultError
		}
		obs = fmt.Sprintf("Error: %v\nOutput:\n%s", err, res.Text)
	} else {
		obs = res.Text
		if res.Status == "" {
			res.Status = tools.ResultSuccess
		}
	}
	childReceipt := tc.Function.Name == tools.DelegateTool && res.OutputFile != ""
	if !childReceipt && tc.Function.Name != tools.GuidanceTool && t.c.Exec != nil && t.c.Exec.PluginsSnapshot() != nil {
		obs = t.c.Exec.PluginsSnapshot().RunToolResultHooks(t.ctx, tc.Function.Name, argsJSON, obs, err)
	}
	if isStop {
		obs = capText(obs, 1024)
	}
	// Record searched schemas only now that result hooks have produced
	// the final observation: a hook that redacted the tool_search
	// output leaves those tools gated.
	if err == nil {
		t.c.commitSearched(o.pendingSearched, obs)
	}

	if o.job == nil {
		guardKey := callKey
		if guardArgs != argsJSON {
			guardKey = CanonicalToolKey(tc.Function.Name, guardArgs)
		}
		t.c.DoomLoop().Observe(guardKey, obs)
		if t.ctx.Err() == nil {
			if err != nil && res.Status != tools.ResultDeferred {
				failures := t.c.progressFailure(callKey, failureKind(err, attempt != nil))
				if failures >= FailureWarnAfter {
					obs += "\n" + FailureNote(tc.Function.Name, failures)
				}
				recordLastError(&t.c.progress.lastErrors, obs)
			} else if err == nil {
				t.c.progressSuccess(callKey, tc.Function.Name)
			}
		}
	}

	observation := executionObservation(tc.Function.Name, argsJSON, callKey, res.Text, res.OutputFile, err, o.job)
	observation.Answer = o.humanAnswer
	endEvent := Event{
		Kind: EventToolEnd, ToolName: tc.Function.Name, ToolCallID: tc.ID, InvocationID: inv.ID,
		ToolOutput: obs, ToolErr: err, ToolDetail: res.Detail, ToolCount: res.Count,
		ToolTruncated: res.Truncated, ToolCountLowerBound: res.CountLowerBound,
		ToolStatus: res.Status, ToolExitCode: res.ExitCode, ToolOutputFile: res.OutputFile,
	}
	if !isStop && !childReceipt {
		t.c.emit(endEvent)
	}
	var deliveries []jobDelivery
	if stopped != nil {
		deliveries = t.c.stoppedJobDeliveries()
	}
	result := llm.Message{Role: "tool", Content: obs, ToolCallID: tc.ID, InvocationID: inv.ID, ToolError: err != nil, Observation: observation}
	if o.background != nil || o.promoted {
		result.Kind = session.SubtaskStartedKind
	} else if childReceipt {
		result.Kind = session.SubtaskResultKind
	}
	if notExecuted {
		result.Kind = notExecutedKind
		observation.Failure = nil
	}
	if isStop && res.Status == tools.ResultDeferred {
		result.Kind = stopPendingKind
		observation.Failure = nil
		observation.PendingStop = &llm.JobIdentity{ID: stopped.ID, Started: stopped.Started}
	}
	if res.Guidance != nil && err == nil {
		attachGuidanceDelivery(&result, *res.Guidance)
		if t.guidance != nil {
			t.guidance.unread = res.Guidance
		}
	}
	t.msgs = append(t.msgs, result)
	t.deliverStoppedJobs(deliveries, inv.ID)
	t.c.persist(result)
	if t.c.persistErr != nil {
		if o.background != nil {
			o.background.abandon()
			t.c.noteStorageErr(o.background.store.Close())
		}
		return toolAbortTurn, t.c.persistErr
	}
	if o.background != nil {
		t.c.startBackground(o.background)
	}
	if isStop || childReceipt {
		t.c.emit(endEvent)
	}
	if o.subtaskPersistErr != nil {
		t.c.notePersistErr(o.subtaskPersistErr)
		return toolAbortTurn, o.subtaskPersistErr
	}
	if abort := t.ctx.Err(); childReceipt && abort != nil {
		t.c.rejectSkippedTools(tailCalls, abort)
		_, _, _ = t.fail(TerminalAbort, abort)
		return toolAbortTurn, abort
	}
	if isStop {
		t.deliverStoppedJobs(t.c.stoppedJobDeliveries(), inv.ID)
		if t.c.persistErr != nil {
			return toolAbortTurn, t.c.persistErr
		}
	}
	for _, evidence := range t.c.verificationFinish(t.ctx, attempt, res, err) {
		t.msgs = append(t.msgs, evidence)
		t.c.persist(evidence)
	}
	if err == nil && len(res.Images) > 0 {
		imgMsg := llm.Message{Role: "user", Kind: "image", Content: llm.ImageText(res.Images), Images: res.Images}
		t.msgs = append(t.msgs, imgMsg)
		t.c.persist(imgMsg)
	}
	if stopped != nil && !stopped.Delivered() {
		t.msgs = append(t.msgs, t.c.rejectSkippedTools(tailCalls, fmt.Errorf("background job %s is still finalizing; reconsider these calls after its outcome is recorded", stopped.ID))...)
		if t.c.persistErr != nil {
			return toolAbortTurn, t.c.persistErr
		}
		return toolBreakBatch, nil
	}
	return toolProceed, nil
}
