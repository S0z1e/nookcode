package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"sort"
	"strings"
	"time"

	"nook/internal/checkpoint"
	"nook/internal/llm"
	"nook/internal/textutil"
	"nook/internal/tools"
)

// pendingJob is one backgrounded bash call waiting for its result.
// A slice, not a map keyed by call id: two calls must never share an
// entry even if a provider ever reuses a call id.
type pendingJob struct {
	job *tools.Job
}

type jobDelivery struct {
	job    *tools.Job
	result tools.JobResult
	output string
}

// execBash runs a bash tool call, backgrounding it when it runs past
// the executor's threshold. It returns the observation for the model
// and, when backgrounded, the job so Run can feed its result back
// later. A call that finishes within the threshold (or with
// backgrounding disabled) returns a nil job and a normal observation.
// A call with background:true backgrounds at once, without waiting
// out the threshold, for commands that never exit on their own.
func (c *Config) execBash(ctx context.Context, tc llm.ToolCall) (tools.ToolResult, *tools.Job, error) {
	var args tools.BashArgs
	if err := json.Unmarshal([]byte(tc.Function.Arguments), &args); err != nil {
		return tools.ToolResult{}, nil, &tools.InputError{Err: fmt.Errorf("bad bash args: %w", err)}
	}
	backgrounded := func(job *tools.Job) (tools.ToolResult, *tools.Job, error) {
		c.emit(Event{Kind: EventToolBackgrounded, ToolName: "bash", ToolCallID: tc.ID, InvocationID: job.InvocationID, ToolArgs: tc.Function.Arguments, JobID: job.ID})
		text := fmt.Sprintf("Command is still running in the background (job %s). Continue with other work; its output will be delivered automatically when it finishes. Do not re-run the command.", job.ID)
		if job.OutputFile != "" {
			text += fmt.Sprintf(" Read partial output with read %q.", job.OutputFile)
		}
		return tools.ToolResult{Text: text, Status: tools.ResultBackground, OutputFile: job.OutputFile}, job, nil
	}
	if strings.TrimSpace(args.KillJobID) != "" {
		res, err := c.Exec.Dispatch(ctx, "bash", tc.Function.Arguments)
		return res, nil, err
	}
	if args.Background {
		job, err := c.Exec.BashBackground(ctx, args)
		if err != nil {
			return tools.ToolResult{}, nil, err
		}
		return backgrounded(job)
	}
	if c.Exec.BackgroundThreshold <= 0 {
		res, err := c.Exec.Dispatch(ctx, "bash", tc.Function.Arguments)
		return res, nil, err
	}
	job, err := c.Exec.BashForeground(ctx, args)
	if err != nil {
		return tools.ToolResult{}, nil, err
	}
	deliver := func() (tools.ToolResult, *tools.Job, error) {
		r, _ := job.Result()
		c.Exec.ForgetJob(job)
		status := tools.ResultSuccess
		if r.Err != nil {
			status = tools.ResultError
		}
		return tools.ToolResult{Text: r.Output, Status: status, ExitCode: &r.ExitCode, OutputFile: job.OutputFile}, nil, r.Err
	}
	timer := time.NewTimer(c.Exec.BackgroundThreshold)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		job.Cancel()
		<-job.Done()
		return deliver()
	case <-job.Done():
		return deliver()
	case <-timer.C:
		if job.Status() != tools.JobRunning {
			return deliver()
		}
		job.Detach()
		return backgrounded(job)
	}
}

func capValidUTF8(s string, maxChars int) string {
	if len(s) <= maxChars {
		return strings.ToValidUTF8(s, "\uFFFD")
	}
	head := maxChars * 3 / 4
	tail := maxChars - head
	return fmt.Sprintf("%s\n... [truncated: %d chars shown of %d] ...\n%s",
		strings.ToValidUTF8(textutil.Prefix(s, head), "\uFFFD"),
		maxChars, len(s),
		strings.ToValidUTF8(textutil.Suffix(s, tail), "\uFFFD"))
}

// jobResultMessage renders a finished background job: exit code, error if any,
// and capped UTF-8-safe output. It is a user message, never a second tool
// message for the same call id — providers reject that with 400.
func jobResultMessage(job *tools.Job, res tools.JobResult) (string, error) {
	capped := capValidUTF8(res.Output, 32*1024)
	if res.Err != nil {
		if tools.IsTimeout(res.Err) {
			if job.OutputFile != "" {
				return fmt.Sprintf("Background job %s was killed by its timeout: %v. Its partial output is in %s.\nOutput:\n%s", job.ID, res.Err, job.OutputFile, capped), res.Err
			}
			return fmt.Sprintf("Background job %s was killed by its timeout: %v.\nOutput:\n%s", job.ID, res.Err, capped), res.Err
		}
		return fmt.Sprintf("Background job %s finished with error: %v (exit %d).\nOutput:\n%s", job.ID, res.Err, res.ExitCode, capped), res.Err
	}
	return fmt.Sprintf("Background job %s finished (exit %d).\nOutput:\n%s", job.ID, res.ExitCode, capped), nil
}

func sortJobsByFinished(jobs []*tools.Job) {
	sort.SliceStable(jobs, func(i, j int) bool {
		ti, _ := jobs[i].FinishedAt()
		tj, _ := jobs[j].FinishedAt()
		return ti.Before(tj)
	})
}

func (c *Config) renderJobDelivery(job *tools.Job, res tools.JobResult) (string, error) {
	obs, toolErr := jobResultMessage(job, res)
	obs = c.progressJob(job, res, obs)
	return obs, toolErr
}

// collectFinishedJobs appends a user message for each pending job
// that finished since the last step, in completion order, and drops
// them from pending. It never blocks: a still-running job stays
// pending for a later step or the turn-end drain.
func (c *Config) collectFinishedJobs(msgs []llm.Message, pending []pendingJob) ([]llm.Message, []pendingJob) {
	var done []*tools.Job
	var rest []pendingJob
	cutoff := time.Now()
	if c.Exec != nil {
		for _, job := range c.Exec.Jobs() {
			if !job.Delivered() && !slices.ContainsFunc(pending, func(p pendingJob) bool { return p.job == job }) {
				pending = append(pending, pendingJob{job: job})
			}
		}
	}
	for _, p := range pending {
		switch p.job.Status() {
		case tools.JobDone:
			if p.job.Delivered() {
				continue
			}
			if finished, ok := p.job.FinishedAt(); ok && !finished.After(cutoff) {
				done = append(done, p.job)
			} else if !p.job.Reported() {
				rest = append(rest, p)
			}
		default: // JobRunning
			if !p.job.Reported() {
				// Already-reported running jobs remain only in the registry:
				// they must not force another drain or discard a final answer.
				rest = append(rest, p)
			}
		}
	}
	if len(done) == 0 {
		return msgs, rest
	}
	sortJobsByFinished(done)
	for _, job := range done {
		res, _ := job.Result()
		obs, toolErr := c.renderJobDelivery(job, res)
		msg := pendingStopCompletion(msgs, job, res, obs)
		msgs = append(msgs, msg)
		c.persist(msg)
		if c.persistErr != nil {
			return msgs, pending
		}
		job.MarkDelivered()
		c.emit(backgroundDoneEvent(job, res, obs, toolErr))
	}
	return msgs, rest
}

// A stop can finish alongside other jobs. Persist every ready outcome in
// completion order before the next tool can produce a newer observation.
func (c *Config) stoppedJobDeliveries() []jobDelivery {
	var ready []*tools.Job
	cutoff := time.Now()
	for _, job := range c.Exec.Jobs() {
		if _, done := job.Result(); done && !job.Delivered() {
			if finished, _ := job.FinishedAt(); !finished.After(cutoff) {
				ready = append(ready, job)
			}
		}
	}
	sortJobsByFinished(ready)
	deliveries := make([]jobDelivery, len(ready))
	for i, job := range ready {
		res, _ := job.Result()
		obs, _ := c.renderJobDelivery(job, res)
		deliveries[i] = jobDelivery{job: job, result: res, output: obs}
	}
	return deliveries
}

// drainTimeout returns the bound for one drainPending wait (0 = default 30s).
func (c *Config) drainTimeout() time.Duration {
	if c.DrainTimeout > 0 {
		return c.DrainTimeout
	}
	return 30 * time.Second
}

// drainPending waits for still-running jobs up to drainTimeout and feeds each
// result back as a user message. Already-reported running jobs are not waited
// on again.
func (c *Config) drainPending(ctx context.Context, msgs []llm.Message, pending []pendingJob) ([]llm.Message, error) {
	jobIDs := make([]string, 0, len(pending))
	var freshJobs []*tools.Job
	for _, p := range pending {
		jobIDs = append(jobIDs, p.job.ID)
		if p.job.Status() == tools.JobRunning && !p.job.Reported() {
			freshJobs = append(freshJobs, p.job)
		}
	}
	// Completion callbacks may release another job after a collector's cutoff.
	// Rescan after each delivery batch until no new deliveries are ready.
	collectReady := func() error {
		for {
			before := len(msgs)
			msgs, _ = c.collectFinishedJobs(msgs, pending)
			if c.persistErr != nil {
				return c.persistErr
			}
			if len(msgs) == before {
				return nil
			}
		}
	}
	if err := collectReady(); err != nil {
		return msgs, err
	}
	freshJobs = slices.DeleteFunc(freshJobs, func(job *tools.Job) bool { return job.Delivered() })
	if len(freshJobs) == 0 || ctx.Err() != nil {
		return msgs, ctx.Err()
	}
	c.emit(Event{Kind: EventBackgroundWait, Text: strings.Join(jobIDs, ", ")})
	drainStop := make(chan struct{})
	defer close(drainStop)
	done := make(chan *tools.Job, len(freshJobs))
	for _, job := range freshJobs {
		go func(j *tools.Job) {
			select {
			case <-j.Done():
				done <- j
			case <-drainStop:
			}
		}(job)
	}
	bound := c.drainTimeout()
	timer := time.NewTimer(bound)
	defer timer.Stop()
	for remaining := len(freshJobs); remaining > 0; {
		select {
		case <-done:
			if err := collectReady(); err != nil {
				return msgs, err
			}
			remaining--
		case <-timer.C:
			if err := collectReady(); err != nil {
				return msgs, err
			}
			var still []*tools.Job
			for _, job := range freshJobs {
				if !job.Delivered() {
					still = append(still, job)
				}
			}
			if len(still) > 0 {
				var b strings.Builder
				fmt.Fprintf(&b, "Background jobs still running after the %s drain bound; the turn ends with them running. Their results will be delivered when they finish.", bound)
				snapshots := make([]checkpoint.Job, 0, len(still))
				for _, job := range still {
					if job.OutputFile != "" {
						fmt.Fprintf(&b, "\n- %s (job %s): read its partial output so far with read %q.", job.Command, job.ID, job.OutputFile)
					} else {
						fmt.Fprintf(&b, "\n- %s (job %s): still running.", job.Command, job.ID)
					}
					snapshots = append(snapshots, snapshotJob(job, false))
				}
				msg := llm.Message{Role: "user", Kind: "job", Content: b.String(), Observation: &llm.ToolObservation{Tool: "bash", Jobs: snapshots}}
				msgs = append(msgs, msg)
				c.persist(msg)
				if c.persistErr != nil {
					return msgs, c.persistErr
				}
				for _, job := range still {
					job.MarkReported()
				}
			}
			return msgs, ctx.Err()
		case <-ctx.Done():
			if err := collectReady(); err != nil {
				return msgs, err
			}
			return msgs, ctx.Err()
		}
	}
	return msgs, ctx.Err()
}
