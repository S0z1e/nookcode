// Background bash jobs. A bash call that runs longer than the background
// threshold (or starts with background:true) keeps running in a goroutine
// inside this process; the agent loop delivers its result when it finishes
// and kills all process groups cleanly on shutdown.
package tools

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sync"
	"time"
)

// timeoutError marks a bash run killed by its timeout.
type timeoutError struct{ timeout time.Duration }

func (e *timeoutError) Error() string { return fmt.Sprintf("bash timed out after %s", e.timeout) }

// IsTimeout reports whether err is a *timeoutError.
func IsTimeout(err error) bool {
	var te *timeoutError
	return errors.As(err, &te)
}

// outputCapError marks a command stopped at the hard capture byte limit.
type outputCapError struct{ bytes int64 }

func (e *outputCapError) Error() string {
	return fmt.Sprintf("bash output exceeded %d bytes", OutputFileMaxBytes)
}

const bashOutputDrainTimeout = 200 * time.Millisecond

// JobStatus is running until the command exits (or times out).
type JobStatus string

const (
	JobRunning JobStatus = "running"
	JobDone    JobStatus = "done"
)

// JobResult is what a finished background bash produced.
type JobResult struct {
	Output   string
	Err      error
	ExitCode int
	Preview  *BashOutputPreview
}

// Job is one in-process background bash execution.
type Job struct {
	InvocationID string
	ToolCallID   string
	failureKey   string

	ID         string
	Command    string
	Cwd        string
	PID        int
	OutputFile string
	Started    time.Time
	Deadline   time.Time
	Unlimited  bool

	cancel     context.CancelFunc
	stopParent func() bool

	mu            sync.Mutex
	done          chan struct{}
	result        JobResult
	finished      bool
	finishedAt    time.Time
	delivered     bool
	reported      bool
	stopRequested bool
	registry      *JobRegistry
}

// JobSnapshot is a race-free point-in-time copy of a Job's state.
type JobSnapshot struct {
	ID            string
	Started       time.Time
	Deadline      time.Time
	Unlimited     bool
	InvocationID  string
	ToolCallID    string
	Command       string
	Cwd           string
	PID           int
	OutputFile    string
	Status        JobStatus
	FinishedAt    time.Time
	Delivered     bool
	Reported      bool
	StopRequested bool
	Result        JobResult
}

func (j *Job) Snapshot() JobSnapshot {
	j.mu.Lock()
	defer j.mu.Unlock()
	status := JobRunning
	if j.finished {
		status = JobDone
	}
	return JobSnapshot{
		ID:            j.ID,
		Started:       j.Started,
		Deadline:      j.Deadline,
		Unlimited:     j.Unlimited,
		InvocationID:  j.InvocationID,
		ToolCallID:    j.ToolCallID,
		Command:       j.Command,
		Cwd:           j.Cwd,
		PID:           j.PID,
		OutputFile:    j.OutputFile,
		Status:        status,
		FinishedAt:    j.finishedAt,
		Delivered:     j.delivered,
		Reported:      j.reported,
		StopRequested: j.stopRequested,
		Result:        j.result,
	}
}

func (j *Job) FailureKey() string { return j.failureKey }

// ProcessID returns the OS process ID of the background job once started, or 0
// before launch or if launch failed.
func (j *Job) ProcessID() int {
	j.mu.Lock()
	defer j.mu.Unlock()
	return j.PID
}

func (j *Job) Status() JobStatus {
	j.mu.Lock()
	defer j.mu.Unlock()
	if j.finished {
		return JobDone
	}
	return JobRunning
}

func (j *Job) Done() <-chan struct{} { return j.done }

func (j *Job) Result() (JobResult, bool) {
	j.mu.Lock()
	defer j.mu.Unlock()
	return j.result, j.finished
}

func (j *Job) FinishedAt() (time.Time, bool) {
	j.mu.Lock()
	defer j.mu.Unlock()
	return j.finishedAt, j.finished
}

func (j *Job) Elapsed() time.Duration {
	j.mu.Lock()
	defer j.mu.Unlock()
	if j.finished && !j.finishedAt.IsZero() {
		return j.finishedAt.Sub(j.Started)
	}
	return time.Since(j.Started)
}

func (j *Job) Cancel() {
	_ = j.CancelErr()
}

func (j *Job) CancelErr() error {
	j.mu.Lock()
	if j.finished {
		j.mu.Unlock()
		return nil
	}
	j.stopRequested = true
	cancel := j.cancel
	j.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	return nil
}

// Detach stops a foreground-started job from being cancelled by the parent turn context.
func (j *Job) Detach() {
	j.mu.Lock()
	stop := j.stopParent
	j.stopParent = nil
	j.mu.Unlock()
	if stop != nil {
		stop()
	}
}

func (j *Job) Delivered() bool {
	j.mu.Lock()
	defer j.mu.Unlock()
	return j.delivered
}

func (j *Job) MarkDelivered() {
	j.mu.Lock()
	j.delivered = true
	reg := j.registry
	j.mu.Unlock()
	if reg != nil {
		reg.trim()
	}
}

func (j *Job) Reported() bool {
	j.mu.Lock()
	defer j.mu.Unlock()
	return j.reported
}

func (j *Job) MarkReported() {
	j.mu.Lock()
	j.reported = true
	j.mu.Unlock()
}

func (j *Job) StopRequested() bool {
	j.mu.Lock()
	defer j.mu.Unlock()
	return j.stopRequested
}

func (j *Job) finish(res JobResult) {
	j.mu.Lock()
	if j.finished {
		j.mu.Unlock()
		return
	}
	j.result = res
	j.finished = true
	j.finishedAt = time.Now()
	j.mu.Unlock()
	close(j.done)
}

const maxRetainedJobs = 50

// JobRegistry tracks jobs owned by one session.
type JobRegistry struct {
	mu       sync.Mutex
	jobs     []*Job
	byID     map[string]*Job
	nextSeq  int
	abortGen uint64
}

func newJobRegistry() *JobRegistry {
	return &JobRegistry{byID: make(map[string]*Job)}
}

func (r *JobRegistry) generation() uint64 {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.abortGen
}

func (r *JobRegistry) Add(job *Job) {
	r.addWithGen(job, ^uint64(0))
}

func (r *JobRegistry) addWithGen(job *Job, startGen uint64) {
	r.mu.Lock()
	if r.byID == nil {
		r.byID = make(map[string]*Job)
	}
	if job.ID == "" {
		r.nextSeq++
		job.ID = fmt.Sprintf("bg-%d", r.nextSeq)
	}
	job.mu.Lock()
	job.registry = r
	job.mu.Unlock()
	r.jobs = append(r.jobs, job)
	r.byID[job.ID] = job
	aborted := r.abortGen > startGen
	r.trimLocked()
	r.mu.Unlock()
	if aborted {
		job.Cancel()
	}
}

func (r *JobRegistry) trim() {
	r.mu.Lock()
	r.trimLocked()
	r.mu.Unlock()
}

func (r *JobRegistry) trimLocked() {
	for len(r.jobs) > maxRetainedJobs {
		evicted := false
		for i, j := range r.jobs {
			if j.Status() == JobDone && j.Delivered() {
				delete(r.byID, j.ID)
				r.jobs = append(r.jobs[:i], r.jobs[i+1:]...)
				evicted = true
				break
			}
		}
		if !evicted {
			return
		}
	}
}

func (r *JobRegistry) Get(id string) *Job {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.byID[id]
}

func (r *JobRegistry) List() []*Job {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.jobs)
}

func (r *JobRegistry) RunningCount() int64 {
	r.mu.Lock()
	defer r.mu.Unlock()
	var n int64
	for _, j := range r.jobs {
		if j.Status() == JobRunning {
			n++
		}
	}
	return n
}

func (e *Executor) registry() *JobRegistry {
	e.jobsMu.Lock()
	defer e.jobsMu.Unlock()
	if e.jobs == nil {
		e.jobs = newJobRegistry()
		if e.sessionJobs == nil {
			e.sessionJobs = make(map[string]*JobRegistry)
		}
		if e.sessionID != "" {
			e.sessionJobs[e.sessionID] = e.jobs
		}
	}
	return e.jobs
}

// Jobs returns all background jobs registered in the active session.
func (e *Executor) Jobs() []*Job {
	return e.registry().List()
}

// ForgetJob removes a foreground-completed job from its registry.
func (e *Executor) ForgetJob(job *Job) {
	if job == nil {
		return
	}
	job.mu.Lock()
	reg := job.registry
	job.mu.Unlock()
	if reg == nil {
		return
	}
	reg.mu.Lock()
	delete(reg.byID, job.ID)
	reg.jobs = slices.DeleteFunc(reg.jobs, func(j *Job) bool { return j == job })
	reg.mu.Unlock()
}

// currentSessionID returns the active session ID under jobsMu.
func (e *Executor) currentSessionID() string {
	e.jobsMu.Lock()
	defer e.jobsMu.Unlock()
	return e.sessionID
}

// SwitchSession selects the job registry for session id and clears per-session
// transient state (read snapshots, todos, and file undo history when changing sessions).
func (e *Executor) SwitchSession(id string) {
	e.editMu.Lock()
	e.snapshotsMu.Lock()
	e.snapshots = nil
	e.snapshotsMu.Unlock()
	e.editMu.Unlock()

	e.jobsMu.Lock()
	changed := e.sessionID != "" && e.sessionID != id
	if e.sessionJobs == nil {
		e.sessionJobs = make(map[string]*JobRegistry)
	}
	if e.sessionID != "" && e.jobs != nil {
		e.sessionJobs[e.sessionID] = e.jobs
	}
	e.sessionID = id
	if reg, ok := e.sessionJobs[id]; ok && reg != nil {
		e.jobs = reg
	} else {
		e.jobs = newJobRegistry()
		if id != "" {
			e.sessionJobs[id] = e.jobs
		}
	}
	e.jobsMu.Unlock()

	if changed {
		e.auditMu.Lock()
		todos := e.Todos
		undo := e.Undo
		e.auditMu.Unlock()
		todos.Clear()
		undo.Clear()
	}
}

// RenameSession moves a session's job registry under newID.
func (e *Executor) RenameSession(oldID, newID string) {
	if e == nil || oldID == "" || newID == "" || oldID == newID {
		return
	}
	e.jobsMu.Lock()
	defer e.jobsMu.Unlock()
	if e.sessionJobs == nil {
		return
	}
	if reg, ok := e.sessionJobs[oldID]; ok {
		delete(e.sessionJobs, oldID)
		e.sessionJobs[newID] = reg
	}
	if e.sessionID == oldID {
		e.sessionID = newID
	}
}

// PrepareSessionCancel advances the active session's abort generation and
// returns a function that cancels all running jobs in that session. Any job
// currently mid-launch is also cancelled as soon as it registers.
func (e *Executor) PrepareSessionCancel() func() {
	reg := e.registry()
	reg.mu.Lock()
	reg.abortGen++
	jobs := slices.Clone(reg.jobs)
	reg.mu.Unlock()
	return func() {
		for _, job := range jobs {
			if job.Status() == JobRunning {
				job.Cancel()
			}
		}
		for _, job := range reg.List() {
			if job.Status() == JobRunning {
				job.Cancel()
			}
		}
	}
}

// SessionCanceller returns a function that cancels all running jobs in the active session.
func (e *Executor) SessionCanceller() func() { return e.PrepareSessionCancel() }

// CancelJobs cancels all currently running jobs in the active session.
func (e *Executor) CancelJobs() { e.PrepareSessionCancel()() }

// HasRunningWorkspaceJobs reports whether any job across active or retained
// sessions is still running.
func (e *Executor) HasRunningWorkspaceJobs() bool { return e.RunningWorkspaceJobs() > 0 }

// RunningWorkspaceJobs counts active jobs across current and retained sessions.
func (e *Executor) RunningWorkspaceJobs() int64 {
	if e == nil {
		return 0
	}
	e.jobsMu.Lock()
	seen := make(map[*JobRegistry]bool)
	if e.jobs != nil {
		seen[e.jobs] = true
	}
	for _, r := range e.sessionJobs {
		if r != nil {
			seen[r] = true
		}
	}
	e.jobsMu.Unlock()
	var total int64
	for r := range seen {
		total += r.RunningCount()
	}
	return total
}

func (e *Executor) backgroundMaxLifetime() time.Duration {
	if e.BackgroundMaxLifetime < 0 {
		return 0
	}
	if e.BackgroundMaxLifetime == 0 {
		return DefaultBackgroundMaxLifetime
	}
	return e.BackgroundMaxLifetime
}

// bashOutputCapture owns output writes so OutputFileMaxBytes applies to every
// byte emitted by the command and its children.
type bashOutputCapture struct {
	file    io.Writer
	summary *bashOutputSink
	stop    func()
	bytes   int64
	capped  bool
	err     error
}

func (c *bashOutputCapture) Write(p []byte) (int, error) {
	keep := min(int64(len(p)), OutputFileMaxBytes-c.bytes)
	n, err := c.file.Write(p[:keep])
	if n > 0 {
		c.bytes += int64(n)
		_, _ = c.summary.Write(p[:n])
	}
	if err != nil {
		c.err = err
		c.stop()
		return n, err
	}
	if n < len(p) {
		c.capped = true
		c.stop()
		return n, &outputCapError{bytes: c.bytes}
	}
	return n, nil
}

type startedBashProcess struct {
	cmd               *exec.Cmd
	cancel            context.CancelFunc
	stopProcess       func(error) error
	processContextErr *error
	shellExited       *bool
	processMu         *sync.Mutex
	reader            *os.File
	capture           *bashOutputCapture
	copied            <-chan error
	pid               int
}

func (e *Executor) startBashProcess(ctx context.Context, command string, timeout time.Duration, output *bashOutputFile, dir string) (*startedBashProcess, error) {
	var runCtx context.Context
	var cancel context.CancelFunc
	if timeout > 0 {
		runCtx, cancel = context.WithTimeout(ctx, timeout)
	} else {
		runCtx, cancel = context.WithCancel(ctx)
	}
	bashArgs, extraFiles, stdin, cleanupScript := prepareBashInvocation(command)
	var cmd *exec.Cmd
	var sandboxEnv []string
	var sandboxCleanup func()
	cleanupOnErr := func() {
		if sandboxCleanup != nil {
			sandboxCleanup()
		}
		cleanupScript()
		cancel()
		output.Close()
	}
	if e.Sandbox {
		var err error
		cmd, sandboxEnv, sandboxCleanup, err = e.buildSandboxCommand(runCtx, dir, bashArgs)
		if err != nil {
			cleanupOnErr()
			return nil, err
		}
	} else {
		cmd = exec.CommandContext(runCtx, bashArgs[0], bashArgs[1:]...)
		cmd.Dir = dir
	}
	if len(extraFiles) > 0 {
		cmd.ExtraFiles = extraFiles
	}
	if stdin != nil {
		cmd.Stdin = stdin
	}
	cmd.Env = append(bashEnvironment(e.BashEnv), sandboxEnv...)
	configureProcess(cmd)

	var stopOnce sync.Once
	var stopErr error
	var processContextErr error
	var processMu sync.Mutex
	shellExited := false
	stopProcess := func(cause error) error {
		stopOnce.Do(func() {
			processContextErr = cause
			stopErr = killProcessTree(cmd)
		})
		return stopErr
	}
	cmd.Cancel = func() error {
		processMu.Lock()
		defer processMu.Unlock()
		if shellExited {
			return os.ErrProcessDone
		}
		return stopProcess(runCtx.Err())
	}

	reader, writer, err := os.Pipe()
	if err != nil {
		cleanupOnErr()
		return nil, fmt.Errorf("create bash output pipe: %w", err)
	}
	cmd.Stdout = writer
	cmd.Stderr = writer

	var startErr error
	if reviewed := bashDirectoryFromContext(ctx); reviewed != nil {
		startErr = reviewed.check(dir)
	}
	if startErr == nil {
		startErr = ctx.Err()
	}
	if startErr == nil {
		startErr = cmd.Start()
	}
	if startErr != nil {
		_ = reader.Close()
		_ = writer.Close()
		cleanupOnErr()
		return nil, fmt.Errorf("start bash: %w", startErr)
	}
	_ = writer.Close()
	cleanupScript()
	if sandboxCleanup != nil {
		// Profile file can be cleaned up after Wait or immediately; keep cleanup via cancel wrapper.
		origCancel := cancel
		cancel = func() {
			origCancel()
			sandboxCleanup()
		}
	}

	summary := newBashOutputSinkWithOptions(e.bashOutputConfig())
	capture := &bashOutputCapture{
		file:    output.file,
		summary: summary,
		stop: func() {
			_ = stopProcess(nil)
		},
	}
	copied := make(chan error, 1)
	go func() {
		_, err := io.Copy(capture, reader)
		copied <- err
	}()

	return &startedBashProcess{
		cmd:               cmd,
		cancel:            cancel,
		stopProcess:       stopProcess,
		processContextErr: &processContextErr,
		shellExited:       &shellExited,
		processMu:         &processMu,
		reader:            reader,
		capture:           capture,
		copied:            copied,
		pid:               cmd.Process.Pid,
	}, nil
}

func (e *Executor) runBashCmd(ctx context.Context, command string, timeout, drainTimeout time.Duration, output *bashOutputFile, dir string, preview *BashOutputPreview) (string, int, error) {
	proc, err := e.startBashProcess(ctx, command, timeout, output, dir)
	if err != nil {
		return "", -1, err
	}
	return e.waitStartedBashCmd(ctx, proc, timeout, drainTimeout, output, dir, preview)
}

func (e *Executor) waitStartedBashCmd(ctx context.Context, proc *startedBashProcess, timeout, drainTimeout time.Duration, output *bashOutputFile, dir string, preview *BashOutputPreview) (string, int, error) {
	defer output.Close()
	defer proc.cancel()

	runErr := proc.cmd.Wait()
	proc.processMu.Lock()
	*proc.shellExited = true
	proc.processMu.Unlock()
	proc.cancel()

	timer := time.NewTimer(drainTimeout)
	var copyErr error
	captureClosed := false
	select {
	case copyErr = <-proc.copied:
	case <-timer.C:
		select {
		case copyErr = <-proc.copied:
		default:
			captureClosed = true
			_ = proc.reader.Close()
			copyErr = <-proc.copied
			if errors.Is(copyErr, os.ErrClosed) {
				copyErr = nil
			}
		}
	}
	timer.Stop()
	// Stop any lingering children in the command's process group after the drain window.
	_ = proc.stopProcess(nil)
	_ = proc.reader.Close()
	_ = proc.capture.summary.Close()
	closeErr := output.file.Close()

	processContextErr := *proc.processContextErr
	if proc.capture.err != nil {
		runErr = proc.capture.err
	} else if copyErr != nil {
		runErr = copyErr
	} else if runErr == nil {
		runErr = closeErr
	}
	exitCode := -1
	if proc.cmd.ProcessState != nil {
		exitCode = proc.cmd.ProcessState.ExitCode()
	}

	const closureNotice = "\n[Output capture closed after the shell exited.]"
	var (
		s         string
		capBytes  int64
		prevValue BashOutputPreview
	)
	opts := e.bashOutputConfig()
	if output.legacy {
		data, _ := readFileHead(output.path, MaxOutBytes)
		s = truncate(string(data), MaxOutBytes)
		capBytes = int64(len(data))
		prevValue = bashPreview([]string{s}, []string{s}, true)
		if captureClosed {
			s += closureNotice
		}
	} else {
		lines, bytes, fileCapped, head, tail, anchors := proc.capture.summary.snapshotWithAnchors()
		capBytes = bytes
		failed := runErr != nil || processContextErr != nil || exitCode != 0
		prevValue = bashPreview(head, tail, lines <= len(head))
		s = FormatBashOutputWithOptions(lines, bytes, fileCapped || proc.capture.capped, head, tail, anchors, failed, opts, output.path, dir)
		if captureClosed {
			s += closureNotice + "\n[Use background:true with a foreground server command for a long-lived service.]"
		}
	}
	if preview != nil {
		if captureClosed {
			prevValue.Notice = closureNotice
		}
		*preview = prevValue
	}
	if proc.capture.capped {
		return s, -1, &outputCapError{bytes: capBytes}
	}
	if proc.capture.err != nil {
		return s, exitCode, fmt.Errorf("capture bash output: %w", proc.capture.err)
	}
	if processContextErr == context.DeadlineExceeded {
		return s, -1, &timeoutError{timeout}
	}
	if processContextErr != nil {
		return s, -1, processContextErr
	}
	if runErr != nil {
		return s, exitCode, fmt.Errorf("exit: %w", runErr)
	}
	return s, exitCode, nil
}

func readFileHead(path string, maxBytes int) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return io.ReadAll(io.LimitReader(f, int64(maxBytes)))
}

// BashBackground starts a session-owned background job.
func (e *Executor) BashBackground(ctx context.Context, a BashArgs) (*Job, error) {
	return e.startBashJob(ctx, a, false)
}

// BashForeground starts a cancellable command that can later be detached
// when the foreground threshold expires.
func (e *Executor) BashForeground(ctx context.Context, a BashArgs) (*Job, error) {
	return e.startBashJob(ctx, a, true)
}

func (e *Executor) startBashJob(ctx context.Context, a BashArgs, foreground bool) (*Job, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	reg := e.registry()
	startGen := reg.generation()
	runCtx, cancelCause := context.WithCancelCause(context.Background())
	cancel := func() { cancelCause(context.Canceled) }
	commandCtx, finish, err := e.beginBashRun(runCtx)
	if err != nil {
		cancel()
		return nil, err
	}
	if reviewed := bashDirectoryFromContext(ctx); reviewed != nil {
		commandCtx = WithBashDirectory(commandCtx, reviewed)
	}
	transferred := false
	defer func() {
		if !transferred {
			finish()
			cancel()
		}
	}()
	if reason := DeniedCommand(a.Command); reason != "" {
		e.audit(ctx, AuditEntry{Kind: AuditKindDenied, Tool: "bash", Args: truncate(a.Command, 500), Disposition: AuditDispositionDenied, OutcomeSource: AuditSourceDenylist, ExitCode: -1, Error: reason})
		return nil, &PolicyError{Reason: reason}
	}
	dir, err := e.bashDir(a)
	if err != nil {
		e.audit(ctx, AuditEntry{Kind: "bash", Tool: "bash", Args: truncate(a.Command, 500), ExitCode: -1, Error: err.Error()})
		return nil, err
	}
	timeout := e.bashTimeout(a)
	if a.Background && a.Timeout == 0 {
		timeout = e.backgroundMaxLifetime()
	}
	output, err := e.newBashOutput(commandCtx)
	if err != nil {
		e.audit(ctx, AuditEntry{Kind: "bash", Tool: "bash", Args: truncate(a.Command, 500), ExitCode: -1, Error: err.Error()})
		return nil, err
	}

	started := time.Now()
	var deadline time.Time
	if timeout > 0 {
		deadline = started.Add(timeout)
	}
	inv := invocationFromContext(ctx)
	e.jobsMu.Lock()
	e.nextJobSeq++
	jobID := fmt.Sprintf("bg-%d", e.nextJobSeq)
	e.jobsMu.Unlock()

	job := &Job{
		InvocationID: inv.id,
		ToolCallID:   inv.callID,
		failureKey:   failureKeyFromContext(ctx),
		ID:           jobID,
		Command:      a.Command,
		Cwd:          filepath.Clean(dir),
		OutputFile:   output.publicPath(),
		Started:      started,
		Deadline:     deadline,
		Unlimited:    timeout == 0,
		cancel:       cancel,
		done:         make(chan struct{}),
	}
	if foreground {
		job.stopParent = context.AfterFunc(ctx, cancel)
	}
	reg.addWithGen(job, startGen)
	transferred = true

	auditFn := e.auditSnapshot()
	recordAudit := func(code int, runErr error) {
		if auditFn != nil {
			entry := bashExecutionAudit(a.Command, code, runErr)
			entry.InvocationID = inv.id
			entry.ToolCallID = inv.callID
			auditFn(entry)
		}
	}
	go func() {
		defer finish()
		defer cancel()
		defer job.Detach()
		proc, startErr := e.startBashProcess(commandCtx, a.Command, timeout, output, dir)
		if startErr != nil {
			recordAudit(-1, startErr)
			job.finish(JobResult{Err: startErr, ExitCode: -1})
			return
		}
		job.mu.Lock()
		job.PID = proc.pid
		job.mu.Unlock()
		var prev BashOutputPreview
		out, code, runErr := e.waitStartedBashCmd(commandCtx, proc, timeout, bashOutputDrainTimeout, output, dir, &prev)
		recordAudit(code, runErr)
		job.finish(JobResult{Output: out, Err: runErr, ExitCode: code, Preview: &prev})
	}()
	return job, nil
}
