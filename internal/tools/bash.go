package tools

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"nook/internal/workdir"
)

type BashArgs struct {
	Command string `json:"command"`
	Timeout int    `json:"timeout,omitempty"` // seconds, default 120, max 600
	// Cwd runs the command in this directory instead of the
	// workspace root. A relative path resolves against the root.
	// Every bash call is a fresh shell starting in the root, and
	// cd does not persist between calls, so a bare `npm run build`
	// in a nested project fails with "Missing script" — pass cwd
	// (or prefix the command with `cd <dir> && `) instead.
	Cwd string `json:"cwd,omitempty"`
	// Background starts the command in the background and returns
	// at once with a job id, for commands that will not exit on
	// their own (dev server, watcher). The result is delivered
	// at the next step boundary, like any backgrounded job.
	// With no per-call timeout, an explicit background job has NO
	// timeout: a dev server must outlive any cap (a per-call
	// timeout, when given, is still honored).
	Background bool   `json:"background,omitempty"`
	KillJobID  string `json:"killJobId,omitempty"`
}

// bashDir resolves the effective working directory for one bash
// call: the per-call cwd argument, or the workspace root when
// unset. A relative cwd resolves against the root. It must exist
// and be a directory; under the sandbox it must also stay inside
// the root, because only the root is bound into the jail. The
// shell itself is not jailed outside the sandbox — an approved
// bash call can cd anywhere — so cwd is validated, not jailed.
func (e *Executor) bashDir(a BashArgs) (string, error) {
	dir := workdir.Resolve(e.Root, a.Cwd)
	_, err := e.validateBashDirectory(a.Cwd, dir)
	return dir, err
}

func (e *Executor) resolvedSandboxRoot() (string, error) {
	absRoot, err := filepath.Abs(e.Root)
	if err != nil {
		return "", err
	}
	e.sandboxRootMu.Lock()
	if e.sandboxRootKey == absRoot && e.sandboxRootResolved != "" {
		resolved := e.sandboxRootResolved
		e.sandboxRootMu.Unlock()
		return resolved, nil
	}
	e.sandboxRootMu.Unlock()

	resolved, err := filepath.EvalSymlinks(absRoot)
	if err != nil {
		resolved = absRoot
	}
	e.sandboxRootMu.Lock()
	e.sandboxRootKey = absRoot
	e.sandboxRootResolved = resolved
	e.sandboxRootMu.Unlock()
	return resolved, nil
}

func (e *Executor) validateBashDirectory(cwd, dir string) (os.FileInfo, error) {
	info, err := os.Stat(dir)
	if err != nil {
		return nil, fmt.Errorf("invalid cwd %q: %w", cwd, err)
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("invalid cwd %q: not a directory", cwd)
	}
	if e.Sandbox {
		rootPath, rerr := e.resolvedSandboxRoot()
		if rerr != nil {
			return nil, fmt.Errorf("invalid cwd %q: %w", cwd, rerr)
		}
		absDir, aerr := filepath.Abs(dir)
		if aerr != nil {
			return nil, fmt.Errorf("invalid cwd %q: %w", cwd, aerr)
		}
		dirPath, derr := filepath.EvalSymlinks(absDir)
		if derr != nil {
			return nil, fmt.Errorf("invalid cwd %q: %w", cwd, derr)
		}
		rel, err := filepath.Rel(rootPath, dirPath)
		if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return nil, fmt.Errorf("invalid cwd %q: outside workspace root (sandbox)", cwd)
		}
	}
	return info, nil
}

// bashTimeout resolves the effective timeout for one bash call:
// per-call argument (capped at 600s), else the executor default (also capped at 600s).
func (e *Executor) bashTimeout(a BashArgs) time.Duration {
	timeout := DefaultBashTimeout
	if e.BashTimeout > 0 {
		timeout = min(e.BashTimeout, MaxBashTimeout)
	}
	if a.Timeout > 0 {
		maxSecs := int(MaxBashTimeout / time.Second)
		if a.Timeout >= maxSecs {
			timeout = MaxBashTimeout
		} else {
			timeout = time.Duration(a.Timeout) * time.Second
		}
	}
	return timeout
}

func (e *Executor) Bash(ctx context.Context, a BashArgs) (string, error) {
	res, err := e.bashResult(ctx, a)
	return res.Text, err
}

func (e *Executor) bashResult(ctx context.Context, a BashArgs) (ToolResult, error) {
	if strings.TrimSpace(a.KillJobID) != "" {
		return e.killJob(ctx, a.KillJobID)
	}
	ctx, finish, err := e.beginBashRun(ctx)
	if err != nil {
		return ToolResult{}, err
	}
	defer finish()
	if reason := DeniedCommand(a.Command); reason != "" {
		e.audit(ctx, AuditEntry{Kind: AuditKindDenied, Tool: "bash", Args: truncate(a.Command, 500), Disposition: AuditDispositionDenied, OutcomeSource: AuditSourceDenylist, ExitCode: -1, Error: reason})
		return ToolResult{}, &PolicyError{Reason: reason}
	}
	dir, err := e.bashDir(a)
	if err != nil {
		return ToolResult{}, err
	}
	output, err := e.newBashOutput(ctx)
	if err != nil {
		e.audit(ctx, AuditEntry{Kind: AuditKindBash, Tool: "bash", Args: truncate(a.Command, 500), ExitCode: -1, Error: err.Error()})
		return ToolResult{Status: ResultNotExecuted}, err
	}
	out, code, err := e.runBashCmd(ctx, a.Command, e.bashTimeout(a), bashOutputDrainTimeout, output, dir, nil)
	e.audit(ctx, bashExecutionAudit(a.Command, code, err))
	return ToolResult{Text: out, ExitCode: &code, OutputFile: output.publicPath()}, err
}

// StopJob stops a running background job by ID.
func (e *Executor) StopJob(id string) (ToolResult, error) {
	return e.StopJobContext(context.Background(), id)
}

// StopJobContext stops a running background job by ID, honoring ctx cancellation
// during the post-cancel wait and auditing the stop action.
func (e *Executor) StopJobContext(ctx context.Context, id string) (ToolResult, error) {
	return e.killJob(ctx, id)
}

// killJob stops a running background job and returns its output so far.
func (e *Executor) killJob(ctx context.Context, id string) (ToolResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	job := e.registry().Get(id)
	if job == nil {
		err := fmt.Errorf("unknown background job %q", id)
		e.audit(ctx, AuditEntry{Kind: AuditKindBash, Tool: "bash", Args: "killJobId=" + truncate(id, 480), ExitCode: -1, Error: err.Error()})
		return ToolResult{}, err
	}
	_ = job.CancelErr()
	timer := time.NewTimer(5 * time.Second)
	defer timer.Stop()
	select {
	case <-job.Done():
	case <-ctx.Done():
	case <-timer.C:
	}
	snap := job.Snapshot()
	if snap.Status == JobDone {
		res := snap.Result
		e.audit(ctx, AuditEntry{Kind: AuditKindBash, Tool: "bash", Args: "killJobId=" + truncate(job.ID, 480), ExitCode: res.ExitCode})
		if snap.Delivered {
			return ToolResult{Text: fmt.Sprintf("Background job %s already finished (exit %d); its result was delivered.", job.ID, res.ExitCode), ExitCode: &res.ExitCode, OutputFile: job.OutputFile}, nil
		}
		return ToolResult{Text: fmt.Sprintf("Stopped background job %s (exit %d).\nOutput:\n%s", job.ID, res.ExitCode, truncate(res.Output, e.bashOutputConfig().MaxChars)), ExitCode: &res.ExitCode, OutputFile: job.OutputFile, StoppedJob: job}, nil
	}
	var errMsg string
	if cerr := ctx.Err(); cerr != nil {
		errMsg = cerr.Error()
	}
	e.audit(ctx, AuditEntry{Kind: AuditKindBash, Tool: "bash", Args: "killJobId=" + truncate(job.ID, 480), ExitCode: -1, Error: errMsg})
	return ToolResult{Text: fmt.Sprintf("Signalled background job %s to stop.", job.ID), OutputFile: job.OutputFile, StoppedJob: job}, nil
}
