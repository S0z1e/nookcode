package agent

import (
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strings"
	"time"

	"nook/internal/failureguard"
	"nook/internal/session"
	"nook/internal/tools"
	"nook/internal/verification"
	"nook/internal/workdir"
)

const maxProgressCaptures = 64

type turnProgress struct {
	ctx           context.Context
	guard         failureguard.Guard
	failures      int
	baseline      string
	seenBaselines map[string]struct{}
	baselinesSeal bool
	captures      int
	lastErrors    []string
	jobs          map[string]bool
	jobNotes      map[string]string
	observed      int
}

const maxTrackedProgressBaselines = 32

func (p *turnProgress) rememberBaseline(rev string) {
	if rev == "" {
		return
	}
	if p.seenBaselines == nil {
		p.seenBaselines = make(map[string]struct{})
	}
	if _, seen := p.seenBaselines[rev]; seen {
		return
	}
	if len(p.seenBaselines) >= maxTrackedProgressBaselines {
		p.baselinesSeal = true
		return
	}
	p.seenBaselines[rev] = struct{}{}
}

// Capture only while handling failures or checking a possible repair. Ordinary
// successful turns pay no snapshot cost. Each capture is independently bounded,
// and exhaustion/unsupported inputs remain unknown rather than implying change.
func (c *Config) progressRevision() string {
	p := c.progress
	if p == nil || c.Exec == nil || p.ctx.Err() != nil || p.captures >= maxProgressCaptures || c.Exec.HasRunningWorkspaceJobs() {
		return ""
	}
	p.captures++
	ctx, cancel := context.WithTimeout(p.ctx, 5*time.Second)
	defer cancel()
	var exclude []string
	if c.Verification != nil {
		exclude = append(exclude, c.Verification.Exclude...)
	}
	owned, err := c.progressBookkeepingExclusions()
	if err != nil {
		return ""
	}
	exclude = append(exclude, owned...)
	state, err := verification.Capture(ctx, c.Exec.Root, exclude)
	if err != nil || c.Exec.HasRunningWorkspaceJobs() {
		return ""
	}
	return state.Version
}

// Harness transcripts, audits, leases, archives, blobs and output logs are
// observations of work, never evidence that the work itself was repaired.
func (c *Config) progressBookkeepingExclusions() ([]string, error) {
	root, err := workdir.Canonical(c.Exec.Root, "")
	if err != nil {
		return nil, err
	}
	lexicalRoot, err := filepath.Abs(c.Exec.Root)
	if err != nil {
		return nil, err
	}
	paths := []string{filepath.Dir(session.Dir()), c.Exec.OutputDir}
	if c.Session != nil {
		paths = append(paths, c.Session.Path, c.Session.AuditPath())
	}
	var exclude []string
	add := func(base, path string) error {
		if !strings.EqualFold(filepath.VolumeName(base), filepath.VolumeName(path)) {
			return nil // An owned path on another volume is outside this workspace.
		}
		rel, err := filepath.Rel(base, path)
		if err != nil {
			return err
		}
		if rel == "." {
			return fmt.Errorf("workspace root overlaps harness bookkeeping")
		}
		if rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) && !filepath.IsAbs(rel) {
			exclude = append(exclude, rel)
		} else {
			inside, err := filepath.Rel(path, base)
			if err != nil {
				return err
			}
			if inside != ".." && !strings.HasPrefix(inside, ".."+string(filepath.Separator)) && !filepath.IsAbs(inside) {
				return fmt.Errorf("workspace root is inside harness bookkeeping")
			}
		}
		return nil
	}
	for _, path := range paths {
		if path == "" {
			continue
		}
		abs, err := filepath.Abs(path)
		if err != nil {
			return nil, err
		}
		if err := add(lexicalRoot, abs); err != nil {
			return nil, err
		}
		// Resolve existing aliases, including ancestors of directories that
		// the first Bash call has not created yet.
		ancestor, suffix := abs, ""
		for {
			if _, err := os.Lstat(ancestor); err == nil {
				break
			} else if !os.IsNotExist(err) {
				return nil, err
			}
			parent := filepath.Dir(ancestor)
			if parent == ancestor {
				return nil, fmt.Errorf("cannot resolve harness bookkeeping path")
			}
			suffix = filepath.Join(filepath.Base(ancestor), suffix)
			ancestor = parent
		}
		canonical, err := filepath.EvalSymlinks(ancestor)
		if err != nil {
			return nil, err
		}
		resolved := filepath.Join(canonical, suffix)
		// A missing excluded leaf is harmless. Missing parents inside the
		// workspace are not: MkdirAll would add directory records outside
		// the exclusion. Keep proof unknown until those parents exist.
		if filepath.Dir(suffix) != "." && strings.EqualFold(filepath.VolumeName(root), filepath.VolumeName(resolved)) {
			parent, err := filepath.Rel(root, filepath.Dir(resolved))
			if err != nil {
				return nil, err
			}
			if parent != ".." && !strings.HasPrefix(parent, ".."+string(filepath.Separator)) && !filepath.IsAbs(parent) {
				return nil, fmt.Errorf("harness bookkeeping parents are not initialized")
			}
		}
		if err := add(root, resolved); err != nil {
			return nil, err
		}
	}
	return exclude, nil
}

func (c *Config) progressAdmit(key string) failureguard.Decision {
	c.progressReadyJobs()
	d := c.progress.guard.Admit(key, "")
	if d.Denied {
		observed := c.progress.observed
		revision := c.progressRevision()
		c.progressReadyJobs()
		if observed != c.progress.observed {
			revision = "" // A newly observed failure invalidates this progress comparison.
		}
		d = c.progress.guard.Admit(key, revision)
		if d.StateProbe {
			c.progress.failures = 0
		}
	}
	return d
}

func (c *Config) progressFailure(key string, kind failureguard.Kind) int {
	p := c.progress
	p.failures++
	p.observed++
	p.baseline = c.progressRevision()
	p.rememberBaseline(p.baseline)
	return p.guard.ObserveFailure(key, kind, p.baseline)
}

func (c *Config) progressSuccess(key, tool string) {
	p := c.progress
	c.progressReadyJobs()
	if p.guard.ObserveSuccess(key) {
		p.failures = 0
	}
	if p.failures == 0 {
		return
	}
	switch tool {
	case "read", "glob", "grep", "load_skill", "webfetch", "ask_user", tools.GuidanceTool, tools.GitStatusTool, tools.ToolSearchTool:
		return
	}
	observed := p.observed
	after := c.progressRevision()
	c.progressReadyJobs()
	if observed == p.observed && after != "" && p.baseline != "" && after != p.baseline && !p.baselinesSeal {
		if _, visited := p.seenBaselines[after]; !visited {
			p.failures = 0
			p.baseline = after
			p.rememberBaseline(after)
		}
	}
}

func failureKind(err error, verificationCheck bool) failureguard.Kind {
	var input *tools.InputError
	if errors.As(err, &input) {
		return failureguard.InvalidInput
	}
	var policy *tools.PolicyError
	if errors.As(err, &policy) {
		return failureguard.PolicyDenied
	}
	var network net.Error
	if tools.IsTimeout(err) || errors.Is(err, context.DeadlineExceeded) || errors.As(err, &network) && network.Timeout() {
		return failureguard.Transient
	}
	if verificationCheck {
		return failureguard.VerificationFailure
	}
	return failureguard.Environment
}

// Every collection/drain path uses this seam. Accounting is once per job per
// turn, independent of which path delivered it or whether persistence failed.
func (c *Config) progressJob(job *tools.Job, res tools.JobResult, obs string) string {
	p := c.progress
	if p == nil || p.ctx.Err() != nil {
		return obs
	}
	if p.jobs[job.ID] {
		return obs + p.jobNotes[job.ID]
	}
	p.jobs[job.ID] = true
	key := job.FailureKey()
	if key == "" {
		// Programmatic jobs may have no canonical agent invocation. Never merge
		// unrelated working directories merely because their commands match.
		key = "background_job:" + job.ID
	}
	if res.Err != nil {
		n := c.progressFailure(key, failureKind(res.Err, false))
		if n >= FailureWarnAfter {
			if p.jobNotes == nil {
				p.jobNotes = make(map[string]string)
			}
			p.jobNotes[job.ID] = "\n" + FailureNote("bash", n)
			obs += p.jobNotes[job.ID]
		}
		recordLastError(&p.lastErrors, obs)
	} else {
		// Process successes without claiming snapshot-based progress here:
		// delivery cannot prove which concurrent job produced changed files.
		if p.guard.ObserveSuccess(key) {
			p.failures = 0
		}
	}
	return obs
}

func (c *Config) progressReadyJobs() {
	if c.Exec == nil || c.progress == nil {
		return
	}
	var ready []*tools.Job
	for _, job := range c.Exec.Jobs() {
		if !c.progress.jobs[job.ID] {
			if _, done := job.Result(); done {
				ready = append(ready, job)
			}
		}
	}
	sortJobsByFinished(ready)
	for _, job := range ready {
		res, _ := job.Result()
		_, _ = c.renderJobDelivery(job, res)
	}
}
