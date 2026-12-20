package plugins

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"sync"
	"sync/atomic"
	"time"

	"github.com/MoeForge/moejs"
)

const (
	interruptGrace           = 5 * time.Second
	maxPluginRestarts        = 3
	pluginRestartWindow      = 10 * time.Minute
	maxLeakedRuntimes        = 4
	reloadStopGrace          = 500 * time.Millisecond
	failedRestartBaseBackoff = time.Second
	failedRestartMaxBackoff  = 5 * time.Minute
)

// Race-free atomic duration overrides (0 = use default constant). Tests may swap
// these via withShortRestartGrace without racing detached background goroutines.
var (
	interruptGraceOverride           atomic.Int64
	reloadStopGraceOverride          atomic.Int64
	failedRestartBaseBackoffOverride atomic.Int64
)

func getInterruptGrace() time.Duration {
	if d := time.Duration(interruptGraceOverride.Load()); d > 0 {
		return d
	}
	return interruptGrace
}

func getReloadStopGrace() time.Duration {
	if d := time.Duration(reloadStopGraceOverride.Load()); d > 0 {
		return d
	}
	return reloadStopGrace
}

func getFailedRestartBaseBackoff() time.Duration {
	if d := time.Duration(failedRestartBaseBackoffOverride.Load()); d > 0 {
		return d
	}
	return failedRestartBaseBackoff
}

// restartBackoffState guards detachInFlight (the single detached rebuild whose
// caller already returned) and the failed-load exponential backoff state.
type restartBackoffState struct {
	detachMu       sync.Mutex
	detachInFlight bool
	failedRestarts int
	nextRestartAt  time.Time
	lastRestartErr error
}

func (s *restartBackoffState) detachBusy() bool {
	s.detachMu.Lock()
	v := s.detachInFlight
	s.detachMu.Unlock()
	return v
}

func (s *restartBackoffState) setDetach() {
	s.detachMu.Lock()
	s.detachInFlight = true
	s.detachMu.Unlock()
}

func (s *restartBackoffState) clearDetach() {
	s.detachMu.Lock()
	s.detachInFlight = false
	s.detachMu.Unlock()
}

func (s *restartBackoffState) recordRestartFailure(now time.Time, err error) time.Duration {
	s.detachMu.Lock()
	defer s.detachMu.Unlock()
	s.failedRestarts++
	backoff := failedRestartBackoff(s.failedRestarts)
	s.nextRestartAt = now.Add(backoff)
	s.lastRestartErr = err
	return backoff
}

func (s *restartBackoffState) clearRestartFailure() {
	s.detachMu.Lock()
	s.failedRestarts, s.nextRestartAt, s.lastRestartErr = 0, time.Time{}, nil
	s.detachMu.Unlock()
}

func (s *restartBackoffState) restartBackoff(now time.Time) (time.Time, error, bool) {
	s.detachMu.Lock()
	defer s.detachMu.Unlock()
	if s.nextRestartAt.IsZero() || !now.Before(s.nextRestartAt) {
		return time.Time{}, nil, false
	}
	return s.nextRestartAt, s.lastRestartErr, true
}

func (p *Plugin) ensureReadyLocked(ctx context.Context) error {
	if p.pendingStop != nil {
		select {
		case <-p.pendingStop.done:
			// Cancelled call finished unwinding: reuse its runtime while
			// preserving any active failed-load backoff until a rebuild installs.
			p.rt.ClearInterrupt()
			p.rt.ResetAllocation()
			p.pendingStop = nil
		default:
			if err := p.restartLocked(ctx); err != nil {
				return err
			}
			p.retirePendingStopLocked()
		}
	}
	if !p.broken {
		return nil
	}
	if err := p.restartLocked(ctx); err != nil {
		return err
	}
	p.broken = false
	return nil
}

func (p *Plugin) retirePendingStopLocked() {
	if p.pendingStop == nil {
		return
	}
	lc := p.pendingStop
	p.pendingStop = nil
	lc.mu.Lock()
	alreadyFinished := lc.finished
	if !alreadyFinished {
		lc.abandoned = true
	}
	lc.mu.Unlock()
	if alreadyFinished {
		closeRuntime(lc.rt)
	}
}

func (p *Plugin) leakedCount() int {
	p.leakedMu.Lock()
	n := p.leaked
	p.leakedMu.Unlock()
	return n
}

type leakedCall struct {
	rt        *moejs.Runtime
	done      chan struct{}
	mu        sync.Mutex
	finished  bool
	abandoned bool
}

func (p *Plugin) trackLeaked(wait func() *moejs.Runtime) {
	p.leakedMu.Lock()
	p.leaked++
	p.leakedMu.Unlock()
	go func() {
		if rt := wait(); rt != nil {
			closeRuntime(rt)
		}
		p.leakedMu.Lock()
		p.leaked--
		p.leakedMu.Unlock()
		p.publishRestart(restartLeakedFreed)
	}()
}

func (p *Plugin) noteLeaked(rt *moejs.Runtime, done chan callResult) {
	p.trackLeaked(func() *moejs.Runtime {
		<-done
		return rt
	})
}

func (p *Plugin) noteLeakedReusable(rt *moejs.Runtime, done chan callResult) *leakedCall {
	lc := &leakedCall{rt: rt, done: make(chan struct{})}
	p.trackLeaked(func() *moejs.Runtime {
		<-done
		lc.mu.Lock()
		lc.finished = true
		closeRT := lc.abandoned
		lc.mu.Unlock()
		close(lc.done)
		if closeRT {
			return rt
		}
		return nil
	})
	return lc
}

func (p *Plugin) noteLeakedReload(done <-chan loadResult) {
	p.trackLeaked(func() *moejs.Runtime {
		if res := <-done; res.plugin != nil {
			return res.plugin.rt
		}
		return nil
	})
}

// interruptAndWait interrupts a runaway call and waits up to interruptGrace.
// Cancellation never sets broken; a timed-out call that outlives interruptGrace
// always treats the runtime as wedged even if ctx cancels during the grace period.
func (p *Plugin) interruptAndWait(ctx context.Context, done chan callResult, cause error) {
	oldRT := p.rt
	oldRT.Interrupt(cause)
	timer := time.NewTimer(getInterruptGrace())
	defer timer.Stop()
	select {
	case <-done:
		oldRT.ClearInterrupt()
		oldRT.ResetAllocation()
	case <-timer.C:
		if errors.Is(cause, errPluginCancelled) {
			p.pendingStop = p.noteLeakedReusable(oldRT, done)
			return
		}
		p.noteLeaked(oldRT, done)
		if err := p.restartLocked(ctx); err != nil {
			p.broken = true
		}
	}
}

type restartKind int

const (
	restartFailed restartKind = iota
	restartInstalled
	restartDiscarded
	restartLeakedFreed
)

type restartObserver interface {
	beforeLoad()
	beforeInstall()
	onEvent(kind restartKind)
}

func (p *Plugin) publishRestart(kind restartKind) {
	if p.restartObserver != nil {
		p.restartObserver.onEvent(kind)
	}
}

type reloadWaitOutcome struct {
	result       loadResult
	cancelled    bool
	timedOut     bool
	stopDeadline time.Time
}

// awaitReload waits for a loadOne goroutine until it finishes, loadCtx expires
// (plus reloadStopGrace), or ctx cancels (when ctx != nil).
func awaitReload(ctx context.Context, done <-chan loadResult, loadCtx context.Context, cancel context.CancelFunc, stopDeadline time.Time) reloadWaitOutcome {
	var ctxDone <-chan struct{}
	if ctx != nil {
		ctxDone = ctx.Done()
	}
	select {
	case res := <-done:
		return reloadWaitOutcome{result: res}
	case <-ctxDone:
		return reloadWaitOutcome{cancelled: true}
	case <-loadCtx.Done():
		cancel()
		wait := getReloadStopGrace()
		if !stopDeadline.IsZero() {
			wait = max(time.Until(stopDeadline), 0)
		} else {
			stopDeadline = time.Now().Add(wait)
		}
		grace := time.NewTimer(wait)
		defer grace.Stop()
		select {
		case res := <-done:
			return reloadWaitOutcome{result: res}
		case <-ctxDone:
			return reloadWaitOutcome{cancelled: true, stopDeadline: stopDeadline}
		case <-grace.C:
			return reloadWaitOutcome{timedOut: true}
		}
	}
}

// restartLocked abandons a wedged runtime and rebuilds a fresh instance.
// Caller holds p.mu.
func (p *Plugin) restartLocked(ctx context.Context) error {
	if p.registry != nil && p.registry.isolated {
		return fmt.Errorf("cannot reload an investigation plugin from the workspace")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if p.Dir == "" {
		return fmt.Errorf("plugin %s is unusable (no plugin directory to rebuild); restart the harness", p.Name)
	}
	if p.detachBusy() {
		return fmt.Errorf("plugin %s runtime rebuild in progress; retry", p.Name)
	}
	if nextAt, lastErr, limited := p.restartBackoff(time.Now()); limited {
		return fmt.Errorf("plugin %s runtime rebuild failed (%v); retry in %s", p.Name, lastErr, formatRetryWait(time.Until(nextAt)))
	}
	if n := p.leakedCount(); n >= maxLeakedRuntimes {
		return fmt.Errorf("plugin %s runtime has %d wedged calls unwinding; retry", p.Name, n)
	}
	now := time.Now()
	cutoff := now.Add(-pluginRestartWindow)
	kept := p.restartTimes[:0]
	for _, ts := range p.restartTimes {
		if ts.After(cutoff) {
			kept = append(kept, ts)
		}
	}
	p.restartTimes = kept
	if len(p.restartTimes) >= maxPluginRestarts {
		wait := formatRetryWait(p.restartTimes[0].Add(pluginRestartWindow).Sub(now))
		return fmt.Errorf("plugin %s runtime rebuild limit reached (%d/%d in %s); retry in %s", p.Name, maxPluginRestarts, maxPluginRestarts, pluginRestartWindow, wait)
	}
	loadTimeout := getInterruptGrace()
	loadCtx, cancel := context.WithTimeout(context.Background(), loadTimeout)
	done := make(chan loadResult, 1)
	reg, dir, obs := p.registry, p.Dir, p.restartObserver
	go func() {
		if obs != nil {
			obs.beforeLoad()
		}
		done <- loadOne(loadCtx, reg, dir)
	}()
	outcome := awaitReload(ctx, done, loadCtx, cancel, time.Time{})
	if outcome.cancelled {
		fmt.Fprintf(os.Stderr, "warning: plugin %s runtime restart stopped: %v\n", p.Name, ctx.Err())
		p.setDetach()
		go p.finishRestart(done, cancel, loadCtx, outcome.stopDeadline, loadTimeout)
		return ctx.Err()
	}
	cancel()
	if outcome.timedOut {
		p.noteLeakedReload(done)
		return p.recordAndFailRestart(fmt.Errorf("load timed out after %s", loadTimeout))
	}
	if outcome.result.err != nil {
		return p.recordAndFailRestart(outcome.result.err)
	}
	fresh := outcome.result.plugin
	if obs != nil {
		obs.beforeInstall()
	}
	if !p.sameRegistrations(fresh) {
		closeRuntime(fresh.rt)
		return p.recordAndFailRestart(errors.New("registrations changed"))
	}
	if err := ctx.Err(); err != nil {
		p.discardRestart(fresh)
		return err
	}
	p.installRestartLocked(fresh, now)
	p.clearRestartFailure()
	p.publishRestart(restartInstalled)
	return nil
}

func (p *Plugin) recordAndFailRestart(err error) error {
	backoff := p.recordRestartFailure(time.Now(), err)
	p.failRestart(err)
	return fmt.Errorf("plugin %s runtime rebuild failed (%v); retry in %s", p.Name, err, formatRetryWait(backoff))
}

func (p *Plugin) failRestart(err error) {
	p.publishRestart(restartFailed)
	fmt.Fprintf(os.Stderr, "warning: plugin %s runtime restart failed: %v\n", p.Name, err)
}

func (p *Plugin) discardRestart(fresh *Plugin) {
	if fresh != nil {
		closeRuntime(fresh.rt)
	}
	p.publishRestart(restartDiscarded)
	fmt.Fprintf(os.Stderr, "warning: plugin %s runtime restart discarded after cancellation\n", p.Name)
}

func failedRestartBackoff(failures int) time.Duration {
	base := getFailedRestartBaseBackoff()
	if failures <= 1 {
		return base
	}
	d := base
	for range failures - 1 {
		d *= 2
		if d >= failedRestartMaxBackoff {
			return failedRestartMaxBackoff
		}
	}
	return d
}

func formatRetryWait(d time.Duration) string {
	if d <= time.Second {
		return time.Second.String()
	}
	return d.Round(time.Second).String()
}

func (p *Plugin) finishRestart(done <-chan loadResult, cancel context.CancelFunc, loadCtx context.Context, stopDeadline time.Time, loadTimeout time.Duration) {
	outcome := awaitReload(nil, done, loadCtx, cancel, stopDeadline)
	cancel()
	if outcome.timedOut {
		err := fmt.Errorf("load timed out after %s", loadTimeout)
		p.noteLeakedReload(done)
		p.recordRestartFailure(time.Now(), err)
		p.clearDetach()
		p.failRestart(err)
		return
	}
	if outcome.result.err != nil {
		p.recordRestartFailure(time.Now(), outcome.result.err)
		p.clearDetach()
		p.failRestart(outcome.result.err)
		return
	}
	p.clearDetach()
	p.discardRestart(outcome.result.plugin)
}

func (p *Plugin) installRestartLocked(fresh *Plugin, now time.Time) {
	p.program = fresh.program
	p.restartTimes = append(p.restartTimes, now)
	p.restarts++
	p.rt = fresh.rt
	for _, t := range p.tools {
		t.handler = fresh.byName[t.Name].handler
	}
	for _, c := range p.commands {
		c.handler = fresh.commandsByName[c.Name].handler
	}
	p.hooks = fresh.hooks
	fmt.Fprintf(os.Stderr, "warning: plugin %s wedged; restarted runtime (%d/%d in %s)\n", p.Name, len(p.restartTimes), maxPluginRestarts, pluginRestartWindow)
}

func (p *Plugin) sameRegistrations(fresh *Plugin) bool {
	if len(p.byName) != len(fresh.byName) || len(p.commandsByName) != len(fresh.commandsByName) || len(p.hooks) != len(fresh.hooks) {
		return false
	}
	for _, t := range p.tools {
		other := fresh.byName[t.Name]
		if other == nil || t.Description != other.Description || !bytes.Equal(t.Parameters, other.Parameters) {
			return false
		}
	}
	for _, c := range p.commands {
		other := fresh.commandsByName[c.Name]
		if other == nil || c.Description != other.Description {
			return false
		}
	}
	for ev := range p.hooks {
		if _, ok := fresh.hooks[ev]; !ok {
			return false
		}
	}
	return true
}
