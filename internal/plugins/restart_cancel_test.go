package plugins

import (
	"context"
	"errors"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestRuntimeRebuildRespectsContextDuringInitialization(t *testing.T) {
	withShortRestartGrace(t, 40*time.Millisecond, 20*time.Millisecond, 20*time.Millisecond)
	reg, root := loadEcho(t)
	writeEntry(t, root, "echo", "echo.js", `while (true) {}`)
	p := reg.Plugins()[0]
	watch := watchRestart(p)
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Millisecond)
	defer cancel()
	done := make(chan bool, 1)
	go func() {
		p.mu.Lock()
		defer p.mu.Unlock()
		done <- p.tryRestartLocked(ctx)
	}()
	select {
	case reloaded := <-done:
		if reloaded || ctx.Err() != context.DeadlineExceeded {
			t.Fatalf("runaway initialization returned reloaded=%t, context=%v", reloaded, ctx.Err())
		}
	case <-time.After(2 * time.Second):
		t.Fatal("runtime rebuild did not return when its context expired")
	}
	expectRestartEvent(t, watch, restartFailed, 2*time.Second)
}

func TestRuntimeRebuildJoinsLateResultAfterCancellation(t *testing.T) {
	withShortRestartGrace(t, 40*time.Millisecond, 20*time.Millisecond, 20*time.Millisecond)
	reg, root := loadEcho(t)
	p := reg.Plugins()[0]
	writeEntry(t, root, "echo", "echo.js", "while (true) {}")
	watch := watchRestart(p)
	before := p.rt
	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Millisecond)
	defer cancel()
	p.mu.Lock()
	reloaded := p.tryRestartLocked(ctx)
	quota := len(p.restartTimes)
	installed := p.restarts
	p.mu.Unlock()
	if reloaded {
		t.Fatal("cancelled rebuild reported success")
	}
	if quota != 0 || installed != 0 {
		t.Fatalf("cancelled rebuild consumed quota=%d installed=%d", quota, installed)
	}
	expectRestartEvent(t, watch, restartFailed, 2*time.Second)
	p.mu.Lock()
	quota = len(p.restartTimes)
	installed = p.restarts
	sameRuntime := p.rt == before
	p.mu.Unlock()
	if quota != 0 || installed != 0 || !sameRuntime {
		t.Fatalf("late result mutated plugin state: quota=%d installed=%d sameRuntime=%t", quota, installed, sameRuntime)
	}
	if out, err := reg.Call(t.Context(), "echo", `{"msg":"hi"}`); err != nil || out != "echo:hi" {
		t.Fatalf("plugin not callable after a discarded late restart: %q, %v", out, err)
	}
}

func TestResponsiveCancellationDoesNotMarkPluginBroken(t *testing.T) {
	reg, _ := mustLoadPlugin(t, "spin", `
harness.registerTool("spin", "Loop until interrupted.", {type: "object", properties: {}}, () => { for (;;) {} });
harness.registerTool("echo", "Echo.", {type: "object", properties: {msg: {type: "string"}}}, (args) => "echo:" + args.msg);
`)
	ctx, cancel := context.WithCancel(t.Context())
	started := make(chan struct{})
	go func() {
		close(started)
		time.Sleep(15 * time.Millisecond)
		cancel()
	}()
	<-started
	if _, err := reg.Call(ctx, "spin", `{}`); err == nil || !errors.Is(err, context.Canceled) {
		t.Fatalf("cancel err = %v, want context.Canceled", err)
	}
	p := reg.Plugins()[0]
	p.mu.Lock()
	broken := p.broken
	restarts := len(p.restartTimes)
	p.mu.Unlock()
	if broken {
		t.Fatal("responsive cancellation marked the plugin broken")
	}
	if restarts != 0 {
		t.Fatalf("responsive cancellation rebuilt the runtime %d times", restarts)
	}
	if out, err := reg.Call(t.Context(), "echo", `{"msg":"ok"}`); err != nil || out != "echo:ok" {
		t.Fatalf("plugin not callable after cancellation: %q, %v", out, err)
	}
}

func TestAlreadyCancelledRestartStartsNoLoad(t *testing.T) {
	reg, root := loadEcho(t)
	p := reg.Plugins()[0]
	writeEntry(t, root, "echo", "echo.js", "while (true) {}")
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	before := runtime.NumGoroutine()
	p.mu.Lock()
	for range 50 {
		if p.tryRestartLocked(ctx) {
			t.Fatal("already-cancelled restart succeeded")
		}
	}
	busy := p.detachBusy()
	p.mu.Unlock()
	after := runtime.NumGoroutine()
	if busy {
		t.Fatal("an already-cancelled restart left a detached load")
	}
	if after-before > 5 {
		t.Fatalf("cancelled burst started goroutines: before=%d after=%d", before, after)
	}
}

func TestDetachedRestartIsSingleFlight(t *testing.T) {
	reg, root := loadEcho(t)
	p := reg.Plugins()[0]
	writeEntry(t, root, "echo", "echo.js", strings.Replace(echoPlugin, "echo:", "late:", 1))
	entered, release := gateNextReload(t, p)
	watch := watchRestart(p)
	before := p.rt
	ctx, cancel := context.WithCancel(t.Context())
	first := make(chan bool, 1)
	go func() {
		p.mu.Lock()
		defer p.mu.Unlock()
		first <- p.tryRestartLocked(ctx)
	}()
	select {
	case <-entered:
	case <-time.After(2 * time.Second):
		t.Fatal("restart did not reach its gate")
	}
	cancel()
	select {
	case reloaded := <-first:
		if reloaded {
			t.Fatal("cancelled in-flight restart reported success")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("in-flight restart did not return on cancellation")
	}
	if !p.detachBusy() {
		t.Fatal("cancelled restart was not tracked as the single detached load")
	}
	goroutines := runtime.NumGoroutine()
	p.mu.Lock()
	for range 20 {
		if p.tryRestartLocked(t.Context()) {
			p.mu.Unlock()
			t.Fatal("started a second rebuild while one detached load was in flight")
		}
	}
	p.mu.Unlock()
	if grew := runtime.NumGoroutine() - goroutines; grew > 5 {
		t.Fatalf("second burst started goroutines: %+d", grew)
	}
	release()
	expectRestartEvent(t, watch, restartDiscarded, 2*time.Second)
	p.mu.Lock()
	same := p.rt == before
	quota := len(p.restartTimes)
	busy := p.detachBusy()
	p.mu.Unlock()
	if !same || quota != 0 || busy {
		t.Fatalf("late success changed state: same=%t quota=%d busy=%t", same, quota, busy)
	}
	if out, err := reg.Call(t.Context(), "echo", `{"msg":"hi"}`); err != nil || out != "echo:hi" {
		t.Fatalf("late success replaced the live runtime: %q, %v", out, err)
	}
}

func TestCancellationRaceWithRestartCompletion(t *testing.T) {
	reg, root := loadEcho(t)
	p := reg.Plugins()[0]
	writeEntry(t, root, "echo", "echo.js", strings.Replace(echoPlugin, "echo:", "raced:", 1))
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	ready := make(chan struct{})
	obs := ensureTestObserver(p)
	obs.mu.Lock()
	obs.ready = func() {
		cancel()
		close(ready)
	}
	obs.mu.Unlock()
	t.Cleanup(func() {
		obs.mu.Lock()
		obs.ready = nil
		obs.mu.Unlock()
	})
	watch := watchRestart(p)
	before := p.rt
	p.mu.Lock()
	reloaded := p.tryRestartLocked(ctx)
	quota := len(p.restartTimes)
	same := p.rt == before
	p.mu.Unlock()
	if reloaded || quota != 0 || !same {
		t.Fatalf("completion race installed a runtime: reloaded=%t quota=%d same=%t", reloaded, quota, same)
	}
	select {
	case <-ready:
	default:
		t.Fatal("restart was discarded before a successful load was in hand")
	}
	expectRestartEvent(t, watch, restartDiscarded, 2*time.Second)
	if out, err := reg.Call(t.Context(), "echo", `{"msg":"hi"}`); err != nil || out != "echo:hi" {
		t.Fatalf("cancellation race replaced the live runtime: %q, %v", out, err)
	}
}

func TestCancelledCallStoppingAfterGraceDoesNotMarkBroken(t *testing.T) {
	withShortRestartGrace(t, 30*time.Millisecond, 20*time.Millisecond, 20*time.Millisecond)
	reg, _, p := loadSlowPlugin(t)
	release := make(chan struct{})
	cleanupClose(t, release)
	entered := make(chan struct{})
	reg.ModeGetter = func() string {
		close(entered)
		<-release
		return "default"
	}
	watch := watchRestart(p)
	parkCancelledCall(t, reg, entered)

	// Stop shortly after the grace period expired.
	time.Sleep(10 * time.Millisecond)
	close(release)
	expectRestartEvent(t, watch, restartLeakedFreed, 2*time.Second)

	p.mu.Lock()
	broken := p.broken
	restarts := p.restarts
	p.mu.Unlock()
	if broken {
		t.Fatal("cancelled call stopping after grace marked the plugin broken")
	}
	if restarts != 0 {
		t.Fatalf("reusable cancelled call triggered %d restarts, want 0", restarts)
	}
	if out, err := reg.Call(t.Context(), "echo", `{"msg":"ok"}`); err != nil || out != "echo:ok" {
		t.Fatalf("plugin not callable after post-grace cancellation stop: %q, %v", out, err)
	}
}

func TestCancelledCallWhileUnwindingRebuildsWithoutSettingBroken(t *testing.T) {
	withShortRestartGrace(t, 30*time.Millisecond, 20*time.Millisecond, 20*time.Millisecond)
	reg, _, p := loadSlowPlugin(t)
	release := make(chan struct{})
	cleanupClose(t, release)
	entered := make(chan struct{})
	var firstCall atomic.Bool
	firstCall.Store(true)
	reg.ModeGetter = func() string {
		if firstCall.Swap(false) {
			close(entered)
			<-release
		}
		return "default"
	}
	watch := watchRestart(p)
	parkCancelledCall(t, reg, entered)

	// Next call arrives before the cancelled call finishes unwinding: it should
	// rebuild a fresh runtime without ever marking the plugin broken.
	if out, err := reg.Call(t.Context(), "echo", `{"msg":"fresh"}`); err != nil || out != "echo:fresh" {
		t.Fatalf("subsequent call failed while cancelled call unwound: %q, %v", out, err)
	}
	p.mu.Lock()
	broken := p.broken
	p.mu.Unlock()
	if broken {
		t.Fatal("cancellation marked plugin broken")
	}
	close(release)
	deadline := time.After(2 * time.Second)
	for {
		select {
		case kind := <-watch:
			if kind == restartLeakedFreed {
				return
			}
		case <-deadline:
			t.Fatal("abandoned cancelled runtime never unwound")
		}
	}
}

func TestRunSessionRenameHooksCompletesWhenLoadNeverReturns(t *testing.T) {
	withShortRestartGrace(t, 30*time.Millisecond, 20*time.Millisecond, 20*time.Millisecond)
	reg, root := mustLoadPlugin(t, "rename", `
harness.on("session_rename", () => {});
harness.registerTool("echo", "Echo.", {type: "object", properties: {}}, () => "ok");
`)
	p := reg.Plugins()[0]
	never := make(chan struct{})
	t.Cleanup(func() { close(never) })
	reg.ModeGetter = func() string {
		<-never
		return "default"
	}
	writeEntry(t, root, "rename", "rename.js", `
harness.getMode();
harness.on("session_rename", () => {});
harness.registerTool("echo", "Echo.", {type: "object", properties: {}}, () => "ok");
`)
	p.mu.Lock()
	p.broken = true
	p.mu.Unlock()

	done := make(chan struct{})
	go func() {
		reg.RunSessionRenameHooks(context.Background(), "new", "old")
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("RunSessionRenameHooks hung when rebuild load never returned")
	}
	if p.leakedCount() != 1 {
		t.Fatalf("leakedCount = %d, want 1 for hung load", p.leakedCount())
	}
}
