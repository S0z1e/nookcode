package plugins

import (
	"context"
	"errors"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/MoeForge/moejs"
)

func TestFailedLoadRetriesAreBoundedAndRecover(t *testing.T) {
	reg, root := loadEcho(t)
	p := reg.Plugins()[0]
	attempts := countLoadAttempts(reg)
	writeEntry(t, root, "echo", "echo.js", `harness.getSession(); throw new Error("broken entry");`)
	p.mu.Lock()
	p.broken = true
	p.mu.Unlock()

	for i := range 100 {
		_, err := reg.Call(t.Context(), "echo", `{"msg":"hi"}`)
		if err == nil {
			t.Fatalf("call %d succeeded for broken plugin", i)
		}
		if !strings.Contains(err.Error(), "retry") || strings.Contains(err.Error(), "restart the harness") {
			t.Fatalf("call %d err = %v, want temporary retry message", i, err)
		}
	}
	if got := attempts.Load(); got != 1 {
		t.Fatalf("load attempts across 100 calls = %d, want 1", got)
	}

	writeEntry(t, root, "echo", "echo.js", echoPlugin)
	expireRestartBackoff(p)
	out, err := reg.Call(t.Context(), "echo", `{"msg":"ok"}`)
	if err != nil || out != "echo:ok" {
		t.Fatalf("plugin did not recover after backoff elapsed: %q, %v", out, err)
	}
	p.mu.Lock()
	broken := p.broken
	p.mu.Unlock()
	if broken {
		t.Fatal("broken flag stayed true after recovery")
	}
}

func TestFailedLoadRetriesAreBoundedWhileCancelledCallUnwinds(t *testing.T) {
	withShortRestartGrace(t, 30*time.Millisecond, 20*time.Millisecond, 200*time.Millisecond)
	reg, root, p := loadSlowPlugin(t)
	release := make(chan struct{})
	cleanupClose(t, release)
	entered := make(chan struct{})
	reg.ModeGetter = func() string {
		close(entered)
		<-release
		return "default"
	}
	attempts := countLoadAttempts(reg)
	parkCancelledCall(t, reg, entered)

	writeEntry(t, root, "slow", "slow.js", `harness.getSession(); throw new Error("broken entry");`)
	for i := range 10 {
		_, err := reg.Call(t.Context(), "echo", `{"msg":"hi"}`)
		if err == nil {
			t.Fatalf("call %d succeeded while entry was broken", i)
		}
		if !strings.Contains(err.Error(), "retry") {
			t.Fatalf("call %d err = %v, want retry message", i, err)
		}
	}
	if got := attempts.Load(); got != 1 {
		t.Fatalf("load attempts while cancelled call unwound = %d, want 1", got)
	}

	watch := watchRestart(p)
	close(release)
	expectRestartEvent(t, watch, restartLeakedFreed, 2*time.Second)
	if out, err := reg.Call(t.Context(), "echo", `{"msg":"ok"}`); err != nil || out != "echo:ok" {
		t.Fatalf("plugin did not reuse unwound runtime: %q, %v", out, err)
	}
}

func TestDetachedRebuildWindowBoundsWaitAndErrorMessagesDistinguishTemporaryVsPermanent(t *testing.T) {
	withShortRestartGrace(t, 30*time.Millisecond, 20*time.Millisecond, 20*time.Millisecond)
	reg, _ := loadEcho(t)
	p := reg.Plugins()[0]

	// 1. Permanent refusal when plugin has no directory.
	savedDir := p.Dir
	p.mu.Lock()
	p.Dir = ""
	p.broken = true
	p.mu.Unlock()
	_, err := reg.Call(t.Context(), "echo", `{"msg":"hi"}`)
	if err == nil || !strings.Contains(err.Error(), "restart the harness") {
		t.Fatalf("no-dir err = %v, want permanent restart-the-harness message", err)
	}
	p.mu.Lock()
	p.Dir = savedDir
	p.mu.Unlock()

	// 2. Temporary refusal when leaked cap is reached.
	leakDone := make(chan callResult)
	leakWatch := watchRestart(p)
	p.mu.Lock()
	for range maxLeakedRuntimes {
		rt := moejs.NewRuntime(moejs.Options{MemoryLimit: DefaultMemoryLimit, DisableDynamicCode: true})
		t.Cleanup(func() { closeRuntime(rt) })
		p.noteLeaked(rt, leakDone)
	}
	p.mu.Unlock()
	_, err = reg.Call(t.Context(), "echo", `{"msg":"hi"}`)
	if err == nil || !strings.Contains(err.Error(), "retry") || strings.Contains(err.Error(), "restart the harness") {
		t.Fatalf("leaked-cap err = %v, want temporary retry message", err)
	}
	close(leakDone)
	for range maxLeakedRuntimes {
		expectRestartEvent(t, leakWatch, restartLeakedFreed, 2*time.Second)
	}

	// 3. Detached load that blocks forever clears detachBusy after deadline,
	//    and while in flight reports "rebuild in progress; retry".
	entered, _ := gateNextReload(t, p)
	watch := watchRestart(p)

	ctx, cancel := context.WithCancel(t.Context())
	first := make(chan error, 1)
	go func() {
		_, err := reg.Call(ctx, "echo", `{"msg":"hi"}`)
		first <- err
	}()
	<-entered
	cancel()
	if err := <-first; !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled call err = %v, want context.Canceled", err)
	}
	if !p.detachBusy() {
		t.Fatal("expected detachBusy while detached load is blocked")
	}
	_, err = reg.Call(t.Context(), "echo", `{"msg":"hi"}`)
	if err == nil || !strings.Contains(err.Error(), "rebuild in progress; retry") {
		t.Fatalf("detachBusy err = %v, want 'rebuild in progress; retry'", err)
	}

	expectRestartEvent(t, watch, restartFailed, 2*time.Second)
	if p.detachBusy() {
		t.Fatal("detachBusy stayed true after detached rebuild deadline")
	}
}

func TestTimeoutRespectsActiveFailedLoadBackoff(t *testing.T) {
	withShortRestartGrace(t, 60*time.Millisecond, 20*time.Millisecond, 500*time.Millisecond)
	reg, root, p := loadSlowPlugin(t)
	reg.CallTimeout = 25 * time.Millisecond
	loadAttempts := countLoadAttempts(reg)

	releaseCancel := make(chan struct{})
	cancelEntered := make(chan struct{})
	releaseTimeout := make(chan struct{})
	timeoutEntered := make(chan struct{})
	cleanupClose(t, releaseCancel, releaseTimeout)
	var callNum atomic.Int32
	reg.ModeGetter = func() string {
		if callNum.Add(1) == 1 {
			close(cancelEntered)
			<-releaseCancel
		} else {
			close(timeoutEntered)
			<-releaseTimeout
		}
		return "default"
	}

	// 1. Cancel call 1 past interruptGrace so pendingStop is parked.
	parkCancelledCall(t, reg, cancelEntered)

	// Replace entry so detached load fails at its 60ms deadline with a 500ms cooldown.
	writeEntry(t, root, "slow", "slow.js", `harness.getSession(); while (true) {}`)
	detachEntered, releaseDetach := gateNextReload(t, p)
	watch := watchRestart(p)

	ctxDetach, cancelDetach := context.WithCancel(t.Context())
	detachDone := make(chan error, 1)
	go func() {
		_, err := reg.Call(ctxDetach, "echo", `{"msg":"hi"}`)
		detachDone <- err
	}()
	<-detachEntered
	cancelDetach()
	if err := <-detachDone; !errors.Is(err, context.Canceled) {
		t.Fatalf("detached call err = %v, want context.Canceled", err)
	}

	// Unblock call 1 so it unwinds, then release the detached load so it fails at ~60ms.
	close(releaseCancel)
	for {
		if kind := <-watch; kind == restartLeakedFreed {
			break
		}
	}
	releaseDetach()

	// Call 2 times out at ~25ms and its 60ms interruptGrace expires at ~85ms,
	// strictly inside the detached failure's 500ms cooldown (~60ms..~560ms).
	if _, err := reg.Call(t.Context(), "slow", `{}`); err == nil {
		t.Fatal("call 2 unexpectedly succeeded")
	}
	expectRestartEvent(t, watch, restartFailed, time.Second)

	if got := loadAttempts.Load(); got != 1 {
		t.Fatalf("load attempts = %d, want 1 (post-timeout restart bypassed backoff)", got)
	}
	p.mu.Lock()
	broken := p.broken
	p.mu.Unlock()
	if !broken {
		t.Fatal("expected plugin to be marked broken when post-timeout restart deferred by backoff")
	}
}

func TestReusingUnwoundRuntimePreservesFailedLoadBackoff(t *testing.T) {
	withShortRestartGrace(t, 30*time.Millisecond, 20*time.Millisecond, 100*time.Millisecond)
	reg, root, p := loadSlowPlugin(t)
	reg.CallTimeout = 20 * time.Millisecond

	releaseCancel := make(chan struct{})
	cancelEntered := make(chan struct{})
	releaseTimeout := make(chan struct{})
	cleanupClose(t, releaseCancel, releaseTimeout)
	var callNum atomic.Int32
	reg.ModeGetter = func() string {
		if callNum.Add(1) == 1 {
			close(cancelEntered)
			<-releaseCancel
		} else {
			<-releaseTimeout
		}
		return "default"
	}
	loadAttempts := countLoadAttempts(reg)

	// 1. Cancel call 1 past interruptGrace so pendingStop is parked.
	parkCancelledCall(t, reg, cancelEntered)

	// 2. Break entry and trigger 4 failed rebuilds (4th failure -> 800ms cooldown).
	writeEntry(t, root, "slow", "slow.js", `harness.getSession(); throw new Error("broken");`)
	for range 4 {
		expireRestartBackoff(p)
		if _, err := reg.Call(t.Context(), "echo", `{"msg":"hi"}`); err == nil {
			t.Fatal("broken entry unexpectedly reloaded")
		}
	}
	if got := loadAttempts.Load(); got != 4 {
		t.Fatalf("load attempts = %d, want 4", got)
	}

	// 3. Let call 1 unwind so the next call reuses the old runtime.
	watch := watchRestart(p)
	close(releaseCancel)
	expectRestartEvent(t, watch, restartLeakedFreed, 2*time.Second)

	// 4. Time out a call on the reused runtime while cooldown is active.
	if _, err := reg.Call(t.Context(), "slow", `{}`); err == nil {
		t.Fatal("timed out call unexpectedly succeeded")
	}
	if got := loadAttempts.Load(); got != 4 {
		t.Fatalf("load attempts after timeout on reused runtime = %d, want 4", got)
	}
	p.mu.Lock()
	broken := p.broken
	p.mu.Unlock()
	if !broken {
		t.Fatal("expected plugin to be marked broken while failed-load cooldown is active")
	}
}
