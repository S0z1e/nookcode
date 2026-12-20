package plugins

import (
	"strings"
	"testing"
	"time"

	"github.com/MoeForge/moejs"
)

func TestRuntimeRebuildRejectsChangedRegistrations(t *testing.T) {
	reg, root := loadEcho(t)
	p := reg.Plugins()[0]
	writeEntry(t, root, "echo", "echo.js", strings.Replace(echoPlugin, "echo:", "reloaded:", 1))
	p.mu.Lock()
	reloaded := p.tryRestartLocked(t.Context())
	p.mu.Unlock()
	if !reloaded {
		t.Fatal("identical registrations could not be reloaded")
	}
	writeEntry(t, root, "echo", "echo.js", `harness.registerCommand("other", "different command", () => "other");`)
	p.mu.Lock()
	reloaded = p.tryRestartLocked(t.Context())
	p.mu.Unlock()
	if reloaded {
		t.Fatal("installed a runtime with missing registered handlers")
	}
	if out, err := reg.Call(t.Context(), "echo", `{"msg":"hi"}`); err != nil || out != "reloaded:hi" {
		t.Fatalf("previous registration is no longer callable: %q, %v", out, err)
	}
}

func TestRuntimeRebuildCountsFailuresAndStopsAtLeakedRuntimeLimit(t *testing.T) {
	reg, root := loadEcho(t)
	p := reg.Plugins()[0]
	writeEntry(t, root, "echo", "echo.js", "function {")
	p.mu.Lock()
	defer p.mu.Unlock()
	for range maxPluginRestarts {
		expireRestartBackoff(p)
		if p.tryRestartLocked(t.Context()) {
			t.Fatal("invalid plugin reloaded")
		}
	}
	if len(p.restartTimes) != 0 {
		t.Fatalf("failed reloads consumed %d successful-restart slots", len(p.restartTimes))
	}
	writeEntry(t, root, "echo", "echo.js", echoPlugin)
	// Failed initialization must not consume the successful-rebuild allowance.
	expireRestartBackoff(p)
	if !p.tryRestartLocked(t.Context()) {
		t.Fatal("failed reloads exhausted the successful restart budget")
	}
	if len(p.restartTimes) != 1 {
		t.Fatalf("successful restarts = %d, want 1", len(p.restartTimes))
	}
	// The leaked cap blocks only while those calls are still wedged.
	p.leaked = maxLeakedRuntimes
	if p.tryRestartLocked(t.Context()) {
		t.Fatal("reloaded with the maximum number of leaked runtimes")
	}
	if len(p.restartTimes) != 1 {
		t.Fatal("a leaked-cap refusal consumed a successful restart")
	}
	p.leaked--
	if !p.tryRestartLocked(t.Context()) {
		t.Fatal("reload did not recover when the leaked cap cleared")
	}
}

func TestRuntimeRebuildRegistrationMismatchDoesNotConsumeQuota(t *testing.T) {
	reg, root := loadEcho(t)
	p := reg.Plugins()[0]
	writeEntry(t, root, "echo", "echo.js", `harness.registerCommand("other", "different command", () => "other");`)
	p.mu.Lock()
	defer p.mu.Unlock()
	for range maxPluginRestarts {
		expireRestartBackoff(p)
		if p.tryRestartLocked(t.Context()) {
			t.Fatal("changed registrations were installed")
		}
	}
	if len(p.restartTimes) != 0 {
		t.Fatalf("registration mismatches consumed %d successful-restart slots", len(p.restartTimes))
	}
	writeEntry(t, root, "echo", "echo.js", echoPlugin)
	expireRestartBackoff(p)
	if !p.tryRestartLocked(t.Context()) {
		t.Fatal("registration mismatches exhausted the successful restart budget")
	}
}

func TestRuntimeRebuildSuccessfulQuotaIsIndependentOfFailures(t *testing.T) {
	reg, root := loadEcho(t)
	p := reg.Plugins()[0]
	p.mu.Lock()
	defer p.mu.Unlock()
	for range maxPluginRestarts {
		if !p.tryRestartLocked(t.Context()) {
			t.Fatal("identical plugin could not be rebuilt")
		}
	}
	if p.tryRestartLocked(t.Context()) {
		t.Fatal("successful rebuilds did not exhaust the restart budget")
	}
	writeEntry(t, root, "echo", "echo.js", "function {")
	// A failed attempt while the successful budget is spent still does not
	// count, and ageing the successful restarts out of the window restores it.
	if p.tryRestartLocked(t.Context()) {
		t.Fatal("invalid plugin reloaded inside a spent budget")
	}
	for i := range p.restartTimes {
		p.restartTimes[i] = time.Now().Add(-2 * pluginRestartWindow)
	}
	writeEntry(t, root, "echo", "echo.js", echoPlugin)
	if !p.tryRestartLocked(t.Context()) {
		t.Fatal("reload did not recover after the successful-restart window elapsed")
	}
	if len(p.restartTimes) != 1 {
		t.Fatalf("restarts in window = %d, want 1", len(p.restartTimes))
	}
}

func TestWedgedCallsRecoverWhenTheyUnwind(t *testing.T) {
	reg, _ := loadEcho(t)
	p := reg.Plugins()[0]
	done := make(chan callResult)
	abandoned := make([]*moejs.Runtime, 0, maxLeakedRuntimes)
	p.mu.Lock()
	for range maxLeakedRuntimes {
		rt := moejs.NewRuntime(moejs.Options{MemoryLimit: DefaultMemoryLimit, DisableDynamicCode: true})
		t.Cleanup(func() { closeRuntime(rt) })
		abandoned = append(abandoned, rt)
		p.noteLeaked(rt, done)
	}
	if p.tryRestartLocked(t.Context()) {
		p.mu.Unlock()
		t.Fatal("reloaded while four calls were still wedged")
	}
	p.broken = true
	before := p.rt
	p.mu.Unlock()
	watch := watchRestart(p)
	close(done)
	for range maxLeakedRuntimes {
		expectRestartEvent(t, watch, restartLeakedFreed, 2*time.Second)
	}
	if p.leakedCount() != 0 {
		t.Fatalf("leaked = %d after unwind, want 0", p.leakedCount())
	}
	for _, rt := range abandoned {
		if rt == before {
			t.Fatal("abandoned runtime is the installed runtime")
		}
	}
	// Age every successful restart out of the window. Recovery must clear broken
	// itself when the next call asks for the runtime.
	p.mu.Lock()
	for range maxPluginRestarts {
		p.restartTimes = append(p.restartTimes, time.Now().Add(-2*pluginRestartWindow))
	}
	p.mu.Unlock()
	if out, err := reg.Call(t.Context(), "echo", `{"msg":"back"}`); err != nil || out != "echo:back" {
		t.Fatalf("plugin not callable after wedge recovery: %q, %v", out, err)
	}
	p.mu.Lock()
	recovered := !p.broken && p.rt != before && len(p.restartTimes) == 1
	p.mu.Unlock()
	if !recovered {
		t.Fatal("ensureReadyLocked did not replace the runtime and clear broken")
	}
}
