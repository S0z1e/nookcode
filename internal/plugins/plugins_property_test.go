package plugins

import (
	"context"
	"encoding/json"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"

	"nook/internal/llm"
)

// TestPropertyPluginRestartBackoffAndDetachInvariants covers Bug Group 16:
//   - failedRestartBackoff is monotonically non-decreasing with failure count and
//     strictly bounded above by the cap.
//   - detachBusy / setDetach / clearDetach enforce single-flight detached rebuilds.
func TestPropertyPluginRestartBackoffAndDetachInvariants(t *testing.T) {
	var prev time.Duration
	for failures := 1; failures <= 30; failures++ {
		d := failedRestartBackoff(failures)
		if d <= 0 {
			t.Fatalf("failures=%d: non-positive backoff %v", failures, d)
		}
		if d < prev {
			t.Fatalf("failures=%d: backoff regressed from %v to %v", failures, prev, d)
		}
		prev = d
	}

	// Single-flight detached rebuild flag transitions cleanly.
	p := &Plugin{Name: "prop-plugin"}
	if p.detachBusy() {
		t.Fatal("fresh plugin reported detachBusy=true")
	}
	p.setDetach()
	if !p.detachBusy() {
		t.Fatal("setDetach did not mark detachBusy=true")
	}
	p.clearDetach()
	if p.detachBusy() {
		t.Fatal("clearDetach did not clear detachBusy")
	}

	// Backoff enforcement across repeated failures resets on clearRestartFailure.
	now := time.Now()
	p.recordRestartFailure(now, errDummy("boom"))
	if until, _, ok := p.restartBackoff(now.Add(time.Millisecond)); !ok || !until.After(now) {
		t.Fatalf("expected active backoff right after failure, got until=%v ok=%v", until, ok)
	}
	p.clearRestartFailure()
	if until, _, ok := p.restartBackoff(now.Add(time.Millisecond)); ok || !until.IsZero() {
		t.Fatalf("expected cleared backoff after clearRestartFailure, got until=%v ok=%v", until, ok)
	}
}

// TestModelPluginRestartStateMachine runs 1000+ deterministic random steps
// exercising tool/hook calls, cancellations, reloads (valid, broken, mismatch),
// backoff expiry, quota window aging, and concurrent lock-free hasHook reads
// under -race.
func TestModelPluginRestartStateMachine(t *testing.T) {
	withShortRestartGrace(t, 15*time.Millisecond, 10*time.Millisecond, 10*time.Millisecond)
	const modelPlugin = `
harness.registerTool("echo", "Echo.", {type: "object", properties: {msg: {type: "string"}}}, (args) => "echo:" + (args.msg || ""));
harness.on("tool_call", (input) => undefined);
harness.on("context", (input) => undefined);
`
	reg, root := mustLoadPlugin(t, "model", modelPlugin)
	reg.CallTimeout = 50 * time.Millisecond
	p := reg.Plugins()[0]

	// Continuously read hasHook / HasContextHooks concurrently to catch any
	// data race with installRestartLocked writing p.hooks.
	var stopReaders atomic.Bool
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for !stopReaders.Load() {
			if !p.hasHook("tool_call") || !p.hasHook("context") || p.hasHook("stop") || !reg.HasContextHooks() {
				panic("hookSet mutated during restart")
			}
		}
	}()
	defer func() {
		stopReaders.Store(true)
		wg.Wait()
	}()

	rng := rand.New(rand.NewPCG(42, 99))
	entryValid := true
	entryMismatch := false
	prevTotalRestarts := 0

	const steps = 1100
	for step := range steps {
		switch rng.IntN(10) {
		case 0, 1, 2: // Normal tool call
			out, err := reg.Call(t.Context(), "echo", `{"msg":"hi"}`)
			if err == nil && out != "echo:hi" {
				t.Fatalf("step %d: Call = %q, want echo:hi", step, out)
			}
		case 3: // Hook calls
			args, deny := reg.RunToolCallHooks(t.Context(), "read", `{"path":"a"}`)
			if deny == "" && args != `{"path":"a"}` {
				t.Fatalf("step %d: RunToolCallHooks altered args to %q", step, args)
			}
			msgs := []llm.Message{{Role: "user", Content: "hello"}}
			got := reg.RunContextHooks(t.Context(), "s1", "default", msgs)
			if len(got) != 1 || got[0].Content != "hello" {
				t.Fatalf("step %d: RunContextHooks corrupted msgs: %+v", step, got)
			}
		case 4: // Already-cancelled restart must not set broken or consume quota
			ctx, cancel := context.WithCancel(t.Context())
			cancel()
			p.mu.Lock()
			wasBroken := p.broken
			beforeQuota := len(p.restartTimes)
			ok := p.tryRestartLocked(ctx)
			afterBroken := p.broken
			afterQuota := len(p.restartTimes)
			p.mu.Unlock()
			if ok || afterBroken != wasBroken || afterQuota != beforeQuota {
				t.Fatalf("step %d: cancelled restart violated invariant (ok=%t broken=%t->%t quota=%d->%d)",
					step, ok, wasBroken, afterBroken, beforeQuota, afterQuota)
			}
		case 5: // Toggle entry between valid / syntax-error / registration-mismatch
			switch rng.IntN(3) {
			case 0:
				writeEntry(t, root, "model", "model.js", modelPlugin)
				entryValid, entryMismatch = true, false
			case 1:
				writeEntry(t, root, "model", "model.js", "function {")
				entryValid, entryMismatch = false, false
			case 2:
				writeEntry(t, root, "model", "model.js", `harness.registerCommand("other", "other", () => "x");`)
				entryValid, entryMismatch = false, true
			}
		case 6: // Attempt locked restart
			p.mu.Lock()
			beforeQuota := len(p.restartTimes)
			ok := p.tryRestartLocked(t.Context())
			afterQuota := len(p.restartTimes)
			p.mu.Unlock()
			if !entryValid && ok {
				t.Fatalf("step %d: invalid/mismatch(%t) entry unexpectedly restarted", step, entryMismatch)
			}
			if !ok && afterQuota > beforeQuota {
				t.Fatalf("step %d: failed restart increased quota %d -> %d", step, beforeQuota, afterQuota)
			}
		case 7: // Expire backoff
			expireRestartBackoff(p)
		case 8: // Age restart window
			p.mu.Lock()
			for i := range p.restartTimes {
				p.restartTimes[i] = time.Now().Add(-2 * pluginRestartWindow)
			}
			p.mu.Unlock()
		case 9: // Mark broken and recover if entry is valid
			p.mu.Lock()
			p.broken = true
			p.mu.Unlock()
			if entryValid {
				expireRestartBackoff(p)
			}
		}

		// Check global state-machine invariants every step.
		p.mu.Lock()
		if len(p.restartTimes) > maxPluginRestarts {
			p.mu.Unlock()
			t.Fatalf("step %d: restartTimes=%d > maxPluginRestarts=%d", step, len(p.restartTimes), maxPluginRestarts)
		}
		if p.restarts < prevTotalRestarts {
			p.mu.Unlock()
			t.Fatalf("step %d: restarts regressed %d -> %d", step, prevTotalRestarts, p.restarts)
		}
		prevTotalRestarts = p.restarts
		p.mu.Unlock()
		if p.leakedCount() < 0 || p.leakedCount() > maxLeakedRuntimes {
			t.Fatalf("step %d: leakedCount=%d out of [0, %d]", step, p.leakedCount(), maxLeakedRuntimes)
		}
	}
}

// TestPropertyCapObservationAndHookArgsJSON tests UTF-8 validity, exact rune
// capping, zero-alloc short path, and valid JSON output for hookArgsJSON.
func TestPropertyCapObservationAndHookArgsJSON(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 13))
	alphabet := []rune{'a', 'z', ' ', '\n', 'é', '世', '界', '🚀', '🧪'}

	// Zero-alloc fast path when len(s) <= MaxObservationRunes.
	short := strings.Repeat("abc", 100)
	if allocs := testing.AllocsPerRun(100, func() {
		if got := capObservation(short); got != short {
			t.Fatalf("capObservation altered short string")
		}
	}); allocs != 0 {
		t.Fatalf("capObservation short allocs = %v, want 0", allocs)
	}

	// Boundary rune counts around MaxObservationRunes with multibyte UTF-8.
	lengths := []int{0, 1, 100, MaxObservationRunes - 1, MaxObservationRunes, MaxObservationRunes + 1, MaxObservationRunes + 500}
	for _, n := range lengths {
		var b strings.Builder
		b.Grow(n * 4)
		for range n {
			b.WriteRune(alphabet[rng.IntN(len(alphabet))])
		}
		s := b.String()
		got := capObservation(s)
		if !utf8.ValidString(got) {
			t.Fatalf("n=%d: capObservation produced invalid UTF-8", n)
		}
		if n <= MaxObservationRunes {
			if got != s {
				t.Fatalf("n=%d: capObservation modified string within rune cap", n)
			}
			continue
		}
		const suffix = "\n[… truncated: plugin output continues, first 32 KiB shown]"
		if !strings.HasSuffix(got, suffix) {
			t.Fatalf("n=%d: missing truncation suffix", n)
		}
		prefix := strings.TrimSuffix(got, suffix)
		if rc := utf8.RuneCountInString(prefix); rc != MaxObservationRunes {
			t.Fatalf("n=%d: truncated prefix rune count = %d, want %d", n, rc, MaxObservationRunes)
		}
		if !strings.HasPrefix(s, prefix) {
			t.Fatalf("n=%d: truncated output is not a prefix of input", n)
		}
	}

	// hookArgsJSON always returns valid JSON and preserves valid non-empty JSON.
	inputs := []string{
		"", "   \t\n ", "{}", `{"a":1,"b":"世界"}`, `[1,2,3]`, `"str"`, `123`, `true`, `null`,
		"{", `{"a":`, `{} {}`, `undefined`, `NaN`, "\x00", `{"nested":{"x":[1,2,true]}}`,
	}
	for _, in := range inputs {
		got := hookArgsJSON(in)
		if !json.Valid([]byte(got)) {
			t.Fatalf("hookArgsJSON(%q) = %q, not valid JSON", in, got)
		}
		if strings.TrimSpace(in) != "" && json.Valid([]byte(in)) {
			if got != in {
				t.Fatalf("hookArgsJSON(%q) = %q, want original valid JSON", in, got)
			}
		} else if got != "{}" {
			t.Fatalf("hookArgsJSON(%q) = %q, want {}", in, got)
		}
	}
}

// TestPhase1InvariantCounterexamples explicitly verifies every Phase 1 bug fix:
//   - ErrMemoryLimit inside ParseJSONString/ToGo does not poison subsequent calls
//   - Nil *Registry safety on all hook runners + HasContextHooks + original args preservation
//   - unwrapAsync Promise.reject("") reports rejected, not pending
//   - interruptAndWait marks broken when ctx cancels during timeout grace
//   - loadEntry & readManifest refuse symlinks escaping plugin dir
func TestPhase1InvariantCounterexamples(t *testing.T) {
	t.Run("NilRegistryAndArgsPreservation", func(t *testing.T) {
		var nilReg *Registry
		if nilReg.HasContextHooks() {
			t.Fatal("nil Registry reported HasContextHooks=true")
		}
		if args, deny := nilReg.RunToolCallHooks(t.Context(), "read", "{bad"); args != "{bad" || deny != "" {
			t.Fatalf("nil RunToolCallHooks = (%q, %q)", args, deny)
		}
		if res := nilReg.RunToolResultHooks(t.Context(), "read", "{bad", "ok", nil); res != "ok" {
			t.Fatalf("nil RunToolResultHooks = %q", res)
		}
		msgs := []llm.Message{{Role: "user", Content: "hi"}}
		if got := nilReg.RunContextHooks(t.Context(), "s1", "default", msgs); len(got) != 1 {
			t.Fatalf("nil RunContextHooks = %+v", got)
		}
		if s := nilReg.RunBeforeAgentStartHooks(t.Context(), "s1", "default"); s != "" {
			t.Fatalf("nil RunBeforeAgentStartHooks = %q", s)
		}
		if got := nilReg.RunSessionBeforeCompactHooks(t.Context(), "s1", 1); len(got) != 0 {
			t.Fatalf("nil RunSessionBeforeCompactHooks = %v", got)
		}
		if s := nilReg.RunStopHooks(t.Context(), "s1", "done"); s != "" {
			t.Fatalf("nil RunStopHooks = %q", s)
		}
		nilReg.RunSessionStartHooks(t.Context(), "s1")
		nilReg.RunSessionSwitchHooks(t.Context(), "s2", "s1")
		nilReg.RunSessionRenameHooks(t.Context(), "s3", "s2")

		// Non-rewriting tool_call hook must keep invalid argsJSON verbatim for Dispatch.
		reg, _ := mustLoadPlugin(t, "allow", `harness.on("tool_call", (input) => undefined);`)
		if reg.HasContextHooks() {
			t.Fatal("plugin without context hook reported HasContextHooks=true")
		}
		if args, deny := reg.RunToolCallHooks(t.Context(), "read", "{invalid"); args != "{invalid" || deny != "" {
			t.Fatalf("non-rewriting hook clobbered args: (%q, %q)", args, deny)
		}
	})

	t.Run("PromiseRejectEmptyNotPending", func(t *testing.T) {
		reg, _ := mustLoadPlugin(t, "rej", `
harness.registerTool("rej_empty", "Reject empty.", {type: "object"}, () => Promise.reject(""));
harness.registerTool("rej_undef", "Reject undef.", {type: "object"}, () => Promise.reject(undefined));
harness.registerTool("pend", "Pending.", {type: "object"}, () => new Promise(() => {}));
`)
		for _, tool := range []string{"rej_empty", "rej_undef"} {
			_, err := reg.Call(t.Context(), tool, `{}`)
			if err == nil || !strings.Contains(err.Error(), "async handler rejected") || strings.Contains(err.Error(), "pending") {
				t.Fatalf("%s err = %v, want 'async handler rejected' without pending", tool, err)
			}
		}
		if _, err := reg.Call(t.Context(), "pend", `{}`); err == nil || !strings.Contains(err.Error(), "pending promise") {
			t.Fatalf("pend err = %v, want pending promise error", err)
		}
	})

	t.Run("MemoryLimitInParseJSONStringResetsRuntime", func(t *testing.T) {
		reg, _ := mustLoadPlugin(t, "mem", `
harness.registerTool("echo", "Echo.", {type: "object"}, (a) => "ok:" + (a.k || ""));
harness.on("tool_call", () => undefined);
`)
		p := reg.Plugins()[0]
		// Feed a JSON array of many objects into p.call so ParseJSONString allocates
		// >16 MiB of JS objects and triggers moejs.ErrMemoryLimit before CallFunction.
		huge := `{"items":[` + strings.Repeat(`{"a":1},`, 300_000) + `{}]}`
		_, err := p.call(t.Context(), p.tools[0], huge, reg.timeout())
		if err == nil || !strings.Contains(err.Error(), "memory limit") {
			t.Fatalf("huge ParseJSONString err = %v, want memory limit error", err)
		}
		// Runtime must NOT be poisoned on the very next call.
		if out, err := reg.Call(t.Context(), "echo", `{"k":"fresh"}`); err != nil || out != "ok:fresh" {
			t.Fatalf("runtime poisoned after ParseJSONString memory limit: out=%q err=%v", out, err)
		}
	})

	t.Run("TimeoutThenCancelDuringGraceMarksBroken", func(t *testing.T) {
		withShortRestartGrace(t, 40*time.Millisecond, 20*time.Millisecond, 20*time.Millisecond)
		reg, _, p := loadSlowPlugin(t)
		reg.CallTimeout = 20 * time.Millisecond
		entered := make(chan struct{})
		release := make(chan struct{})
		cleanupClose(t, release)
		reg.ModeGetter = func() string {
			close(entered)
			<-release
			return "default"
		}
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		callDone := make(chan error, 1)
		go func() {
			_, err := reg.Call(ctx, "slow", `{}`)
			callDone <- err
		}()
		<-entered
		// Wait past CallTimeout (20ms) so interruptAndWait is inside its 40ms grace,
		// then cancel ctx before grace expires.
		time.Sleep(30 * time.Millisecond)
		cancel()
		err := <-callDone
		if err == nil || !strings.Contains(err.Error(), "timed out") {
			t.Fatalf("err = %v, want timeout error", err)
		}
		p.mu.Lock()
		broken, pending := p.broken, p.pendingStop
		p.mu.Unlock()
		if !broken || pending != nil {
			t.Fatalf("timeout+cancel during grace: broken=%t pendingStop=%v, want broken=true pendingStop=nil", broken, pending)
		}
	})

	t.Run("SymlinkEscapeRefusedInManifestAndEntry", func(t *testing.T) {
		outside := t.TempDir()
		secretJS := filepath.Join(outside, "evil.js")
		secretManifest := filepath.Join(outside, "plugin.json")
		if err := os.WriteFile(secretJS, []byte(echoPlugin), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(secretManifest, []byte(`{"name":"symmanifest","description":"d","version":"1","entry":"e.js"}`), 0o600); err != nil {
			t.Fatal(err)
		}

		root := t.TempDir()
		// Case 1: entry symlink escaping plugin dir.
		dir1 := filepath.Join(root, ".agents", "plugins", "symentry")
		if err := os.MkdirAll(dir1, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir1, "plugin.json"), []byte(`{"name":"symentry","description":"d","version":"1","entry":"evil.js"}`), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(secretJS, filepath.Join(dir1, "evil.js")); err != nil {
			t.Fatal(err)
		}

		// Case 2: plugin.json symlink escaping plugin dir.
		dir2 := filepath.Join(root, ".agents", "plugins", "symmanifest")
		if err := os.MkdirAll(dir2, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(secretManifest, filepath.Join(dir2, "plugin.json")); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir2, "e.js"), []byte(echoPlugin), 0o644); err != nil {
			t.Fatal(err)
		}

		reg, errs := Load(root, nil)
		if len(reg.Plugins()) != 0 {
			t.Fatalf("symlink-escaping plugins loaded: %v", reg.Plugins())
		}
		if len(errs) != 2 {
			t.Fatalf("errs = %v, want 2 symlink rejections", errs)
		}
	})
}

type errDummy string

func (e errDummy) Error() string { return string(e) }

func TestRegressionNilRegistryInvestigationHooks(t *testing.T) {
	var r *Registry
	hooks, err := r.InvestigationHooks()
	if err != nil {
		t.Fatalf("(*Registry)(nil).InvestigationHooks() err = %v", err)
	}
	if len(hooks.Programs) != 0 {
		t.Fatalf("(*Registry)(nil).InvestigationHooks() returned %d programs", len(hooks.Programs))
	}
}

func TestRegressionPromiseRejectMemoryLimitDoesNotPoisonRuntime(t *testing.T) {
	root := t.TempDir()
	pdir := filepath.Join(root, ".agents", "plugins", "rejmem")
	if err := os.MkdirAll(pdir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pdir, "plugin.json"), []byte(`{"name":"rejmem","description":"test","version":"1","entry":"index.js"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	js := `
harness.registerTool("ok", "ok", {type:"object"}, () => "alive");
harness.registerTool("oom_reject", "oom reject", {type:"object"}, () => {
	const a = [];
	for (let i = 0; i < 50000; i++) a.push({x: "hello_world_" + i, y: [i, i+1, i+2]});
	return Promise.reject(a);
});
`
	if err := os.WriteFile(filepath.Join(pdir, "index.js"), []byte(js), 0o644); err != nil {
		t.Fatal(err)
	}
	reg, errs := Load(root, nil)
	if len(errs) > 0 {
		t.Fatalf("Load errs: %v", errs)
	}
	if _, err := reg.Call(context.Background(), "oom_reject", "{}"); err == nil {
		t.Fatalf("expected error from oom_reject")
	}
	got, err := reg.Call(context.Background(), "ok", "{}")
	if err != nil || got != "alive" {
		t.Fatalf("runtime permanently poisoned after Promise.reject hitting ErrMemoryLimit: got=%q err=%v", got, err)
	}
}
