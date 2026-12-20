package plugins

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

const echoPlugin = `harness.registerTool("echo", "Echo back the message.", {type: "object", properties: {msg: {type: "string"}}, required: ["msg"]}, (args) => "echo:" + args.msg);`

const slowPlugin = `
harness.registerTool("slow", "Wait for mode.", {type: "object", properties: {}}, () => harness.getMode());
harness.registerTool("echo", "Echo.", {type: "object", properties: {msg: {type: "string"}}, required: ["msg"]}, (args) => "echo:" + args.msg);
`

type testRestartObserver struct {
	mu        sync.Mutex
	gate      func()
	ready     func()
	observers []chan restartKind
}

func (o *testRestartObserver) beforeLoad() {
	o.mu.Lock()
	gate := o.gate
	o.mu.Unlock()
	if gate != nil {
		gate()
	}
}

func (o *testRestartObserver) beforeInstall() {
	o.mu.Lock()
	ready := o.ready
	o.mu.Unlock()
	if ready != nil {
		ready()
	}
}

func (o *testRestartObserver) onEvent(kind restartKind) {
	o.mu.Lock()
	defer o.mu.Unlock()
	kept := o.observers[:0]
	for _, ch := range o.observers {
		select {
		case ch <- kind:
			kept = append(kept, ch)
		default:
		}
	}
	o.observers = kept
}

func ensureTestObserver(p *Plugin) *testRestartObserver {
	if obs, ok := p.restartObserver.(*testRestartObserver); ok && obs != nil {
		return obs
	}
	obs := &testRestartObserver{}
	p.restartObserver = obs
	return obs
}

func (p *Plugin) tryRestartLocked(ctx context.Context) bool {
	return p.restartLocked(ctx) == nil
}

func expireRestartBackoff(p *Plugin) {
	p.detachMu.Lock()
	p.nextRestartAt = time.Time{}
	p.detachMu.Unlock()
}

func watchRestart(p *Plugin) <-chan restartKind {
	obs := ensureTestObserver(p)
	ch := make(chan restartKind, maxLeakedRuntimes*2)
	obs.mu.Lock()
	obs.observers = append(obs.observers, ch)
	obs.mu.Unlock()
	return ch
}

// withShortRestartGrace atomically swaps restart grace/backoff durations for
// fast, race-free tests and restores prior values via t.Cleanup.
func withShortRestartGrace(t *testing.T, grace, stopGrace, baseBackoff time.Duration) {
	t.Helper()
	prevGrace := interruptGraceOverride.Swap(int64(grace))
	prevStop := reloadStopGraceOverride.Swap(int64(stopGrace))
	prevBackoff := failedRestartBaseBackoffOverride.Swap(int64(baseBackoff))
	t.Cleanup(func() {
		interruptGraceOverride.Store(prevGrace)
		reloadStopGraceOverride.Store(prevStop)
		failedRestartBaseBackoffOverride.Store(prevBackoff)
	})
}

func writePlugin(t *testing.T, root, name, manifest, entry, src string) string {
	t.Helper()
	dir := filepath.Join(root, ".agents", "plugins", name)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if manifest == "" {
		manifest = fmt.Sprintf(`{"name": %q, "description": "test plugin", "version": "0.1.0", "entry": %q}`, name, entry)
	}
	if err := os.WriteFile(filepath.Join(dir, "plugin.json"), []byte(manifest), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, entry), []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

func writeEntry(t *testing.T, root, name, file, src string) {
	t.Helper()
	entry := filepath.Join(root, ".agents", "plugins", name, file)
	if err := os.WriteFile(entry, []byte(src), 0o600); err != nil {
		t.Fatal(err)
	}
}

func loadEcho(t *testing.T) (*Registry, string) {
	t.Helper()
	return mustLoadPlugin(t, "echo", echoPlugin)
}

func loadSlowPlugin(t *testing.T) (*Registry, string, *Plugin) {
	t.Helper()
	reg, root := mustLoadPlugin(t, "slow", slowPlugin)
	return reg, root, reg.Plugins()[0]
}

func mustLoadPlugin(t *testing.T, name, src string) (*Registry, string) {
	t.Helper()
	root := t.TempDir()
	writePlugin(t, root, name, "", name+".js", src)
	reg, errs := Load(root, nil)
	if len(errs) != 0 {
		t.Fatalf("load errors: %v", errs)
	}
	return reg, root
}

func cleanupClose(t *testing.T, chs ...chan struct{}) {
	t.Helper()
	t.Cleanup(func() {
		for _, ch := range chs {
			select {
			case <-ch:
			default:
				close(ch)
			}
		}
	})
}

func parkCancelledCall(t *testing.T, reg *Registry, entered <-chan struct{}) {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	callDone := make(chan error, 1)
	go func() {
		_, err := reg.Call(ctx, "slow", `{}`)
		callDone <- err
	}()
	select {
	case <-entered:
	case <-time.After(2 * time.Second):
		t.Fatal("tool did not reach host call")
	}
	cancel()
	select {
	case err := <-callDone:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("cancel err = %v, want context.Canceled", err)
		}
	case <-time.After(getInterruptGrace() + 2*time.Second):
		t.Fatal("cancelled call did not return after grace period")
	}
}

func gateNextReload(t *testing.T, p *Plugin) (entered <-chan struct{}, release func()) {
	t.Helper()
	ent := make(chan struct{})
	rel := make(chan struct{})
	var entOnce, relOnce sync.Once
	obs := ensureTestObserver(p)
	obs.mu.Lock()
	obs.gate = func() {
		entOnce.Do(func() { close(ent) })
		<-rel
	}
	obs.mu.Unlock()
	unlock := func() {
		obs.mu.Lock()
		obs.gate = nil
		obs.mu.Unlock()
		relOnce.Do(func() { close(rel) })
	}
	t.Cleanup(unlock)
	return ent, unlock
}

func expectRestartEvent(t *testing.T, watch <-chan restartKind, want restartKind, timeout time.Duration) {
	t.Helper()
	select {
	case kind := <-watch:
		if kind != want {
			t.Fatalf("restart event = %v, want %v", kind, want)
		}
	case <-time.After(timeout):
		t.Fatalf("timed out waiting for restart event %v", want)
	}
}

func countLoadAttempts(reg *Registry) *atomic.Int32 {
	var attempts atomic.Int32
	reg.SessionGetter = func() string {
		attempts.Add(1)
		return "s1"
	}
	return &attempts
}
