package app

import (
	"context"
	"sync"
	"testing"

	"nook/internal/agent"
	"nook/internal/config"
	"nook/internal/tools"
)

// ReloadPlugins, SetTeamMode, SwitchModel and snapshot readers race
// each other through the public API; appMu plus the Executor plugin
// snapshot must keep -race clean without the RPC workControl
// serialization the official entry points happen to provide.
func TestAppConcurrentReloadTeamSwitchReaders(t *testing.T) {
	home := t.TempDir()
	root := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("NOOK_PLUGINS", "1")
	t.Setenv("KEY_A", "key-a")
	t.Setenv("KEY_B", "key-b")
	writeAppTestPlugin(t, root, "alpha", `harness.registerTool("alpha_tool", "Alpha helper.", {type: "object"}, () => "alpha");`)
	writeSwitchConfig(t, root)

	deferOn := true
	a := &App{
		Root:             root,
		WorkspaceTrusted: true,
		baseSystem:       "BASE SYSTEM",
		Cfg: &agent.Config{
			Exec:   &tools.Executor{Root: root},
			System: "BASE SYSTEM",
		},
	}
	// Load the switch config the same way Setup would, without a
	// full Setup: ReloadPlugins needs Config, SwitchModel too.
	cfg, err := config.LoadForTrust(root, true)
	if err != nil {
		t.Fatal(err)
	}
	cfg.DeferredTools = &deferOn
	a.Config = cfg
	if _, _, _, err := a.SwitchModel("", "a1"); err != nil {
		t.Fatal(err)
	}

	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(n int) {
			defer wg.Done()
			for j := 0; j < 25; j++ {
				a.ReloadPlugins(context.Background())
				a.SetTeamMode(j%2 == 0)
				if _, _, _, err := a.SwitchModel("", "a1"); err != nil {
					t.Error(err)
					return
				}
				_ = a.PluginRegistry()
				_ = a.AllTools()
				_ = a.ToolMode()
				_ = a.TeamMode()
				_ = a.ContextLimitSnapshot()
				_ = a.StatusSnapshot()
				_ = a.Cfg.Exec.PluginsSnapshot()
				if _, ok := a.FindModel("b1"); !ok {
					t.Error("FindModel(b1) lost")
					return
				}
			}
		}(i)
	}
	wg.Wait()
	// Team tools appear at most once however the toggles interleaved.
	a.SetTeamMode(true)
	count := 0
	for _, d := range a.AllTools() {
		if isTeamToolName(d.Function.Name) {
			count++
		}
	}
	if count != len(tools.TeamToolDefs()) {
		t.Fatalf("team tools = %d, want %d", count, len(tools.TeamToolDefs()))
	}
}
