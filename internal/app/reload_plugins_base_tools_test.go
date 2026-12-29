package app

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"nook/internal/agent"
	"nook/internal/config"
	"nook/internal/llm"
	"nook/internal/tools"
)

func TestReloadPluginsGoesThroughSetBaseToolsAndPreservesSearchedAndTeam(t *testing.T) {
	home := t.TempDir()
	root := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("NOOK_PLUGINS", "1")

	writeAppTestPlugin(t, root, "px", `
harness.registerTool("plugin_x_deferred", "Plugin X deferred tool.", {type: "object"}, () => "xd");
harness.registerTool("plugin_x_eager", "Plugin X eager tool.", {type: "object"}, () => "xe");
`)

	deferOn := true
	mountOn := true
	a := &App{
		Root:             root,
		WorkspaceTrusted: true,
		Config:           &config.File{DeferredTools: &deferOn, EagerTools: []string{"plugin_x_eager", "plugin_y_eager"}},
		baseSystem:       "BASE SYSTEM",
		Cfg: &agent.Config{
			Exec:               &tools.Executor{Root: root},
			System:             "BASE SYSTEM",
			MountSearchedTools: &mountOn,
		},
	}
	a.SetTeamMode(true)
	a.ReloadPlugins(context.Background())

	if !hasTool(a.Cfg.Tools, "plugin_x_eager") {
		t.Fatal("precondition: plugin_x_eager missing from initial Cfg.Tools")
	}
	if !hasTool(a.Cfg.DeferredTools, "plugin_x_deferred") || hasTool(a.Cfg.Tools, "plugin_x_deferred") {
		t.Fatalf("precondition: plugin_x_deferred should be deferred and unmounted: deferred=%v tools=%v", a.Cfg.DeferredTools, a.Cfg.Tools)
	}

	// Pick a stable deferred builtin that survives plugin X removal and reload.
	persistTool := ""
	for _, d := range a.Cfg.DeferredTools {
		if d.Function.Name == "webfetch" {
			persistTool = d.Function.Name
			break
		}
	}
	if persistTool == "" {
		for _, d := range a.Cfg.DeferredTools {
			if len(d.Function.Name) > 8 && d.Function.Name[:7] != "plugin_" {
				persistTool = d.Function.Name
				break
			}
		}
	}
	if persistTool == "" {
		t.Fatalf("no persistent deferred tool found in %+v", a.Cfg.DeferredTools)
	}

	searchHistory := func(names ...string) []llm.Message {
		var msgs []llm.Message
		for i, name := range names {
			id := string(rune('a' + i))
			msgs = append(msgs,
				llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: id, Type: "function", Function: llm.FunctionCall{Name: tools.ToolSearchTool, Arguments: `{"query":"x"}`}}}},
				llm.Message{Role: "tool", ToolCallID: id, Content: reloadPluginSearchJSON(t, name)},
			)
		}
		return msgs
	}

	a.Cfg.RestoreSearchedTools(searchHistory("plugin_x_deferred", persistTool))
	if !hasTool(a.Cfg.Tools, "plugin_x_deferred") || !hasTool(a.Cfg.Tools, persistTool) {
		t.Fatalf("precondition: searched deferred tools not mounted: %v", reloadToolNames(a.Cfg.Tools))
	}

	// Swap plugin X out for plugin Y and reload.
	if err := os.RemoveAll(filepath.Join(root, ".agents", "plugins", "px")); err != nil {
		t.Fatal(err)
	}
	writeAppTestPlugin(t, root, "py", `
harness.registerTool("plugin_y_deferred", "Plugin Y deferred tool.", {type: "object"}, () => "yd");
harness.registerTool("plugin_y_eager", "Plugin Y eager tool.", {type: "object"}, () => "ye");
`)
	a.ReloadPlugins(context.Background())

	toolsNow := a.Cfg.Tools
	if hasTool(toolsNow, "plugin_x_eager") || hasTool(toolsNow, "plugin_x_deferred") {
		t.Fatalf("removed plugin X tools still in Cfg.Tools after ReloadPlugins: %v", reloadToolNames(toolsNow))
	}
	if !hasTool(toolsNow, "plugin_y_eager") {
		t.Fatalf("new plugin Y eager tool missing from Cfg.Tools after SetBaseTools: %v", reloadToolNames(toolsNow))
	}
	if !hasTool(toolsNow, persistTool) {
		t.Fatalf("still-available searched deferred tool %q lost during ReloadPlugins", persistTool)
	}
	if hasTool(toolsNow, "plugin_y_deferred") {
		t.Fatal("unsearched plugin_y_deferred mounted prematurely")
	}
	for _, td := range tools.TeamToolDefs() {
		if !hasTool(toolsNow, td.Function.Name) {
			t.Fatalf("team tool %q lost during ReloadPlugins", td.Function.Name)
		}
	}

	// Trigger a later rebuild from baseTools (new tool_search + re-applying base)
	// to prove baseTools itself is fresh and c.Tools == baseTools U searchedDeferred.
	a.Cfg.RestoreSearchedTools(searchHistory(persistTool, "plugin_y_deferred"))
	toolsAfterRebuild := a.Cfg.Tools
	if hasTool(toolsAfterRebuild, "plugin_x_eager") || hasTool(toolsAfterRebuild, "plugin_x_deferred") {
		t.Fatalf("stale baseTools resurrected plugin X tool on rebuild: %v", reloadToolNames(toolsAfterRebuild))
	}
	for _, want := range []string{"plugin_y_eager", "plugin_y_deferred", persistTool} {
		if !hasTool(toolsAfterRebuild, want) {
			t.Fatalf("%s missing after subsequent rebuild: %v", want, reloadToolNames(toolsAfterRebuild))
		}
	}
	for _, td := range tools.TeamToolDefs() {
		if !hasTool(toolsAfterRebuild, td.Function.Name) {
			t.Fatalf("team tool %q lost after rebuild", td.Function.Name)
		}
	}

	// Exact consistency: c.Tools is baseTools (a.allTools) in order, followed by
	// any remaining searched deferred tools in DeferredTools order, no duplicates.
	var wantNames []string
	seen := map[string]bool{}
	for _, d := range a.allTools {
		if !seen[d.Function.Name] {
			seen[d.Function.Name] = true
			wantNames = append(wantNames, d.Function.Name)
		}
	}
	for _, d := range a.Cfg.DeferredTools {
		if (d.Function.Name == persistTool || d.Function.Name == "plugin_y_deferred") && !seen[d.Function.Name] {
			seen[d.Function.Name] = true
			wantNames = append(wantNames, d.Function.Name)
		}
	}
	gotNames := reloadToolNames(toolsAfterRebuild)
	if !slices.Equal(gotNames, wantNames) {
		t.Fatalf("c.Tools != baseTools union searchedDeferred:\ngot  %v\nwant %v", gotNames, wantNames)
	}

	// Re-applying SetBaseTools(a.allTools) is idempotent and produces identical slice.
	a.Cfg.SetBaseTools(a.allTools)
	if !slices.Equal(reloadToolNames(a.Cfg.Tools), gotNames) {
		t.Fatal("re-applying SetBaseTools changed Cfg.Tools unexpectedly")
	}
}

func reloadPluginSearchJSON(t *testing.T, names ...string) string {
	t.Helper()
	type entry struct {
		Name string `json:"name"`
	}
	out := make([]entry, len(names))
	for i, n := range names {
		out[i] = entry{Name: n}
	}
	b, err := json.Marshal(out)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func reloadToolNames(defs []llm.ToolDef) []string {
	out := make([]string, len(defs))
	for i, d := range defs {
		out[i] = d.Function.Name
	}
	return out
}
