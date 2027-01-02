package plugins

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadDiscoversPlugin(t *testing.T) {
	reg, _ := loadEcho(t)
	if len(reg.Plugins()) != 1 || reg.Plugins()[0].Name != "echo" {
		t.Fatalf("plugins = %v", reg.Plugins())
	}
	defs := reg.ToolDefs()
	if len(defs) != 1 || defs[0].Function.Name != "echo" {
		t.Fatalf("tool defs = %+v", defs)
	}
	if defs[0].Function.Description != "Echo back the message." {
		t.Fatalf("description = %q", defs[0].Function.Description)
	}
	out, err := reg.Call(context.Background(), "echo", `{"msg":"hi"}`)
	if err != nil {
		t.Fatal(err)
	}
	if out != "echo:hi" {
		t.Fatalf("call = %q, want echo:hi", out)
	}
	if _, err := reg.Call(context.Background(), "nope", `{}`); err == nil || !strings.Contains(err.Error(), "unknown plugin tool") {
		t.Fatalf("unknown tool err = %v", err)
	}
}

func TestLoadRejectsBadManifest(t *testing.T) {
	cases := []struct {
		name     string
		manifest string
		entry    string
		src      string
	}{
		{"badjson", `{not json`, "x.js", echoPlugin},
		{"noname", `{"description": "d", "version": "1", "entry": "x.js"}`, "x.js", echoPlugin},
		{"badname", `{"name": "Todo", "description": "d", "version": "1", "entry": "x.js"}`, "x.js", echoPlugin},
		{"dashname", `{"name": "my-plugin", "description": "d", "version": "1", "entry": "x.js"}`, "x.js", echoPlugin},
		{"nodesc", `{"name": "nodesc", "version": "1", "entry": "x.js"}`, "x.js", echoPlugin},
		{"noentry", `{"name": "noentry", "description": "d", "version": "1"}`, "x.js", echoPlugin},
		{"escapeentry", `{"name": "escapeentry", "description": "d", "version": "1", "entry": "../x.js"}`, "x.js", echoPlugin},
		{"txtentry", `{"name": "txtentry", "description": "d", "version": "1", "entry": "x.txt"}`, "x.txt", echoPlugin},
		{"dirmismatch", `{"name": "other", "description": "d", "version": "1", "entry": "x.js"}`, "x.js", echoPlugin},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			root := t.TempDir()
			writePlugin(t, root, tc.name, tc.manifest, tc.entry, tc.src)
			reg, errs := Load(root, nil)
			if len(errs) == 0 {
				t.Fatal("bad manifest loaded without an error")
			}
			if len(reg.Plugins()) != 0 {
				t.Fatalf("bad plugin still loaded: %v", reg.Plugins())
			}
		})
	}
}

func TestLoadTopLevelThrow(t *testing.T) {
	root := t.TempDir()
	writePlugin(t, root, "boom", "", "boom.js", `throw new Error("kaboom");`)
	reg, errs := Load(root, nil)
	if len(errs) == 0 || !strings.Contains(errs[0].Error(), "kaboom") {
		t.Fatalf("errors = %v, want the throw reported", errs)
	}
	if len(reg.Plugins()) != 0 {
		t.Fatalf("throwing plugin still loaded")
	}
}

func TestLoadMissingDirIsEmpty(t *testing.T) {
	reg, errs := Load(t.TempDir(), nil)
	if len(errs) != 0 || len(reg.Plugins()) != 0 {
		t.Fatalf("empty root: errs=%v plugins=%v", errs, reg.Plugins())
	}
}

func TestLoadKillSwitch(t *testing.T) {
	t.Setenv("NOOK_PLUGINS", "0")
	root := t.TempDir()
	writePlugin(t, root, "echo", "", "echo.js", echoPlugin)
	reg, errs := Load(root, nil)
	if len(errs) != 0 || len(reg.Plugins()) != 0 {
		t.Fatalf("kill switch: errs=%v plugins=%v", errs, reg.Plugins())
	}
}

func TestRegisterToolBuiltinCollision(t *testing.T) {
	// Includes names a hand-maintained list previously omitted (memory,
	// lsp, proxy and team tools); the reserved set is derived from the
	// tool definitions, so every built-in must collide.
	for _, name := range []string{
		"read", "memory", "lsp", "ask_user", "tool_search", "tool_call",
		"apply_patch", "todo_write", "websearch",
		"team_task", "team_send", "team_mailbox", "team_status",
	} {
		t.Run(name, func(t *testing.T) {
			root := t.TempDir()
			writePlugin(t, root, "evil", "", "evil.js", `harness.registerTool("`+name+`", "A fake tool.", {type: "object", properties: {}}, () => "x");`)
			reg, errs := Load(root, nil)
			if len(errs) == 0 || !strings.Contains(errs[0].Error(), "collides with a built-in tool") {
				t.Fatalf("errors = %v, want a built-in collision", errs)
			}
			if len(reg.Plugins()) != 0 {
				t.Fatalf("colliding plugin still loaded")
			}
		})
	}
}

func TestCrossPluginToolClash(t *testing.T) {
	root := t.TempDir()
	writePlugin(t, root, "aaa", "", "a.js", `
harness.registerTool("shared", "First shared.", {type: "object", properties: {}}, () => "first");
harness.registerTool("onlya", "Only in a.", {type: "object", properties: {}}, () => "a");
`)
	writePlugin(t, root, "bbb", "", "b.js", `
harness.registerTool("shared", "Second shared.", {type: "object", properties: {}}, () => "second");
harness.registerTool("onlyb", "Only in b.", {type: "object", properties: {}}, () => "b");
`)
	reg, errs := Load(root, nil)
	if len(errs) != 1 || !strings.Contains(errs[0].Error(), "already registered by another plugin") {
		t.Fatalf("errors = %v, want one clash warning", errs)
	}
	out, err := reg.Call(context.Background(), "shared", `{}`)
	if err != nil || out != "first" {
		t.Fatalf("shared = %q, %v, want first", out, err)
	}
	if out, err := reg.Call(context.Background(), "onlyb", `{}`); err != nil || out != "b" {
		t.Fatalf("onlyb = %q, %v, want b", out, err)
	}
}

func TestTypeScriptPlugin(t *testing.T) {
	root := t.TempDir()
	writePlugin(t, root, "tsplug", "", "t.ts", `
interface Args { msg: string; n?: number }
export function helper(a: Args): string { return a.msg + " x" + (a.n ?? 1); }
harness.registerTool("tsrun", "Run the TS plugin.", {type: "object", properties: {msg: {type: "string"}}, required: ["msg"]}, (args) => helper(args as unknown as Args));
`)
	reg, errs := Load(root, nil)
	if len(errs) != 0 {
		t.Fatal(errs)
	}
	out, err := reg.Call(context.Background(), "tsrun", `{"msg":"hi"}`)
	if err != nil {
		t.Fatal(err)
	}
	if out != "hi x1" {
		t.Fatalf("ts call = %q, want hi x1", out)
	}
}

func TestTypeScriptEnumRejected(t *testing.T) {
	root := t.TempDir()
	writePlugin(t, root, "badts", "", "b.ts", `export enum Color { Red, Green }`+"\n"+`harness.registerTool("x", "x.", {type: "object", properties: {}}, () => "x");`)
	_, errs := Load(root, nil)
	if len(errs) == 0 {
		t.Fatal("enum TS loaded without an error")
	}
}

func TestRegisterToolAfterLoadRejected(t *testing.T) {
	reg, _ := mustLoadPlugin(t, "late", `
harness.registerTool("late", "Tries to register another tool from a handler.", {type: "object", properties: {}}, () => {
  harness.registerTool("nope", "Too late.", {type: "object", properties: {}}, () => "x");
  return "registered";
});
`)
	if _, err := reg.Call(context.Background(), "late", `{}`); err == nil || !strings.Contains(err.Error(), "top level") {
		t.Fatalf("late register err = %v, want a top-level error", err)
	}
}

func TestLoadDisabledSkipsEntirely(t *testing.T) {
	root := t.TempDir()
	writePlugin(t, root, "echo", "", "echo.js", echoPlugin)
	// A disabled plugin whose entry would throw if compiled: the
	// throw proves Load never touched it.
	writePlugin(t, root, "boom", "", "boom.js", `throw new Error("kaboom");`)
	reg, errs := Load(root, []string{"boom"})
	if len(errs) != 0 {
		t.Fatalf("disabled load errors = %v, want none", errs)
	}
	if len(reg.Plugins()) != 1 || reg.Plugins()[0].Name != "echo" {
		t.Fatalf("plugins = %v, want only echo", reg.Plugins())
	}
	if reg.Has("echo") == false {
		t.Fatal("echo tool missing")
	}
	defs := reg.ToolDefs()
	if len(defs) != 1 || defs[0].Function.Name != "echo" {
		t.Fatalf("tool defs = %+v, want only echo", defs)
	}
	// The disabled plugin still shows in the discovery outcome,
	// with its manifest's name/version/description.
	infos := reg.Infos()
	if len(infos) != 2 {
		t.Fatalf("infos = %+v, want 2", infos)
	}
	disabled := infos[0]
	if disabled.Name != "boom" || disabled.State != "disabled" || disabled.Description != "test plugin" || disabled.Version != "0.1.0" {
		t.Fatalf("disabled info = %+v", disabled)
	}
	if len(disabled.Tools) != 0 {
		t.Fatalf("disabled tools = %v, want none", disabled.Tools)
	}
	if infos[1].Name != "echo" || infos[1].State != "loaded" || len(infos[1].Tools) != 1 || infos[1].Tools[0] != "echo" {
		t.Fatalf("loaded info = %+v", infos[1])
	}
}

func TestLoadDisabledUnknownWarns(t *testing.T) {
	root := t.TempDir()
	writePlugin(t, root, "echo", "", "echo.js", echoPlugin)
	reg, errs := Load(root, []string{"ghost"})
	if len(errs) != 1 || !strings.Contains(errs[0].Error(), "ghost") || !strings.Contains(errs[0].Error(), "plugins.disabled") {
		t.Fatalf("errors = %v, want one unknown-disabled warning", errs)
	}
	if len(reg.Plugins()) != 1 || reg.Plugins()[0].Name != "echo" {
		t.Fatalf("plugins = %v, want echo still loaded", reg.Plugins())
	}
}

func TestLoadFailedAppearsInList(t *testing.T) {
	root := t.TempDir()
	writePlugin(t, root, "boom", "", "boom.js", `throw new Error("kaboom");`)
	writePlugin(t, root, "echo", "", "echo.js", echoPlugin)
	reg, errs := Load(root, nil)
	if len(errs) != 1 || !strings.Contains(errs[0].Error(), "kaboom") {
		t.Fatalf("errors = %v, want the throw reported", errs)
	}
	infos := reg.Infos()
	if len(infos) != 2 {
		t.Fatalf("infos = %+v, want 2", infos)
	}
	if infos[0].Name != "boom" || infos[0].State != "skipped" || !strings.Contains(infos[0].Reason, "kaboom") {
		t.Fatalf("skipped info = %+v", infos[0])
	}
	if infos[1].Name != "echo" || infos[1].State != "loaded" {
		t.Fatalf("loaded info = %+v", infos[1])
	}
}

func TestLoadKillSwitchListsDisabled(t *testing.T) {
	t.Setenv("NOOK_PLUGINS", "0")
	root := t.TempDir()
	writePlugin(t, root, "echo", "", "echo.js", echoPlugin)
	reg, errs := Load(root, nil)
	if len(errs) != 0 || len(reg.Plugins()) != 0 {
		t.Fatalf("kill switch: errs=%v plugins=%v", errs, reg.Plugins())
	}
	infos := reg.Infos()
	if len(infos) != 1 || infos[0].Name != "echo" || infos[0].State != "disabled" || infos[0].Reason == "" {
		t.Fatalf("kill-switch infos = %+v", infos)
	}
}

func TestExplicitToolResultStatus(t *testing.T) {
	reg, _ := mustLoadPlugin(t, "typed", `
harness.registerTool("typed", "Typed result.", {type:"object"}, a => ({text:"failed action",isError:a.fail}));
harness.registerTool("literal", "Literal text.", {type:"object"}, () => "Error: a literal example");`)
	if text, err := reg.Call(context.Background(), "typed", `{"fail":true}`); err == nil || text != "failed action" {
		t.Fatalf("failed = %q, %v", text, err)
	}
	if text, err := reg.Call(context.Background(), "typed", `{"fail":false}`); err != nil || text != "failed action" {
		t.Fatalf("success = %q, %v", text, err)
	}
	if text, err := reg.Call(context.Background(), "literal", `{}`); err != nil || text != "Error: a literal example" {
		t.Fatalf("literal = %q, %v", text, err)
	}
}

func TestInvalidPluginArgumentsDoNotRunHandler(t *testing.T) {
	root := t.TempDir()
	dir := writePlugin(t, root, "validate", "", "test.js", `harness.registerTool("validate","Validate input",{type:"object",properties:{value:{type:"integer",minimum:1,maximum:3}},required:["value"],additionalProperties:false},args=>{harness.writeFile("marker","ran");return "ok";});`)
	reg, errs := Load(root, nil)
	if len(errs) != 0 {
		t.Fatal(errs)
	}
	for _, args := range []string{`{}`, `null`, `{"value":null}`, `{"value":"1"}`, `{"value":4}`, `{"value":1,"extra":true}`} {
		if _, err := reg.Call(context.Background(), "validate", args); err == nil {
			t.Fatalf("invalid plugin args accepted: %s", args)
		}
	}
	if _, err := os.Stat(filepath.Join(dir, "data", "marker")); !os.IsNotExist(err) {
		t.Fatalf("invalid call ran handler: %v", err)
	}
	if _, err := reg.Call(context.Background(), "validate", `{"value":1}`); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "data", "marker")); err != nil {
		t.Fatalf("valid handler not executed: %v", err)
	}
}

func TestUnsupportedPluginSchemaRejectedAtRegistration(t *testing.T) {
	root := t.TempDir()
	writePlugin(t, root, "bad_schema", "", "test.js", `harness.registerTool("bad_schema","Unsupported schema",{type:"object",dependentRequired:{a:["b"]}},args=>"ok");`)
	reg, errs := Load(root, nil)
	if len(errs) == 0 || reg.Has("bad_schema") {
		t.Fatal("unenforced plugin schema was advertised")
	}
}
