// Package plugins runs JavaScript/TypeScript plugins in moejs runtimes
// and exposes the tools they register to the agent loop.
//
// A plugin is one directory under <root>/.agents/plugins/ holding a
// plugin.json manifest ({name, description, version, entry}) and the
// entry file (.js, or .ts compiled with moejs CompileTS). One moejs
// runtime per plugin, memory-limited, no eval (DisableDynamicCode),
// one call at a time per runtime, with a timeout backed by Interrupt.
//
// The host API a plugin sees is the single global `harness`:
//   - harness.registerTool(name, description, parameters, handler)
//   - harness.registerCommand(name, description, handler)
//   - harness.on(event, handler)
//   - harness.setMode(name) / harness.getMode() / harness.getSession()
//   - harness.log(...args)
//   - harness.readFile(path) / harness.writeFile(path, content)
//
// Loading is disabled with NOOK_PLUGINS=0 (or false). A missing plugins
// directory loads nothing, no error. A plugin that fails to load is
// skipped with a warning and recorded in Registry.Infos.
package plugins

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/MoeForge/moejs"

	"nook/internal/llm"
	"nook/internal/toolargs"
	"nook/internal/tools"
)

const (
	// DefaultMemoryLimit bounds one plugin runtime's JS heap.
	DefaultMemoryLimit = 16 << 20
	// DefaultCallTimeout bounds one plugin tool call.
	DefaultCallTimeout = 10 * time.Second
	// initialLoadTimeout bounds discovery and initialization of one enabled plugin.
	initialLoadTimeout = 5 * time.Second
	// MaxStoreBytes caps one file in a plugin's data dir, read or written.
	MaxStoreBytes = 1 << 20
	// MaxObservationRunes caps one plugin tool's observation text.
	MaxObservationRunes = 32 << 10
)

// builtinTools are the harness's own tool names: a plugin may not register
// one. Derived from the actual tool definitions (including proxy, team and
// child tools) so a newly added built-in cannot be shadowed by omission.
var builtinTools = func() map[string]bool {
	names := map[string]bool{}
	for _, defs := range [][]llm.ToolDef{
		tools.Defs(), tools.ProxyDefs(), tools.TeamToolDefs(),
		tools.TeamMemberToolDefs(), tools.ChildToolDefs(),
	} {
		for _, def := range defs {
			names[def.Function.Name] = true
		}
	}
	return names
}()

var validToolName = regexp.MustCompile(`^[a-z][a-z0-9_]*$`)

// Manifest is a plugin's plugin.json.
type Manifest struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	Version     string `json:"version"`
	Entry       string `json:"entry"`
}

func validateManifest(m Manifest) error {
	if !validToolName.MatchString(m.Name) {
		return fmt.Errorf("name %q: use lowercase letters, digits and underscores, starting with a letter", m.Name)
	}
	if strings.TrimSpace(m.Description) == "" {
		return fmt.Errorf("description is required (the model reads it)")
	}
	if strings.TrimSpace(m.Version) == "" {
		return fmt.Errorf("version is required")
	}
	if strings.TrimSpace(m.Entry) == "" {
		return fmt.Errorf("entry is required (the .js or .ts file)")
	}
	return nil
}

// Tool is one function a plugin registered with registerTool.
type Tool struct {
	Name        string
	Description string
	Parameters  json.RawMessage
	handler     moejs.Value
	plugin      *Plugin
}

// Command is one slash command a plugin registered with registerCommand.
type Command struct {
	Name        string
	Description string
	handler     moejs.Value
	plugin      *Plugin
}

// Plugin is one loaded plugin: its runtime, its data dir, and the
// tools/commands/hooks it registered while loading.
type Plugin struct {
	Name        string
	Description string
	Version     string
	Dir         string
	DataDir     string
	program     HookProgram

	rt              *moejs.Runtime
	mu              sync.Mutex // serialises calls into this runtime
	loading         bool       // true while the entry's top level runs
	broken          bool       // true when a call wedged and restarts are exhausted; cancellation never sets this
	restarts        int        // total successful runtime restarts (diagnostics)
	restartTimes    []time.Time
	leakedMu        sync.Mutex
	leaked          int             // abandoned wedged call goroutines still unwinding
	pendingStop     *leakedCall     // cancelled call still unwinding past interruptGrace
	restartObserver restartObserver // nil in production; test synchronization hook
	restartBackoffState

	registry       *Registry
	tools          []*Tool
	byName         map[string]*Tool
	commands       []*Command
	commandsByName map[string]*Command
	// hooks holds the live JS handlers (guarded by mu); hookSet is the immutable
	// set of registered event names snapshotted at initial load so hasHook is
	// lock-free and race-free across runtime restarts.
	hooks   map[string]moejs.Value
	hookSet map[string]bool
}

// Registry is the loaded plugins of one run, indexed by tool and command name.
type Registry struct {
	plugins       []*Plugin
	byTool        map[string]*Tool
	byCommand     map[string]*Command
	CallTimeout   time.Duration // 0 = DefaultCallTimeout
	ModeSetter    func(string) error
	ModeGetter    func() string
	SessionGetter func() string
	dir           string
	infos         []Info
	isolated      bool // investigation uses only parent-admitted programs
}

// Info is what Load discovered about one plugin directory.
type Info struct {
	Name        string
	Version     string
	Description string
	Scope       string   // "project" or "global"
	Tools       []string // surviving tools in registration order
	Commands    []string // surviving slash commands in registration order
	Hooks       []string // registered hook event names, sorted
	State       string   // "loaded", "disabled" or "skipped"
	Reason      string   // why disabled or skipped ("" when loaded)
}

// GlobalDir returns ~/.nook/plugins, or "" if the user home directory cannot be resolved.
func GlobalDir() string {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return ""
	}
	return filepath.Join(home, ".nook", "plugins")
}

// Dir returns the plugins directory Load read.
func (r *Registry) Dir() string {
	if r == nil {
		return ""
	}
	return r.dir
}

// Infos returns the discovery outcome in directory order.
func (r *Registry) Infos() []Info {
	if r == nil {
		return nil
	}
	return r.infos
}

// Plugins returns the loaded plugins in directory order.
func (r *Registry) Plugins() []*Plugin {
	if r == nil {
		return nil
	}
	return r.plugins
}

// ToolDefs returns the llm.ToolDef for every registered plugin tool in load order.
func (r *Registry) ToolDefs() []llm.ToolDef {
	if r == nil {
		return nil
	}
	var out []llm.ToolDef
	for _, p := range r.plugins {
		for _, t := range p.tools {
			if r.byTool[t.Name] != t {
				continue
			}
			out = append(out, llm.Tool(t.Name, t.Description, string(t.Parameters)))
		}
	}
	return out
}

// Has reports whether a plugin tool of this name is registered.
func (r *Registry) Has(name string) bool {
	if r == nil {
		return false
	}
	_, ok := r.byTool[name]
	return ok
}

// HasContextHooks reports whether any loaded plugin registered a "context" hook.
// Safe on nil *Registry.
func (r *Registry) HasContextHooks() bool { return r.hasAnyHook("context") }

// Load discovers and loads plugins from <root>/.agents/plugins/.
func Load(root string, disabled []string) (*Registry, []error) {
	return Discover(context.Background(), root, disabled, true)
}

// Discover lists plugins in directory order. In a trusted workspace it
// initializes candidates until the caller cancels or the startup budget runs out.
// In an untrusted workspace it reads only the directory names.
func Discover(ctx context.Context, root string, disabled []string, trusted bool) (*Registry, []error) {
	ctx, cancel := context.WithTimeoutCause(ctx, discoveryTimeout, errDiscoveryTimeout)
	defer cancel()
	dir := filepath.Join(root, ".agents", "plugins")
	reg := &Registry{dir: dir, byTool: map[string]*Tool{}, byCommand: map[string]*Command{}}
	v := os.Getenv("NOOK_PLUGINS")
	loadingOff := v == "0" || strings.EqualFold(v, "false")
	disabledSet := map[string]bool{}
	for _, d := range disabled {
		disabledSet[d] = true
	}
	type pluginSource struct {
		dir     string
		scope   string
		trusted bool
	}
	sources := []pluginSource{{dir: dir, scope: "project", trusted: trusted}}
	if gdir := GlobalDir(); gdir != "" && filepath.Clean(gdir) != filepath.Clean(dir) {
		sources = append(sources, pluginSource{dir: gdir, scope: "global", trusted: true})
	}
	var errs []error
	seen := map[string]bool{}
	anyTrusted := false
	for _, src := range sources {
		if src.trusted {
			anyTrusted = true
		}
		if src.scope == "global" && ctx.Err() != nil {
			continue
		}
		entries, err := readStartupDir(ctx, src.dir)
		if err != nil {
			if os.IsNotExist(err) || ((!src.trusted || loadingOff) && ctx.Err() == nil) {
				continue
			}
			errs = append(errs, fmt.Errorf("read plugins dir %s: %w", src.dir, err))
			continue
		}
		for _, en := range entries {
			if !en.IsDir() {
				continue
			}
			name := en.Name()
			if seen[name] {
				continue
			}
			if !src.trusted {
				reg.infos = append(reg.infos, Info{Name: name, Scope: src.scope, State: "disabled", Reason: "workspace is untrusted"})
				continue
			}
			seen[name] = true
			isDisabled := loadingOff || disabledSet[name]
			result := loadInitial(ctx, filepath.Join(src.dir, name), isDisabled)
			if isDisabled {
				reason := ""
				if loadingOff {
					reason = "plugin loading disabled (NOOK_PLUGINS=0)"
				}
				info := result.manifest.info(name, "disabled", reason)
				info.Scope = src.scope
				reg.infos = append(reg.infos, info)
				continue
			}
			if result.err != nil {
				errs = append(errs, fmt.Errorf("plugin %s: %w", name, result.err))
				info := result.manifest.info(name, "skipped", result.err.Error())
				info.Scope = src.scope
				reg.infos = append(reg.infos, info)
				continue
			}
			p := result.plugin
			p.registry = reg
			for _, t := range p.tools {
				if _, ok := reg.byTool[t.Name]; ok {
					errs = append(errs, fmt.Errorf("plugin %s: tool %q is already registered by another plugin, skipped", p.Name, t.Name))
					continue
				}
				reg.byTool[t.Name] = t
			}
			for _, c := range p.commands {
				if _, ok := reg.byCommand[c.Name]; ok {
					errs = append(errs, fmt.Errorf("plugin %s: command %q is already registered by another plugin, skipped", p.Name, c.Name))
					continue
				}
				reg.byCommand[c.Name] = c
			}
			reg.plugins = append(reg.plugins, p)
			info := result.manifest.info(name, "loaded", "")
			info.Scope = src.scope
			for _, t := range p.tools {
				if reg.byTool[t.Name] == t {
					info.Tools = append(info.Tools, t.Name)
				}
			}
			for _, c := range p.commands {
				if reg.byCommand[c.Name] == c {
					info.Commands = append(info.Commands, c.Name)
				}
			}
			if len(p.hookSet) > 0 {
				for ev := range p.hookSet {
					info.Hooks = append(info.Hooks, ev)
				}
				sort.Strings(info.Hooks)
			}
			reg.infos = append(reg.infos, info)
		}
	}
	if !anyTrusted || loadingOff {
		return reg, errs
	}
	for _, d := range disabled {
		if !seen[d] {
			errs = append(errs, fmt.Errorf("plugin %q is listed in plugins.disabled but no such plugin was found", d))
		}
	}
	return reg, errs
}

func (m Manifest) info(dirName, state, reason string) Info {
	name := m.Name
	if name == "" {
		name = dirName
	}
	return Info{Name: name, Version: m.Version, Description: m.Description, Tools: []string{}, State: state, Reason: reason}
}

// readPluginFile reads rel confined strictly to dir via os.OpenRoot so symlinks
// inside the plugin directory cannot escape dir.
func readPluginFile(dir, rel string) ([]byte, error) {
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil, err
	}
	defer root.Close()
	return root.ReadFile(rel)
}

func readManifest(dir string) (Manifest, error) {
	raw, err := readPluginFile(dir, "plugin.json")
	if err != nil {
		return Manifest{}, fmt.Errorf("read plugin.json: %w", err)
	}
	var m Manifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return Manifest{}, fmt.Errorf("plugin.json: %w", err)
	}
	return m, nil
}

type loadResult struct {
	plugin   *Plugin
	manifest Manifest
	err      error
}

func loadOne(ctx context.Context, reg *Registry, dir string) loadResult {
	m, err := readManifest(dir)
	if err != nil {
		return loadResult{err: err}
	}
	p, err := loadEntry(ctx, reg, dir, m)
	return loadResult{plugin: p, manifest: m, err: err}
}

func loadEntry(ctx context.Context, reg *Registry, dir string, m Manifest) (*Plugin, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := validateManifest(m); err != nil {
		return nil, err
	}
	if filepath.Base(dir) != m.Name {
		return nil, fmt.Errorf("plugin.json name %q does not match directory %q", m.Name, filepath.Base(dir))
	}
	entry := filepath.Clean(m.Entry)
	if filepath.IsAbs(entry) || entry == ".." || strings.HasPrefix(entry, ".."+string(filepath.Separator)) {
		return nil, fmt.Errorf("entry %q must be a relative path inside the plugin directory", m.Entry)
	}
	ext := strings.ToLower(filepath.Ext(entry))
	if ext != ".js" && ext != ".ts" {
		return nil, fmt.Errorf("entry %q must be a .js or .ts file", m.Entry)
	}
	src, err := readPluginFile(dir, entry)
	if err != nil {
		return nil, fmt.Errorf("read entry %q: %w", m.Entry, err)
	}
	return loadProgram(ctx, reg, dir, HookProgram{Manifest: m, Source: string(src)})
}

// Call runs a plugin tool with the model's args JSON and returns the observation text.
func (r *Registry) Call(ctx context.Context, name, argsJSON string) (string, error) {
	if r == nil {
		return "", fmt.Errorf("unknown plugin tool: %s", name)
	}
	t, ok := r.byTool[name]
	if !ok {
		return "", fmt.Errorf("unknown plugin tool: %s", name)
	}
	if err := toolargs.Validate(t.Parameters, argsJSON); err != nil {
		return "", fmt.Errorf("bad %s args: %w", name, err)
	}
	return t.plugin.call(ctx, t, argsJSON, r.timeout())
}

func (r *Registry) timeout() time.Duration {
	if r != nil && r.CallTimeout > 0 {
		return r.CallTimeout
	}
	return DefaultCallTimeout
}

// HasCommand reports whether a plugin command of this name is registered.
func (r *Registry) HasCommand(name string) bool {
	if r == nil {
		return false
	}
	_, ok := r.byCommand[name]
	return ok
}

// CommandNames returns the sorted names of all registered plugin commands.
func (r *Registry) CommandNames() []string {
	if r == nil || len(r.byCommand) == 0 {
		return nil
	}
	names := make([]string, 0, len(r.byCommand))
	for name := range r.byCommand {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// CallCommand runs a plugin command with the raw args string and returns its output text.
func (r *Registry) CallCommand(ctx context.Context, name, args string) (string, error) {
	if r == nil {
		return "", fmt.Errorf("unknown plugin command: %s", name)
	}
	c, ok := r.byCommand[name]
	if !ok {
		return "", fmt.Errorf("unknown plugin command: %s", name)
	}
	return c.plugin.callCommand(ctx, c, args, r.timeout())
}
