// Package tools provides the tools: read, write, edit, bash, grep, glob,
// load_skill, webfetch. All paths are jailed to the workspace root. bash runs with
// a timeout.
package tools

import (
	"context"
	"crypto/sha256"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"time"
	"unicode/utf8"

	"nook/internal/fileguard"
	"nook/internal/guidance"
	"nook/internal/hooks"
	"nook/internal/llm"
	"nook/internal/textutil"
)

const (
	// MaxReadBytes caps one read's rendered output (line-number
	// prefixes and the continuation footer included) so a result
	// always fits the agent's 32 KiB prompt cap without the prompt
	// renderer silently dropping the middle of the file.
	MaxReadBytes = 30 << 10
	// DefaultReadLines is the read window when no limit is given.
	DefaultReadLines   = 2000
	MaxOutBytes        = 64 << 10
	DefaultBashTimeout = 120 * time.Second
	MaxBashTimeout     = 600 * time.Second
	// DefaultBackgroundThreshold is how long a bash call runs before
	// the loop backgrounds it instead of blocking (0 = disabled).
	// 120s is the industry consensus (Claude Code, OpenCode): a
	// normal install, build or test stays foreground and returns
	// its result directly; only the truly long tail backgrounds.
	DefaultBackgroundThreshold = 120 * time.Second
	// DefaultBackgroundMaxLifetime bounds explicit background:true jobs when
	// no per-call timeout is given (negative BackgroundMaxLifetime disables).
	DefaultBackgroundMaxLifetime = 2 * time.Hour

	// maxDetailChars caps display-only detail: a huge write must not
	// bloat the event stream (the model never sees it, but the TUI and
	// the RPC client do).
	maxDetailChars = 4096
)

type Executor struct {
	// In an investigation the supervisor owns the entire worker process tree.
	// Keep search subprocesses inside that tree even on a forced stop.
	InvestigationProcess bool
	// UntrustedWorkspace disables discovery of project guidance and skills.
	UntrustedWorkspace bool
	Guidance           *guidance.Resolver
	Root               string
	// readScanLimit overrides the read scan cap in tests (0 = default).
	readScanLimit int64
	editMu        editMutex
	snapshotsMu   sync.Mutex
	snapshots     map[string][32]byte
	// BashTimeout overrides the default 120s bash timeout (0 = default).
	// Both BashTimeout and the per-call timeout argument cap at 600s.
	BashTimeout time.Duration
	// BashOutputInlineMaxBytes overrides the inline bash output byte budget
	// (0 = default 8 KiB). The full output is always kept in OutputDir.
	BashOutputInlineMaxBytes int
	// BashOutputHeadLines overrides how many leading lines are kept inline
	// for long bash outputs (0 = default 10).
	BashOutputHeadLines int
	// BashOutputTailLines overrides how many trailing lines are kept inline
	// for long bash outputs (0 = default 30).
	BashOutputTailLines int
	// BashEnv names the inherited environment variables. nil uses OS basics;
	// an empty list inherits none. Provider credentials require explicit opt-in.
	BashEnv []string
	// BackgroundThreshold is how long a bash call may run before the
	// loop backgrounds it (0 = never background; DefaultBackgroundThreshold
	// when Setup leaves it unset).
	BackgroundThreshold time.Duration
	// BackgroundMaxLifetime caps background:true jobs when Timeout == 0
	// (0 = DefaultBackgroundMaxLifetime; <0 = unlimited).
	BackgroundMaxLifetime time.Duration
	// Audit receives one entry per bash execution and denylist denial
	// (nil = no audit). Approval decisions are audited by the loop.
	Audit func(AuditEntry)
	// ImageInput is set from the selected model's config input: true
	// only when the model declares "image". LoadImage and image
	// reads refuse when it is false, so a text-only model never
	// receives image bytes it cannot use.
	ImageInput bool
	// Sandbox runs bash calls under bwrap (opt-in, --sandbox): the
	// workspace root is the only writable directory. BwrapPath names
	// the bwrap binary ("" = "bwrap" on PATH; Setup resolves it and
	// probes that a sandbox can actually be created).
	Sandbox   bool
	BwrapPath string
	// WebfetchTimeout bounds one webfetch call (0 = the 30s default).
	WebfetchTimeout time.Duration
	// HTTPClient is the client webfetch uses (nil = a default client
	// with the same timeout). Tests set it to reach a local server.
	HTTPClient *http.Client
	// LookupIP resolves hosts for webfetch's SSRF check (nil = the
	// system resolver). Tests inject a fake.
	LookupIP func(ctx context.Context, host string) ([]net.IP, error)
	// OutputDir is where bash output files go (session-scoped, set
	// by app.Setup; "" = disabled, bash falls back to the in-memory
	// result). Read allows absolute paths under it even though they
	// sit outside the workspace root; Write/Edit/Glob/Grep do not.
	OutputDir string
	// OutputID identifies the active session's output family directory.
	OutputID string
	// Plugins runs plugin-registered tools (nil = no plugins loaded).
	// The interface keeps this package free of the moejs dependency:
	// app.Setup sets it to the loaded *plugins.Registry. A plugin
	// tool needs no approval: it runs JS only, inside its runtime,
	// with its file access jailed to its own data dir.
	// Plugins is swapped by ReloadPlugins while turns may be reading
	// it; access it through PluginsSnapshot/SetPlugins, which take
	// pluginsMu. Direct field writes are only safe before the
	// executor is published (setup and tests).
	Plugins   PluginRunner
	pluginsMu sync.RWMutex
	// MCP runs tools discovered from configured MCP servers.
	MCP MCPRunner
	// LSP queries language servers for diagnostics, definitions, references, and hover.
	LSP LSPRunner
	// Memory persists and recalls cross-session notes.
	Memory MemoryRunner
	// Hooks runs optional declarative shell hooks (PreToolUse / PostToolUse).
	Hooks *hooks.Runner
	// Todos holds the current session's structured task list (todo_write).
	Todos *TodoStore
	// WebSearchConfig configures the optional websearch backend.
	WebSearchConfig *WebSearchConfig
	// Undo records pre-modification file snapshots per turn for /undo rollback.
	Undo *UndoStack

	jobsMu      sync.Mutex
	jobs        *JobRegistry
	sessionJobs map[string]*JobRegistry
	sessionID   string
	nextJobSeq  int
	jobsClosed  bool
	activeBash  map[*bashRun]struct{}

	auditMu sync.Mutex

	sandboxRootMu       sync.Mutex
	sandboxRootKey      string
	sandboxRootResolved string

	rgLookupMu  sync.Mutex
	rgLookupEnv string
	rgPath      string
	rgFound     bool

	cacheOnce  sync.Once
	fetchCache *webfetchCache
}

// lookupRG resolves and caches the ripgrep binary path keyed by PATH so
// repeated grep/glob calls avoid repeated PATH scans while staying accurate if
// PATH changes (e.g., in tests).
// PluginsSnapshot returns the current plugin runner (nil = none).
// Safe against a concurrent SetPlugins from ReloadPlugins.
func (e *Executor) PluginsSnapshot() PluginRunner {
	if e == nil {
		return nil
	}
	e.pluginsMu.RLock()
	defer e.pluginsMu.RUnlock()
	return e.Plugins
}

// SetPlugins atomically swaps the plugin runner.
func (e *Executor) SetPlugins(p PluginRunner) {
	e.pluginsMu.Lock()
	defer e.pluginsMu.Unlock()
	e.Plugins = p
}

func (e *Executor) lookupRG() (string, bool) {
	pathEnv := os.Getenv("PATH")
	e.rgLookupMu.Lock()
	if e.rgLookupEnv == pathEnv && (e.rgFound || e.rgPath == "-") {
		p, ok := e.rgPath, e.rgFound
		e.rgLookupMu.Unlock()
		return p, ok
	}
	e.rgLookupMu.Unlock()

	p, err := exec.LookPath("rg")
	found := err == nil
	cached := p
	if !found {
		cached = "-"
	}
	e.rgLookupMu.Lock()
	e.rgLookupEnv = pathEnv
	e.rgPath = cached
	e.rgFound = found
	e.rgLookupMu.Unlock()
	return p, found
}

// webfetchCache returns the executor's page cache, creating it on
// first use. The cache is per-executor (per run), never shared
// between tests or runs.
func (e *Executor) webfetchCache() *webfetchCache {
	e.cacheOnce.Do(func() { e.fetchCache = &webfetchCache{entries: map[string]*webfetchCacheEntry{}} })
	return e.fetchCache
}

// SetAudit updates Executor.Audit safely with respect to concurrent job readers.
func (e *Executor) SetAudit(fn func(AuditEntry)) {
	if e == nil {
		return
	}
	e.auditMu.Lock()
	e.Audit = fn
	e.auditMu.Unlock()
}

func (e *Executor) auditSnapshot() func(AuditEntry) {
	if e == nil {
		return nil
	}
	e.auditMu.Lock()
	fn := e.Audit
	e.auditMu.Unlock()
	return fn
}

func (e *Executor) audit(ctx context.Context, entry AuditEntry) {
	identity := invocationFromContext(ctx)
	entry.InvocationID, entry.ToolCallID = identity.id, identity.callID
	if fn := e.auditSnapshot(); fn != nil {
		entry.TS = time.Now()
		fn(entry)
	}
}

func (e *Executor) resolve(p string) (string, error) {
	return fileguard.Validate(e.Root, p)
}

func truncate(s string, n int) string {
	if len(s) > n {
		return textutil.Prefix(s, n) + "\n... [truncated]"
	}
	return s
}

// capRunes truncates s to at most maxRunes Unicode scalar values in a single
// UTF-8-safe pass without allocating a []rune slice.
func capRunes(s string, maxRunes int, suffix string) string {
	if len(s) <= maxRunes {
		return s
	}
	runes := 0
	for i := 0; i < len(s); {
		if runes == maxRunes {
			return s[:i] + suffix
		}
		_, w := utf8.DecodeRuneInString(s[i:])
		i += w
		runes++
	}
	return s
}

// capDetail truncates display detail with a marker.
func capDetail(s string) string {
	return capRunes(s, maxDetailChars, "\n[… truncated: detail continues, first 4 KiB shown]")
}

type ReadArgs struct {
	Path   string `json:"path"`
	Offset int    `json:"offset,omitempty"`
	Limit  int    `json:"limit,omitempty"`
}

// ResultStatus classifies a tool call outcome.
type ResultStatus string

const (
	ResultSuccess     ResultStatus = "success"
	ResultError       ResultStatus = "error"
	ResultDeferred    ResultStatus = "deferred"
	ResultNotExecuted ResultStatus = "not_executed"
	ResultBackground  ResultStatus = "background"
)

// ToolResult is one tool call's observation. Images is set only by
// read on an image file: the text is the marker, and the loop
// attaches the image itself to the next request as a user message
// (tool messages cannot carry images in any of the three APIs).
// Detail is display-only content for the timeline (never sent to the
// model): write carries the written content, edit a -/+ diff of the
// replaced lines. Count is the number of matches (grep) or files
// (glob) found; only those two tools set it.
type ToolResult struct {
	Guidance        *GuidanceDelivery
	StoppedJob      *Job // Job targeted by a stop request; its outcome is delivered separately.
	Status          ResultStatus
	ExitCode        *int
	OutputFile      string
	Text            string
	Images          []llm.Image
	Detail          string
	Count           int
	Truncated       bool // Result omits matches or bytes.
	CountLowerBound bool // Search ended before its total count was known.
}

// MemoryRunner persists and recalls cross-session memories.
type MemoryRunner interface {
	Execute(action, scope, key, content, query string, tags []string) (string, error)
}

// MemoryArgs are the arguments for the memory tool.
type MemoryArgs struct {
	Action  string   `json:"action"`
	Scope   string   `json:"scope,omitempty"`
	Key     string   `json:"key,omitempty"`
	Content string   `json:"content,omitempty"`
	Query   string   `json:"query,omitempty"`
	Tags    []string `json:"tags,omitempty"`
}

// LSPRunner queries language servers for semantic code intelligence.
type LSPRunner interface {
	Query(ctx context.Context, action, absPath string, line, character int, query string) (string, error)
}

// LSPArgs are the arguments for the lsp tool.
type LSPArgs struct {
	Action    string `json:"action"`
	Path      string `json:"path"`
	Line      int    `json:"line,omitempty"`
	Character int    `json:"character,omitempty"`
	Query     string `json:"query,omitempty"`
}

// MCPRunner executes tools provided by connected MCP servers.
type MCPRunner interface {
	Has(name string) bool
	Call(ctx context.Context, name, argsJSON string) (string, error)
}

// PluginRunner runs plugin-registered tools. The plugins package
// implements it; the tools package only knows this interface.
type PluginRunner interface {
	Has(name string) bool
	Call(ctx context.Context, name, argsJSON string) (string, error)
	RunToolCallHooks(ctx context.Context, tool, argsJSON string) (string, string)
	RunToolResultHooks(ctx context.Context, tool, argsJSON, result string, toolErr error) string
	RunStopHooks(ctx context.Context, session, lastText string) string
}

func (e *Executor) targetAbsPath(target *fileguard.Target) string {
	if target == nil || target.Path == "" {
		return ""
	}
	absRoot, err := filepath.Abs(e.Root)
	if err != nil {
		return ""
	}
	return filepath.Join(absRoot, target.Path)
}

// commitFileMutation checks target, stages undo against the already-verified
// target.Path (zero symlink TOCTOU), runs mutate, commits undo ONLY on success,
// and updates or invalidates the snapshot digest.
func (e *Executor) commitFileMutation(target *fileguard.Target, path string, data []byte, keepSnapshot bool, mutate func() error) error {
	if err := target.Check(); err != nil {
		return err
	}
	var commitUndo func()
	if e.Undo != nil {
		commitUndo = e.Undo.stageBeforeModify(e.targetAbsPath(target))
	}
	if err := mutate(); err != nil {
		e.invalidateSnapshot(path)
		return err
	}
	if commitUndo != nil {
		commitUndo()
	}
	if keepSnapshot {
		e.rememberSnapshot(path, sha256.Sum256(data))
	} else {
		e.invalidateSnapshot(path)
	}
	return nil
}

func (e *Executor) snapshotPath(path string) string {
	if !filepath.IsAbs(path) {
		path = filepath.Join(e.Root, filepath.Clean(path))
	}
	return filepath.Clean(path)
}

func (e *Executor) rememberSnapshot(path string, digest [32]byte) {
	e.snapshotsMu.Lock()
	if e.snapshots == nil {
		e.snapshots = map[string][32]byte{}
	}
	e.snapshots[e.snapshotPath(path)] = digest
	e.snapshotsMu.Unlock()
}

func (e *Executor) invalidateSnapshot(path string) {
	e.snapshotsMu.Lock()
	delete(e.snapshots, e.snapshotPath(path))
	e.snapshotsMu.Unlock()
}
