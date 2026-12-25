package mcp

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"

	"nook/internal/llm"
)

// DefaultIdleTimeout is the default inactivity duration after which an idle
// non-keep MCP client is unloaded.
const DefaultIdleTimeout = 15 * time.Minute

// Options configures MCP Manager mounting and idle-unloading behavior.
type Options struct {
	// LazyMount uses the persisted tool catalog cache to register tools for
	// unchanged non-keep servers without spawning them at startup, mounting
	// them on demand on first tool call.
	LazyMount bool
	// IdleTimeout closes idle non-keep clients after this duration of
	// inactivity. Values <= 0 disable idle unloading.
	IdleTimeout time.Duration
	// StatePath overrides the tool catalog cache file path. When empty,
	// NOOK_MCP_STATE or ~/.nook/mcp-state.json is used.
	StatePath string
	// IdleTick optionally overrides the background idle-check interval (mainly
	// for tests). When <= 0, a sensible interval derived from IdleTimeout is used.
	IdleTick time.Duration
}

type boundTool struct {
	serverName string
	remoteName string
	def        llm.ToolDef
}

type serverState struct {
	client   *Client
	inflight int
	lastUsed time.Time
	mounting chan struct{}
}

// Manager owns a set of connected MCP clients and routes tool calls to them.
type Manager struct {
	mu         sync.RWMutex
	closed     bool
	workDir    string
	configs    map[string]ServerConfig
	servers    map[string]*serverState
	tools      map[string]boundTool
	order      []string
	errs       []error
	opts       Options
	statePath  string
	now        func() time.Time
	stopReaper chan struct{}
	reaperDone chan struct{}
}

func connectServer(ctx context.Context, serverName string, sc ServerConfig, workDir string, listTools bool) (*Client, []Tool, error) {
	timeout := DefaultCallTimeout
	if sc.TimeoutSeconds > 0 {
		timeout = time.Duration(sc.TimeoutSeconds) * time.Second
	}
	var (
		transport Transport
		err       error
	)
	switch {
	case strings.TrimSpace(sc.URL) != "":
		transport, err = NewHTTPTransport(sc.URL, sc.Headers, &http.Client{Timeout: timeout})
	case strings.TrimSpace(sc.Command) != "":
		transport, err = StartStdio(sc.Command, sc.Args, sc.Env, workDir)
	default:
		err = errors.New("must specify either command (stdio) or url (http)")
	}
	if err != nil {
		return nil, nil, fmt.Errorf("mcp server %q: %w", serverName, err)
	}
	client := NewClient(transport, timeout)
	if err := client.Initialize(ctx); err != nil {
		_ = client.Close()
		return nil, nil, fmt.Errorf("mcp server %q: %w", serverName, err)
	}
	var toolList []Tool
	if listTools {
		toolList, err = client.ListTools(ctx)
		if err != nil {
			_ = client.Close()
			return nil, nil, fmt.Errorf("mcp server %q: %w", serverName, err)
		}
	}
	return client, toolList, nil
}

// Connect starts and initializes all enabled MCP servers in configs eagerly
// without idle unloading. Individual server failures are recorded in Errors()
// rather than aborting startup so healthy servers and built-in tools remain usable.
func Connect(ctx context.Context, configs map[string]ServerConfig, workDir string) *Manager {
	return ConnectWithOptions(ctx, configs, workDir, Options{})
}

// ConnectWithOptions initializes an MCP Manager with optional lazy mounting and
// idle client unloading.
func ConnectWithOptions(ctx context.Context, configs map[string]ServerConfig, workDir string, opts Options) *Manager {
	cfgCopy := make(map[string]ServerConfig, len(configs))
	for k, v := range configs {
		cfgCopy[k] = v
	}
	statePath := opts.StatePath
	if statePath == "" && opts.LazyMount {
		statePath = defaultStatePath()
	}
	m := &Manager{
		workDir:   workDir,
		configs:   cfgCopy,
		servers:   make(map[string]*serverState),
		tools:     make(map[string]boundTool),
		opts:      opts,
		statePath: statePath,
		now:       time.Now,
	}
	if len(configs) == 0 {
		return m
	}

	var cached *mcpState
	if opts.LazyMount {
		cached = loadState(statePath)
	}

	names := make([]string, 0, len(configs))
	for name := range configs {
		names = append(names, name)
	}
	sort.Strings(names)

	type connectResult struct {
		name      string
		hash      string
		client    *Client
		toolList  []Tool
		err       error
		skipped   bool
		fromCache bool
	}
	results := make([]connectResult, len(names))
	var wg sync.WaitGroup
	for i, name := range names {
		cfg := configs[name]
		if cfg.Disabled {
			results[i].skipped = true
			continue
		}
		hash := hashServerConfig(cfg)
		if opts.LazyMount && !cfg.Keep {
			if cachedTools, ok := cached.get(name, hash); ok {
				results[i] = connectResult{
					name:      name,
					hash:      hash,
					toolList:  cachedTools,
					fromCache: true,
				}
				continue
			}
		}
		wg.Add(1)
		go func(idx int, serverName, cfgHash string, sc ServerConfig) {
			defer wg.Done()
			client, toolList, err := connectServer(ctx, serverName, sc, workDir, true)
			results[idx] = connectResult{
				name:     serverName,
				hash:     cfgHash,
				client:   client,
				toolList: toolList,
				err:      err,
			}
		}(i, name, hash, cfg)
	}
	wg.Wait()

	now := m.now()
	var cacheUpdates map[string]cachedServer
	for _, r := range results {
		if r.skipped {
			continue
		}
		if r.err != nil {
			m.errs = append(m.errs, r.err)
			continue
		}
		if r.fromCache {
			m.servers[r.name] = &serverState{}
			m.registerServerTools(r.name, r.toolList)
			continue
		}
		m.servers[r.name] = &serverState{
			client:   r.client,
			lastUsed: now,
		}
		m.registerServerTools(r.name, r.toolList)
		if opts.LazyMount && r.hash != "" {
			if cacheUpdates == nil {
				cacheUpdates = make(map[string]cachedServer)
			}
			cacheUpdates[stateEntryKey(r.name, r.hash)] = cachedServer{
				ServerName: r.name,
				ConfigHash: r.hash,
				Tools:      r.toolList,
				UpdatedAt:  now.UTC(),
			}
		}
	}
	if len(cacheUpdates) > 0 {
		mergeAndSaveState(m.statePath, cacheUpdates)
	}
	if opts.IdleTimeout > 0 {
		m.startIdleReaper()
	}
	return m
}

func (m *Manager) startIdleReaper() {
	tick := m.opts.IdleTick
	if tick <= 0 {
		tick = m.opts.IdleTimeout / 2
		if tick > 30*time.Second {
			tick = 30 * time.Second
		}
		if tick < 10*time.Millisecond {
			tick = 10 * time.Millisecond
		}
	}
	m.stopReaper = make(chan struct{})
	m.reaperDone = make(chan struct{})
	go func() {
		defer close(m.reaperDone)
		ticker := time.NewTicker(tick)
		defer ticker.Stop()
		for {
			select {
			case <-m.stopReaper:
				return
			case <-ticker.C:
				m.unloadIdle()
			}
		}
	}()
}

func (m *Manager) unloadIdle() {
	if m.opts.IdleTimeout <= 0 {
		return
	}
	now := m.now()
	var toClose []*Client

	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return
	}
	for name, st := range m.servers {
		if st == nil || st.client == nil {
			continue
		}
		if sc, ok := m.configs[name]; ok && sc.Keep {
			continue
		}
		if st.inflight > 0 {
			continue
		}
		if now.Sub(st.lastUsed) >= m.opts.IdleTimeout {
			toClose = append(toClose, st.client)
			st.client = nil
		}
	}
	m.mu.Unlock()

	for _, c := range toClose {
		_ = c.Close()
	}
}

type preparedTool struct {
	tool      Tool
	localName string
	schema    json.RawMessage
}

func (m *Manager) registerServerTools(serverName string, toolList []Tool) {
	prepared := make([]preparedTool, 0, len(toolList))
	for _, tool := range toolList {
		prepared = append(prepared, preparedTool{
			tool:      tool,
			localName: exposedToolName(serverName, tool.Name),
			schema:    normalizeSchema(tool.InputSchema),
		})
	}
	sort.Slice(prepared, func(i, j int) bool {
		if prepared[i].tool.Name != prepared[j].tool.Name {
			return prepared[i].tool.Name < prepared[j].tool.Name
		}
		if prepared[i].tool.Description != prepared[j].tool.Description {
			return prepared[i].tool.Description < prepared[j].tool.Description
		}
		return bytes.Compare(prepared[i].schema, prepared[j].schema) < 0
	})
	for _, pt := range prepared {
		tool := pt.tool
		desc := tool.Description
		if desc == "" {
			desc = fmt.Sprintf("MCP tool %s from server %s", tool.Name, serverName)
		} else {
			desc = fmt.Sprintf("[mcp:%s] %s", serverName, desc)
		}
		def := llm.Tool(pt.localName, desc, string(pt.schema))
		if _, dup := m.tools[pt.localName]; !dup {
			m.order = append(m.order, pt.localName)
		}
		m.tools[pt.localName] = boundTool{
			serverName: serverName,
			remoteName: tool.Name,
			def:        def,
		}
	}
}

func exposedToolName(server, tool string) string {
	return "mcp__" + sanitizeName(server) + "__" + sanitizeName(tool)
}

func sanitizeName(s string) string {
	var b strings.Builder
	for _, r := range s {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '_', r == '-':
			b.WriteRune(r)
		default:
			b.WriteByte('_')
		}
	}
	if b.Len() == 0 {
		return "tool"
	}
	return b.String()
}

const defaultToolSchema = `{"properties":{},"type":"object"}`

func normalizeSchema(raw json.RawMessage) json.RawMessage {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" || !json.Valid(raw) {
		return json.RawMessage(defaultToolSchema)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var parsed any
	if err := dec.Decode(&parsed); err != nil || parsed == nil {
		return json.RawMessage(defaultToolSchema)
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(parsed); err != nil {
		return json.RawMessage(defaultToolSchema)
	}
	return json.RawMessage(bytes.TrimSuffix(buf.Bytes(), []byte("\n")))
}

// Errors returns non-fatal connection errors encountered during Connect.
func (m *Manager) Errors() []error {
	if m == nil {
		return nil
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	return append([]error(nil), m.errs...)
}

// Has reports whether name is a registered MCP tool.
func (m *Manager) Has(name string) bool {
	if m == nil {
		return false
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	_, ok := m.tools[name]
	return ok
}

// Mounted reports whether serverName currently has a live mounted client.
func (m *Manager) Mounted(serverName string) bool {
	if m == nil {
		return false
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	st := m.servers[serverName]
	return st != nil && st.client != nil && st.client.Alive()
}

// ToolDefs returns the LLM tool definitions for all discovered MCP tools.
func (m *Manager) ToolDefs() []llm.ToolDef {
	if m == nil {
		return nil
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	defs := make([]llm.ToolDef, 0, len(m.order))
	for _, name := range m.order {
		defs = append(defs, m.tools[name].def)
	}
	return defs
}

// Call executes the named MCP tool, mounting the server on demand if lazily
// registered or unloaded, and transparently reconnecting once if a stdio server
// subprocess exited unexpectedly.
func (m *Manager) Call(ctx context.Context, name, argsJSON string) (string, error) {
	if m == nil {
		return "", fmt.Errorf("no MCP servers connected")
	}
	m.mu.RLock()
	closed := m.closed
	bt, ok := m.tools[name]
	m.mu.RUnlock()
	if closed {
		return "", fmt.Errorf("MCP manager is closed")
	}
	if !ok {
		return "", fmt.Errorf("unknown MCP tool %q", name)
	}

	client, err := m.beginCall(ctx, bt.serverName)
	if err != nil {
		return "", err
	}
	defer m.endCall(bt.serverName)

	out, err := client.CallTool(ctx, bt.remoteName, argsJSON)
	if err != nil && ctx.Err() == nil && !client.Alive() {
		reconnected, rerr := m.ensureClient(ctx, bt.serverName, client, false)
		if rerr != nil {
			return "", err
		}
		return reconnected.CallTool(ctx, bt.remoteName, argsJSON)
	}
	return out, err
}

func (m *Manager) beginCall(ctx context.Context, serverName string) (*Client, error) {
	return m.ensureClient(ctx, serverName, nil, true)
}

func (m *Manager) endCall(serverName string) {
	m.mu.Lock()
	if st := m.servers[serverName]; st != nil {
		if st.inflight > 0 {
			st.inflight--
		}
		st.lastUsed = m.now()
	}
	m.mu.Unlock()
}

// ensureClient connects or reconnects serverName when no live client is mounted,
// coalescing concurrent mount attempts for the same server so parallel tool
// calls never spawn duplicate MCP server subprocesses.
// When trackInflight is true, it increments inflight under the same lock before
// returning so the idle reaper cannot unload the newly mounted client before
// CallTool runs.
func (m *Manager) ensureClient(ctx context.Context, serverName string, failed *Client, trackInflight bool) (*Client, error) {
	var waitCh chan struct{}
	var sc ServerConfig
	var workDir, statePath string
	var lazy bool

	for {
		m.mu.Lock()
		if m.closed {
			m.mu.Unlock()
			return nil, fmt.Errorf("MCP manager is closed")
		}
		st := m.servers[serverName]
		if st == nil {
			st = &serverState{}
			m.servers[serverName] = st
		}
		if st.client != nil && st.client != failed && st.client.Alive() {
			if trackInflight {
				st.inflight++
			}
			st.lastUsed = m.now()
			current := st.client
			m.mu.Unlock()
			return current, nil
		}
		if st.mounting != nil {
			wait := st.mounting
			m.mu.Unlock()
			select {
			case <-wait:
				continue
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		}
		var ok bool
		sc, ok = m.configs[serverName]
		if !ok {
			m.mu.Unlock()
			return nil, fmt.Errorf("mcp server %q has no config for reconnect", serverName)
		}
		workDir = m.workDir
		lazy = m.opts.LazyMount
		statePath = m.statePath
		if st.client != nil && st.client == failed {
			st.client = nil
		}
		waitCh = make(chan struct{})
		st.mounting = waitCh
		m.mu.Unlock()
		break
	}

	releaseMount := func() {
		m.mu.Lock()
		if st := m.servers[serverName]; st != nil && st.mounting == waitCh {
			st.mounting = nil
		}
		m.mu.Unlock()
		close(waitCh)
	}

	if failed != nil {
		_ = failed.Close()
	}
	fresh, toolList, err := connectServer(ctx, serverName, sc, workDir, lazy)
	if err != nil {
		releaseMount()
		return nil, err
	}
	now := m.now()
	m.mu.Lock()
	if m.closed {
		if st := m.servers[serverName]; st != nil && st.mounting == waitCh {
			st.mounting = nil
		}
		m.mu.Unlock()
		close(waitCh)
		_ = fresh.Close()
		return nil, fmt.Errorf("MCP manager is closed")
	}
	st := m.servers[serverName]
	if st == nil {
		st = &serverState{}
		m.servers[serverName] = st
	}
	st.client = fresh
	if st.mounting == waitCh {
		st.mounting = nil
	}
	if trackInflight {
		st.inflight++
	}
	st.lastUsed = now
	if len(toolList) > 0 {
		m.registerServerTools(serverName, toolList)
	}
	m.mu.Unlock()
	close(waitCh)

	if lazy && toolList != nil {
		if hash := hashServerConfig(sc); hash != "" {
			mergeAndSaveState(statePath, map[string]cachedServer{
				stateEntryKey(serverName, hash): {
					ServerName: serverName,
					ConfigHash: hash,
					Tools:      toolList,
					UpdatedAt:  now.UTC(),
				},
			})
		}
	}
	return fresh, nil
}

// Close shuts down the idle reaper and every connected MCP server.
func (m *Manager) Close() error {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return nil
	}
	m.closed = true
	stopReaper := m.stopReaper
	reaperDone := m.reaperDone
	servers := m.servers
	m.servers = nil
	m.mu.Unlock()

	if stopReaper != nil {
		close(stopReaper)
		<-reaperDone
	}

	var errs []error
	for _, st := range servers {
		if st != nil && st.client != nil {
			if err := st.client.Close(); err != nil {
				errs = append(errs, err)
			}
		}
	}
	return errors.Join(errs...)
}
