package lsp

import (
	"context"
	"fmt"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// DefaultIdleTimeout is how long an unused LSP server stays resident before
// being unloaded to reclaim memory during long sessions.
const DefaultIdleTimeout = 15 * time.Minute

// ServerConfig configures an LSP server binary for one or more file extensions.
type ServerConfig struct {
	Command    string            `json:"command"`
	Args       []string          `json:"args,omitempty"`
	Extensions []string          `json:"extensions,omitempty"`
	LanguageID string            `json:"languageId,omitempty"`
	Env        map[string]string `json:"env,omitempty"`
	Disabled   bool              `json:"disabled,omitempty"`
}

type builtinServer struct {
	name       string
	command    string
	args       []string
	extensions []string
	languageID string
}

var defaultServers = []builtinServer{
	{name: "go", command: "gopls", extensions: []string{".go"}, languageID: "go"},
	{name: "typescript", command: "typescript-language-server", args: []string{"--stdio"}, extensions: []string{".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"}, languageID: "typescript"},
	{name: "python", command: "pyright-langserver", args: []string{"--stdio"}, extensions: []string{".py"}, languageID: "python"},
	{name: "rust", command: "rust-analyzer", extensions: []string{".rs"}, languageID: "rust"},
	{name: "cpp", command: "clangd", extensions: []string{".c", ".h", ".cc", ".cpp", ".hpp"}, languageID: "cpp"},
}

type clientState struct {
	client   *Client
	inflight int
	lastUsed time.Time
	starting chan struct{}
}

// Manager lazily starts and caches per-language LSP clients for a workspace,
// unloading idle servers after IdleTimeout.
type Manager struct {
	root   string
	custom map[string]ServerConfig

	mu          sync.Mutex
	closed      bool
	clients     map[string]*clientState // server key -> client state
	idleTimeout time.Duration
	idleTick    time.Duration
	stopReaper  chan struct{}
	reaperDone  chan struct{}
}

// NewManager creates a lazy LSP manager (zero subprocesses are started until Query is called).
func NewManager(root string, custom map[string]ServerConfig) *Manager {
	abs := root
	if a, err := filepath.Abs(root); err == nil {
		abs = a
	}
	if real, err := filepath.EvalSymlinks(abs); err == nil {
		abs = real
	}
	cp := make(map[string]ServerConfig, len(custom))
	for k, v := range custom {
		cp[k] = v
	}
	return &Manager{
		root:        abs,
		custom:      cp,
		clients:     make(map[string]*clientState),
		idleTimeout: DefaultIdleTimeout,
	}
}

// SetIdleTimeout configures automatic idle unloading (timeout <= 0 disables it).
func (m *Manager) SetIdleTimeout(timeout, tick time.Duration) {
	m.mu.Lock()
	m.idleTimeout = timeout
	m.idleTick = tick
	m.mu.Unlock()
}

// RunningCount reports how many LSP servers are currently alive.
func (m *Manager) RunningCount() int {
	if m == nil {
		return 0
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	n := 0
	for _, st := range m.clients {
		if st != nil && st.client != nil && st.client.Alive() {
			n++
		}
	}
	return n
}

func (m *Manager) ensureReaperLocked() {
	if m.idleTimeout <= 0 || m.stopReaper != nil || m.closed {
		return
	}
	tick := m.idleTick
	if tick <= 0 {
		tick = m.idleTimeout / 2
		if tick > 30*time.Second {
			tick = 30 * time.Second
		}
		if tick < 10*time.Millisecond {
			tick = 10 * time.Millisecond
		}
	}
	stop := make(chan struct{})
	done := make(chan struct{})
	m.stopReaper = stop
	m.reaperDone = done
	go func() {
		defer close(done)
		ticker := time.NewTicker(tick)
		defer ticker.Stop()
		for {
			select {
			case <-stop:
				return
			case <-ticker.C:
				m.reapIdle()
			}
		}
	}()
}

func (m *Manager) reapIdle() {
	now := time.Now()
	var toClose []*Client
	m.mu.Lock()
	if m.closed || m.idleTimeout <= 0 {
		m.mu.Unlock()
		return
	}
	for _, st := range m.clients {
		if st == nil || st.client == nil || st.inflight > 0 || st.starting != nil {
			continue
		}
		if now.Sub(st.lastUsed) >= m.idleTimeout {
			toClose = append(toClose, st.client)
			st.client = nil
		}
	}
	m.mu.Unlock()
	for _, c := range toClose {
		_ = c.Close()
	}
}

func (m *Manager) resolveServer(absPath string) (key string, cfg ServerConfig, langID string, err error) {
	ext := strings.ToLower(filepath.Ext(absPath))
	if ext == "" {
		return "", ServerConfig{}, "", fmt.Errorf("cannot determine language for %q (no file extension)", filepath.Base(absPath))
	}

	// Custom config takes precedence over built-ins (sorted for deterministic tie-breaking).
	customNames := make([]string, 0, len(m.custom))
	for name := range m.custom {
		customNames = append(customNames, name)
	}
	sort.Strings(customNames)
	for _, name := range customNames {
		sc := m.custom[name]
		if sc.Disabled {
			continue
		}
		for _, e := range sc.Extensions {
			if strings.EqualFold(e, ext) {
				lid := sc.LanguageID
				if lid == "" {
					lid = strings.TrimPrefix(ext, ".")
				}
				return "custom:" + name, sc, lid, nil
			}
		}
	}

	for _, b := range defaultServers {
		for _, e := range b.extensions {
			if e == ext {
				if override, ok := m.custom[b.name]; ok {
					if override.Disabled {
						return "", ServerConfig{}, "", fmt.Errorf("LSP server %q is disabled in config", b.name)
					}
					if override.Command != "" {
						lid := override.LanguageID
						if lid == "" {
							lid = b.languageID
						}
						return b.name, override, lid, nil
					}
				}
				if _, err := exec.LookPath(b.command); err != nil {
					return "", ServerConfig{}, "", fmt.Errorf("no LSP server installed for %s (install %q or configure lspServers)", ext, b.command)
				}
				return b.name, ServerConfig{
					Command:    b.command,
					Args:       b.args,
					Extensions: b.extensions,
					LanguageID: b.languageID,
				}, b.languageID, nil
			}
		}
	}
	return "", ServerConfig{}, "", fmt.Errorf("no LSP server configured for %s files", ext)
}

func (m *Manager) acquireClient(ctx context.Context, absPath string) (string, *Client, string, error) {
	key, cfg, langID, err := m.resolveServer(absPath)
	if err != nil {
		return "", nil, "", err
	}
	var startCh chan struct{}
	var stale *Client
	for {
		m.mu.Lock()
		if m.closed {
			m.mu.Unlock()
			return "", nil, "", fmt.Errorf("LSP manager is closed")
		}
		st := m.clients[key]
		if st == nil {
			st = &clientState{}
			m.clients[key] = st
		}
		if st.client != nil && st.client.Alive() {
			st.inflight++
			st.lastUsed = time.Now()
			c := st.client
			m.mu.Unlock()
			return key, c, langID, nil
		}
		if st.starting != nil {
			wait := st.starting
			m.mu.Unlock()
			select {
			case <-wait:
				continue
			case <-ctx.Done():
				return "", nil, "", ctx.Err()
			}
		}
		if st.client != nil {
			stale = st.client
			st.client = nil
		}
		startCh = make(chan struct{})
		st.starting = startCh
		m.mu.Unlock()
		break
	}

	releaseStart := func() {
		m.mu.Lock()
		if st := m.clients[key]; st != nil && st.starting == startCh {
			st.starting = nil
		}
		m.mu.Unlock()
		close(startCh)
	}

	if stale != nil {
		_ = stale.Close()
	}
	c, err := Start(ctx, cfg.Command, cfg.Args, m.root, cfg.Env)
	if err != nil {
		releaseStart()
		return "", nil, "", err
	}

	m.mu.Lock()
	if m.closed {
		if st := m.clients[key]; st != nil && st.starting == startCh {
			st.starting = nil
		}
		m.mu.Unlock()
		close(startCh)
		_ = c.Close()
		return "", nil, "", fmt.Errorf("LSP manager is closed")
	}
	st := m.clients[key]
	if st == nil {
		st = &clientState{}
		m.clients[key] = st
	}
	st.client = c
	st.inflight++
	st.lastUsed = time.Now()
	if st.starting == startCh {
		st.starting = nil
	}
	m.ensureReaperLocked()
	m.mu.Unlock()
	close(startCh)
	return key, c, langID, nil
}

func (m *Manager) releaseClient(key string) {
	m.mu.Lock()
	if st := m.clients[key]; st != nil {
		if st.inflight > 0 {
			st.inflight--
		}
		st.lastUsed = time.Now()
	}
	m.mu.Unlock()
}

// Query executes one LSP action ("diagnostics", "definition", "references",
// "hover", "document_symbols", "workspace_symbols") on absPath (line and
// character are 1-based; query filters workspace_symbols).
func (m *Manager) Query(ctx context.Context, action, absPath string, line, character int, query string) (string, error) {
	if real, err := filepath.EvalSymlinks(absPath); err == nil {
		absPath = real
	}
	key, client, langID, err := m.acquireClient(ctx, absPath)
	if err != nil {
		return "", err
	}
	defer m.releaseClient(key)
	switch action {
	case "diagnostics":
		diags, err := client.Diagnostics(ctx, absPath, langID)
		if err != nil {
			return "", err
		}
		if len(diags) == 0 {
			return fmt.Sprintf("No diagnostics for %s.", m.relPath(absPath)), nil
		}
		var b strings.Builder
		for _, d := range diags {
			sev := severityLabel(d.Severity)
			src := ""
			if d.Source != "" {
				src = "(" + d.Source + ") "
			}
			fmt.Fprintf(&b, "%s:%d:%d [%s] %s%s\n",
				m.relPath(absPath),
				d.Range.Start.Line+1,
				d.Range.Start.Character+1,
				sev, src, strings.TrimSpace(d.Message))
		}
		return strings.TrimSpace(b.String()), nil

	case "definition":
		if line < 1 || character < 1 {
			return "", fmt.Errorf("lsp definition requires 1-based line and character")
		}
		locs, err := client.Definition(ctx, absPath, langID, line, character)
		if err != nil {
			return "", err
		}
		if len(locs) == 0 {
			return "No definition found.", nil
		}
		return m.formatLocations(locs, 20), nil

	case "references":
		if line < 1 || character < 1 {
			return "", fmt.Errorf("lsp references requires 1-based line and character")
		}
		locs, err := client.References(ctx, absPath, langID, line, character)
		if err != nil {
			return "", err
		}
		if len(locs) == 0 {
			return "No references found.", nil
		}
		return m.formatLocations(locs, 50), nil

	case "hover":
		if line < 1 || character < 1 {
			return "", fmt.Errorf("lsp hover requires 1-based line and character")
		}
		text, err := client.Hover(ctx, absPath, langID, line, character)
		if err != nil {
			return "", err
		}
		if text == "" {
			return "No hover information.", nil
		}
		return text, nil

	case "document_symbols":
		syms, err := client.DocumentSymbols(ctx, absPath, langID)
		if err != nil {
			return "", err
		}
		if len(syms) == 0 {
			return fmt.Sprintf("No symbols found in %s.", m.relPath(absPath)), nil
		}
		return formatDocumentSymbols(syms, 100), nil

	case "workspace_symbols":
		syms, err := client.WorkspaceSymbols(ctx, query)
		if err != nil {
			return "", err
		}
		if len(syms) == 0 {
			return fmt.Sprintf("No workspace symbols matching %q.", query), nil
		}
		return m.formatWorkspaceSymbols(syms, 50), nil

	default:
		return "", fmt.Errorf("unsupported lsp action %q", action)
	}
}

func formatDocumentSymbols(syms []Symbol, limit int) string {
	var b strings.Builder
	count := 0
	truncated := false
	var walk func(list []Symbol, depth int)
	walk = func(list []Symbol, depth int) {
		for _, s := range list {
			if count >= limit {
				truncated = true
				return
			}
			count++
			if depth > 0 {
				b.WriteString(strings.Repeat("  ", depth))
			}
			startLine := s.Range.Start.Line + 1
			endLine := s.Range.End.Line + 1
			detail := ""
			if strings.TrimSpace(s.Detail) != "" {
				detail = " — " + strings.TrimSpace(s.Detail)
			}
			if endLine > startLine {
				fmt.Fprintf(&b, "[%s] %s (L%d-%d)%s\n", symbolKindName(s.Kind), s.Name, startLine, endLine, detail)
			} else {
				fmt.Fprintf(&b, "[%s] %s (L%d)%s\n", symbolKindName(s.Kind), s.Name, startLine, detail)
			}
			if len(s.Children) > 0 {
				walk(s.Children, depth+1)
			}
		}
	}
	walk(syms, 0)
	if truncated {
		fmt.Fprintf(&b, "... (truncated at %d symbols)", limit)
	}
	return strings.TrimSpace(b.String())
}

func (m *Manager) formatWorkspaceSymbols(syms []Symbol, limit int) string {
	var b strings.Builder
	shown := min(len(syms), limit)
	for i := 0; i < shown; i++ {
		s := syms[i]
		name := s.Name
		if s.ContainerName != "" {
			name = s.ContainerName + "." + name
		}
		loc := ""
		if s.URI != "" {
			loc = fmt.Sprintf("%s:%d ", m.relPath(URIToPath(s.URI)), s.Range.Start.Line+1)
		}
		fmt.Fprintf(&b, "%s[%s] %s\n", loc, symbolKindName(s.Kind), name)
	}
	if len(syms) > limit {
		fmt.Fprintf(&b, "... and %d more symbols", len(syms)-limit)
	}
	return strings.TrimSpace(b.String())
}

func (m *Manager) relPath(absPath string) string {
	if rel, err := filepath.Rel(m.root, absPath); err == nil && !strings.HasPrefix(rel, "..") {
		return filepath.ToSlash(rel)
	}
	return absPath
}

func (m *Manager) formatLocations(locs []Location, limit int) string {
	var b strings.Builder
	shown := min(len(locs), limit)
	for i := 0; i < shown; i++ {
		loc := locs[i]
		p := m.relPath(URIToPath(loc.URI))
		fmt.Fprintf(&b, "%s:%d:%d\n", p, loc.Range.Start.Line+1, loc.Range.Start.Character+1)
	}
	if len(locs) > limit {
		fmt.Fprintf(&b, "... and %d more locations", len(locs)-limit)
	}
	return strings.TrimSpace(b.String())
}

func severityLabel(s int) string {
	switch s {
	case 1:
		return "error"
	case 2:
		return "warning"
	case 3:
		return "info"
	case 4:
		return "hint"
	default:
		return "diagnostic"
	}
}

// Close shuts down the idle reaper and all running LSP servers.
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
	clients := make([]*Client, 0, len(m.clients))
	for k, st := range m.clients {
		if st != nil && st.client != nil {
			clients = append(clients, st.client)
			st.client = nil
		}
		delete(m.clients, k)
	}
	m.mu.Unlock()
	if stopReaper != nil {
		close(stopReaper)
		<-reaperDone
	}
	for _, c := range clients {
		_ = c.Close()
	}
	return nil
}
