package mcp

import (
	"context"
	"fmt"
	"sort"
	"sync"
	"time"
)

// Lazy mounting: MCP servers are started on first use and their tool catalog
// is cached across runs, so a session pays neither the subprocess cost nor the
// tool-discovery round-trip for servers it never calls. Cached tool definitions
// stay registered while a server is unloaded, and Call remounts it.
const (
	// DefaultIdleUnload is how long a lazily mounted server may sit idle
	// before its client is closed.
	DefaultIdleUnload = 15 * time.Minute
	maxIdleTick       = 30 * time.Second
	minIdleTick       = 50 * time.Millisecond
)

// ConnectLazy starts MCP servers on demand. A server whose config is unchanged
// and whose tool catalog is cached is not started until one of its tools is
// called; keep servers and servers with no cache are connected at startup (the
// first run behaves like Connect and fills the cache). idle > 0 unloads idle
// non-keep servers while leaving their cached tools registered.
func ConnectLazy(ctx context.Context, configs map[string]ServerConfig, workDir, statePath string, idle time.Duration) *Manager {
	m := newManager(configs, workDir)
	m.catalogPath = statePath
	m.catalog = loadCatalog(statePath)
	m.lastUsed = make(map[string]time.Time)
	names := make([]string, 0, len(configs))
	for name, sc := range configs {
		if sc.Disabled {
			continue
		}
		names = append(names, name)
	}
	sort.Strings(names)

	type mountResult struct {
		name     string
		client   *Client
		toolList []Tool
		err      error
	}
	results := make([]mountResult, len(names))
	var wg sync.WaitGroup
	for i, name := range names {
		sc := configs[name]
		cached, hasCache := m.catalog[name]
		needConnect := sc.Keep || !hasCache || cached.ConfigHash != serverConfigHash(sc)
		if !needConnect {
			m.registerServerTools(name, cached.Tools)
			continue
		}
		wg.Add(1)
		go func(idx int, serverName string, cfg ServerConfig) {
			defer wg.Done()
			client, toolList, err := connectServer(ctx, serverName, cfg, workDir, true)
			results[idx] = mountResult{name: serverName, client: client, toolList: toolList, err: err}
		}(i, name, sc)
	}
	wg.Wait()

	changed := false
	for _, r := range results {
		if r.name == "" {
			continue
		}
		if r.err != nil {
			m.recordError(r.err)
			// A stale cache is better than tools vanishing because one
			// connection failed; the old hash keeps the retry next run.
			if cached, ok := m.catalog[r.name]; ok {
				m.registerServerTools(r.name, cached.Tools)
			}
			continue
		}
		m.clients[r.name] = r.client
		m.registerServerTools(r.name, r.toolList)
		m.catalog[r.name] = serverCatalog{
			ConfigHash: serverConfigHash(configs[r.name]),
			Tools:      r.toolList,
		}
		m.lastUsed[r.name] = time.Now()
		changed = true
	}
	// Forget servers that were removed from the config.
	for name := range m.catalog {
		if _, ok := configs[name]; !ok {
			delete(m.catalog, name)
			changed = true
		}
	}
	if changed {
		if err := m.saveCatalog(); err != nil {
			m.recordError(err)
		}
	}
	m.startIdleLoop(idle)
	return m
}

// ensureClient returns a live client for serverName, mounting the server when
// it is not running and refreshing its cached tool list.
func (m *Manager) ensureClient(ctx context.Context, serverName string) (*Client, error) {
	m.mu.RLock()
	if m.closed {
		m.mu.RUnlock()
		return nil, fmt.Errorf("MCP manager is closed")
	}
	if c := m.clients[serverName]; c != nil && c.Alive() {
		m.mu.RUnlock()
		m.touch(serverName)
		return c, nil
	}
	sc, ok := m.configs[serverName]
	workDir := m.workDir
	m.mu.RUnlock()
	if !ok {
		return nil, fmt.Errorf("mcp server %q has no config", serverName)
	}

	client, toolList, err := connectServer(ctx, serverName, sc, workDir, true)
	if err != nil {
		m.recordError(err)
		return nil, err
	}
	var stale *Client
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		_ = client.Close()
		return nil, fmt.Errorf("MCP manager is closed")
	}
	if current := m.clients[serverName]; current != nil && current.Alive() {
		m.mu.Unlock()
		_ = client.Close()
		return current, nil
	}
	stale = m.clients[serverName]
	m.clients[serverName] = client
	m.unregisterServerTools(serverName)
	m.registerServerTools(serverName, toolList)
	if m.catalog != nil {
		m.catalog[serverName] = serverCatalog{
			ConfigHash: serverConfigHash(sc),
			Tools:      toolList,
		}
	}
	if m.lastUsed != nil {
		m.lastUsed[serverName] = time.Now()
	}
	m.mu.Unlock()
	if stale != nil {
		// The old client is dead but may still own transport resources.
		_ = stale.Close()
	}
	if err := m.saveCatalog(); err != nil {
		m.recordError(err)
	}
	return client, nil
}

func (m *Manager) touch(serverName string) {
	m.mu.Lock()
	if m.lastUsed != nil {
		m.lastUsed[serverName] = time.Now()
	}
	m.mu.Unlock()
}

// maxRecordedErrors bounds the error list a long-lived session can accumulate.
const maxRecordedErrors = 64

func (m *Manager) recordError(err error) {
	if err == nil {
		return
	}
	m.mu.Lock()
	if len(m.errs) >= maxRecordedErrors {
		m.errs = m.errs[len(m.errs)-maxRecordedErrors+1:]
	}
	m.errs = append(m.errs, err)
	m.mu.Unlock()
}

func (m *Manager) endCall(serverName string) {
	m.mu.Lock()
	if m.inflight[serverName] > 0 {
		m.inflight[serverName]--
		if m.inflight[serverName] == 0 {
			delete(m.inflight, serverName)
		}
	}
	m.mu.Unlock()
}

func (m *Manager) startIdleLoop(idle time.Duration) {
	if idle <= 0 {
		return
	}
	m.idleTimeout = idle
	tick := idle / 2
	if tick > maxIdleTick {
		tick = maxIdleTick
	}
	if tick < minIdleTick {
		tick = minIdleTick
	}
	stop := make(chan struct{})
	done := make(chan struct{})
	m.stopIdle = stop
	m.idleDone = done
	go func() {
		defer close(done)
		ticker := time.NewTicker(tick)
		defer ticker.Stop()
		for {
			select {
			case <-stop:
				return
			case <-ticker.C:
				m.unloadIdle()
			}
		}
	}()
}

func (m *Manager) unloadIdle() {
	now := time.Now()
	var toClose []*Client
	m.mu.Lock()
	for name, client := range m.clients {
		if sc, ok := m.configs[name]; ok && sc.Keep {
			continue
		}
		if m.inflight[name] > 0 {
			// A call is running; closing its transport would turn one
			// side effect into a retry and possibly two.
			continue
		}
		if last, ok := m.lastUsed[name]; ok && now.Sub(last) < m.idleTimeout {
			continue
		}
		toClose = append(toClose, client)
		delete(m.clients, name)
	}
	m.mu.Unlock()
	for _, client := range toClose {
		_ = client.Close()
	}
}

func (m *Manager) stopIdleLoop() {
	m.mu.Lock()
	stop := m.stopIdle
	done := m.idleDone
	m.stopIdle, m.idleDone = nil, nil
	m.mu.Unlock()
	if stop != nil {
		close(stop)
	}
	if done != nil {
		<-done
	}
}
