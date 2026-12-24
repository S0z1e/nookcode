package mcp

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const stateVersion = 1

type cachedServer struct {
	ServerName string    `json:"serverName,omitempty"`
	ConfigHash string    `json:"configHash"`
	Tools      []Tool    `json:"tools"`
	UpdatedAt  time.Time `json:"updatedAt,omitempty"`
}

type mcpState struct {
	Version int                     `json:"version"`
	Servers map[string]cachedServer `json:"servers"`
}

func newEmptyState() *mcpState {
	return &mcpState{
		Version: stateVersion,
		Servers: make(map[string]cachedServer),
	}
}

func defaultStatePath() string {
	if p := strings.TrimSpace(os.Getenv("NOOK_MCP_STATE")); p != "" {
		return p
	}
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return ""
	}
	return filepath.Join(home, ".nook", "mcp-state.json")
}

// hashServerConfig returns a deterministic SHA-256 hex digest of ServerConfig.
// Go's encoding/json sorts map keys lexicographically, so marshaling ServerConfig
// produces canonical bytes for identical configurations.
func hashServerConfig(sc ServerConfig) string {
	raw, err := json.Marshal(sc)
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

// stateEntryKey scopes cache entries by both server name and config hash so
// different workspaces using the same server name with different configs do not
// overwrite or evict each other.
func stateEntryKey(serverName, configHash string) string {
	return serverName + ":" + configHash
}

func (s *mcpState) get(serverName, configHash string) ([]Tool, bool) {
	if s == nil || configHash == "" {
		return nil, false
	}
	entry, ok := s.Servers[stateEntryKey(serverName, configHash)]
	if !ok || entry.ConfigHash != configHash {
		return nil, false
	}
	return entry.Tools, true
}

func loadState(path string) *mcpState {
	if path == "" {
		return newEmptyState()
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return newEmptyState()
	}
	var st mcpState
	if err := json.Unmarshal(data, &st); err != nil {
		return newEmptyState()
	}
	if st.Version != stateVersion || st.Servers == nil {
		return newEmptyState()
	}
	return &st
}

// mergeAndSaveState loads any existing state on disk, merges updates into it
// without deleting entries for servers from other workspaces, and writes the
// result atomically. Errors are ignored so cache I/O never breaks MCP usage.
func mergeAndSaveState(path string, updates map[string]cachedServer) {
	if path == "" || len(updates) == 0 {
		return
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return
	}
	st := loadState(path)
	for k, v := range updates {
		st.Servers[k] = v
	}
	data, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return
	}
	tmp, err := os.CreateTemp(dir, ".mcp-state-*.tmp")
	if err != nil {
		return
	}
	tmpPath := tmp.Name()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpPath)
		return
	}
	if err := tmp.Chmod(0o600); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpPath)
		return
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return
	}
	if err := os.Rename(tmpPath, path); err != nil {
		_ = os.Remove(tmpPath)
	}
}
