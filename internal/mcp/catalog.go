package mcp

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

const catalogVersion = 1

type catalogFile struct {
	Version int                      `json:"version"`
	Servers map[string]serverCatalog `json:"servers"`
}

type serverCatalog struct {
	ConfigHash string `json:"configHash"`
	Tools      []Tool `json:"tools"`
}

func serverConfigHash(sc ServerConfig) string {
	b, err := json.Marshal(sc)
	if err != nil {
		b = []byte(fmt.Sprintf("%+v", sc))
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func loadCatalog(path string) map[string]serverCatalog {
	catalog := make(map[string]serverCatalog)
	if path == "" {
		return catalog
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return catalog
	}
	var file catalogFile
	if err := json.Unmarshal(data, &file); err != nil || file.Version != catalogVersion {
		// A corrupt or future cache only costs a reconnect; never fail startup.
		return catalog
	}
	for name, entry := range file.Servers {
		catalog[name] = entry
	}
	return catalog
}

// saveCatalog atomically persists the tool catalog. Callers surface a failure
// through the manager's error list: the mount itself already succeeded.
func (m *Manager) saveCatalog() error {
	m.mu.RLock()
	path := m.catalogPath
	if path == "" {
		m.mu.RUnlock()
		return nil
	}
	file := catalogFile{Version: catalogVersion, Servers: make(map[string]serverCatalog, len(m.catalog))}
	for name, entry := range m.catalog {
		file.Servers[name] = entry
	}
	m.mu.RUnlock()
	data, err := json.Marshal(file)
	if err != nil {
		return err
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, "mcp-state-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return nil
}
