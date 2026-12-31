package mcp

import "nook/internal/llm"

// ServerTools returns the tool definitions registered for one configured server.
func (m *Manager) ServerTools(server string) []llm.ToolDef {
	if m == nil {
		return nil
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	var defs []llm.ToolDef
	for _, name := range m.order {
		if bt := m.tools[name]; bt.serverName == server {
			defs = append(defs, bt.def)
		}
	}
	return defs
}
