package mcp

import "testing"

func TestServerTools(t *testing.T) {
	m := &Manager{tools: map[string]boundTool{}}
	m.registerServerTools("db", []Tool{{Name: "query"}})
	m.registerServerTools("mail", []Tool{{Name: "send"}})
	got := m.ServerTools("db")
	if len(got) != 1 || got[0].Function.Name != "mcp__db__query" {
		t.Fatalf("ServerTools(db) = %+v", got)
	}
	if m.ServerTools("nope") != nil || (*Manager)(nil).ServerTools("db") != nil {
		t.Fatal("unknown server or nil manager must have no tools")
	}
}
