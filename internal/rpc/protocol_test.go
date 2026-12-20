package rpc

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"nook/internal/app"
)

func TestEncodeDecodeRequest(t *testing.T) {
	req := Request{ID: "r-1", Type: "prompt", Message: "hello\nworld"}
	b, err := encodeLine(req)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(string(b), "\n") {
		t.Fatalf("encoded line has no LF: %q", b)
	}
	got, err := decodeRequest(string(b))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, req) {
		t.Fatalf("round-trip mismatch: got %+v, want %+v", got, req)
	}
}

func TestDecodeRequestErrors(t *testing.T) {
	for _, line := range []string{`not json`, `{"id":"x"}`, `{"type":""}`} {
		if _, err := decodeRequest(line); err == nil {
			t.Errorf("decodeRequest(%q) should fail", line)
		}
	}
}

func TestDecodeRequestRejectsAnIDThatExpandsPastTheFrame(t *testing.T) {
	id := strings.Repeat("<", 2<<20)
	line := `{"id":"` + id + `","type":"get_state"}`
	if _, err := decodeRequest(line); err == nil {
		t.Fatal("request id that expands past one output frame was accepted")
	}
}

func TestParseToolArgs(t *testing.T) {
	for _, input := range []string{`{"path":"x"} garbage`, `{} {}`} {
		if got := parseToolArgs(input); got != input {
			t.Fatal("trailing data was lost")
		}
	}
	v := parseToolArgs(`{"path":"t.txt"}`)
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("marshal parsed args: %v", err)
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil || m["path"] != "t.txt" {
		t.Fatalf("parsed = %#v (json=%s)", v, b)
	}
	if got := parseToolArgs(`{broken`); got != `{broken` {
		t.Fatalf("unparseable args should come back raw, got %#v", got)
	}
}

func TestCapOutput(t *testing.T) {
	short := "hello"
	if got, trunc := capOutput(short, 100); got != short || trunc {
		t.Fatalf("short text should pass through: %q %v", got, trunc)
	}
	long := strings.Repeat("x", 1000)
	got, trunc := capOutput(long, 100)
	if !trunc {
		t.Fatalf("long text should be truncated")
	}
	if !strings.Contains(got, "[truncated: 100 chars shown of 1000]") {
		t.Fatalf("truncation marker missing: %q", got)
	}
	if len(got) > 200 {
		t.Fatalf("capped output too long: %d chars", len(got))
	}
}

func TestSlashRequest(t *testing.T) {
	cases := map[string]string{
		"/quit": "quit", "/exit": "quit", "/usage": "usage", "/jobs": "jobs",
		"/clear": "clear", "/compact": "compact",
		"/help": "help", "/status": "status", "/export": "export",
		"/model": "list_models", "/image": "list_pending_images",
	}
	for line, wantType := range cases {
		cmd, ok := app.ParseSlashCommand(line)
		if !ok || cmd.RPCType != wantType {
			t.Errorf("ParseSlashCommand(%q) = (%+v, %v), want RPCType %q", line, cmd, ok, wantType)
		}
		if req := slashToRequest("id", cmd); req.Type != wantType {
			t.Errorf("slashToRequest(%q).Type = %q, want %q", line, req.Type, wantType)
		}
	}
	cmd, ok := app.ParseSlashCommand("/skill:foo")
	if !ok || cmd.RPCType != "skill" || cmd.Arg != "foo" {
		t.Errorf("ParseSlashCommand(/skill:foo) = (%+v, %v), want (skill, foo)", cmd, ok)
	}
	if req := slashToRequest("id", cmd); req.Type != "skill" || req.Name != "foo" {
		t.Errorf("slashToRequest(/skill:foo) = %+v, want skill/foo", req)
	}
	for _, line := range []string{"hello", "/foo", "/skill"} {
		if cmd, ok := app.ParseSlashCommand(line); ok {
			t.Errorf("ParseSlashCommand(%q) = %+v, want not built-in (a task)", line, cmd)
		}
	}
}
