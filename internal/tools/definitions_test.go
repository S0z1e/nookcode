package tools

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestDelegateDescriptionGuidance(t *testing.T) {
	var desc string
	for _, def := range Defs() {
		if def.Function.Name == DelegateTool {
			desc = def.Function.Description
		}
	}
	if desc == "" {
		t.Fatal("delegate tool is not defined")
	}
	for _, want := range []string{"pass resume instead of starting over", "do not poll", "status line", "verify the key claims"} {
		if !strings.Contains(desc, want) {
			t.Fatalf("delegate description missing %q: %s", want, desc)
		}
	}
}

// The memory tool schema advertises the same tag caps Save enforces.
func TestMemoryToolSchemaTagCaps(t *testing.T) {
	var params json.RawMessage
	for _, def := range Defs() {
		if def.Function.Name == MemoryTool {
			params = def.Function.Parameters
		}
	}
	if params == nil {
		t.Fatal("memory tool is not defined")
	}
	var schema struct {
		Properties struct {
			Tags struct {
				MaxItems int `json:"maxItems"`
				Items    struct {
					MaxLength int `json:"maxLength"`
				} `json:"items"`
			} `json:"tags"`
		} `json:"properties"`
	}
	if err := json.Unmarshal(params, &schema); err != nil {
		t.Fatal(err)
	}
	if schema.Properties.Tags.MaxItems != 32 || schema.Properties.Tags.Items.MaxLength != 64 {
		t.Fatalf("memory tags schema = maxItems %d maxLength %d, want 32/64",
			schema.Properties.Tags.MaxItems, schema.Properties.Tags.Items.MaxLength)
	}
}
