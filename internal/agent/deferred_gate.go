package agent

import (
	"encoding/json"
	"fmt"
	"hash/fnv"

	"nook/internal/llm"
	"nook/internal/toolargs"
	"nook/internal/tools"
)

// Tool-index lookups and the tool_search loading gate, split out of
// task_run.go (which is over the file-size limit).
//
// searchedAtRequest (on taskRun) is the searched-deferred set captured
// when the current model request started; nil fails the gate closed.

// ensureToolIndex rebuilds the eager/deferred schema index whenever
// the tool partition actually changes. The cache key is a signature
// over partition, names and parameter schemas — not slice lengths —
// so a mid-turn reload that swaps a tool between eager and deferred
// at equal counts (or changes a schema in place) cannot leave a stale
// index that bypasses the gate.
func (t *taskRun) ensureToolIndex() {
	eager, deferred := t.c.toolLists()
	sig := toolPartitionSignature(eager, deferred)
	if t.eagerSchemas != nil && t.toolIndexSig == sig {
		return
	}
	t.eagerSchemas = make(map[string]json.RawMessage, len(eager))
	for _, d := range eager {
		t.eagerSchemas[d.Function.Name] = d.Function.Parameters
	}
	t.deferredSchemas = make(map[string]json.RawMessage, len(deferred))
	for _, d := range deferred {
		t.deferredSchemas[d.Function.Name] = d.Function.Parameters
	}
	t.toolIndexSig = sig
}

func toolPartitionSignature(eager, deferred []llm.ToolDef) uint64 {
	h := fnv.New64a()
	for _, part := range []struct {
		marker byte
		defs   []llm.ToolDef
	}{{'e', eager}, {'d', deferred}} {
		for _, d := range part.defs {
			h.Write([]byte{part.marker})
			h.Write([]byte(d.Function.Name))
			h.Write([]byte{0})
			h.Write(d.Function.Parameters)
			h.Write([]byte{0})
		}
	}
	return h.Sum64()
}

func (t *taskRun) isEagerTool(name string) bool {
	t.ensureToolIndex()
	_, ok := t.eagerSchemas[name]
	return ok
}

func (t *taskRun) isDeferredOrEagerTool(name string) bool {
	t.ensureToolIndex()
	if _, ok := t.deferredSchemas[name]; ok {
		return true
	}
	_, ok := t.eagerSchemas[name]
	return ok
}

func (t *taskRun) isDeferredTool(name string) bool {
	t.ensureToolIndex()
	_, ok := t.deferredSchemas[name]
	return ok
}

// denyUnloadedTool rejects a deferred tool that tool_search had not loaded
// when the current request started, before hooks, approval or execution.
// keyName/keyArgs identify the target for progress/audit; tc is the wire
// call (direct name, or the tool_call proxy envelope) the denial answers.
func (t *taskRun) denyUnloadedTool(tc llm.ToolCall, keyName, keyArgs string) {
	obs := fmt.Sprintf("Deferred tool %s has not been loaded via tool_search. Call tool_search first to load its schema, then retry via tool_call in the next request.", keyName)
	t.denyPolicyTool(tc, keyName, keyArgs, tools.AuditSourcePolicy,
		"deferred tool not loaded via tool_search",
		"tool not loaded: "+keyName,
		obs,
		fmt.Errorf("deferred tool %s has not been loaded via tool_search", keyName))
}

func (t *taskRun) validateToolArgs(name, args string) error {
	t.ensureToolIndex()
	if schema, ok := t.eagerSchemas[name]; ok {
		return toolargs.Validate(schema, args)
	}
	if schema, ok := t.deferredSchemas[name]; ok {
		return toolargs.Validate(schema, args)
	}
	return fmt.Errorf("tool %s not offered in this turn", name)
}

// denyDirectDeferredTool rejects a direct call to a deferred tool, which
// is never on the wire. The guidance differs only in whether tool_search
// has already loaded the schema (then tool_call may invoke it). It
// reports whether the call was a deferred tool and has been denied.
func (t *taskRun) denyDirectDeferredTool(tc llm.ToolCall, argsJSON string) bool {
	t.c.syncMCPToolRegistry()
	// A name present in both partitions (duplicate registration) is
	// eager: its schema is on the wire, so direct and proxy calls are
	// both allowed, consistently.
	if t.isEagerTool(tc.Function.Name) || !t.isDeferredTool(tc.Function.Name) {
		return false
	}
	if t.searchedAtRequest[tc.Function.Name] && t.c.isSearchedDeferred(tc.Function.Name) {
		t.denyPolicyTool(tc, tc.Function.Name, argsJSON, tools.AuditSourcePolicy,
			"deferred tool called directly",
			"tool not offered: "+tc.Function.Name,
			fmt.Sprintf("Deferred tool %s is loaded but not on the wire tool list. Invoke it via tool_call instead of calling it directly.", tc.Function.Name),
			fmt.Errorf("deferred tool %s must be invoked via tool_call", tc.Function.Name))
	} else {
		t.denyUnloadedTool(tc, tc.Function.Name, argsJSON)
	}
	return true
}

// denyUnloadedProxyTarget is the hard gate for tool_call: a deferred
// target is callable only if tool_search had loaded its schema before
// this request started. Eager targets are already on the wire and stay
// allowed. It runs before mode, plugin/PreToolUse hooks, approval and
// execution, and reports whether the call has been denied.
func (t *taskRun) denyUnloadedProxyTarget(tc llm.ToolCall, targetName, targetArgs string) bool {
	t.c.syncMCPToolRegistry()
	// Both checks matter: the request snapshot stops search+call in one
	// response, and the live set stops a call whose schema was searched
	// before a mid-turn reload replaced the registry (which clears it).
	// A name in both partitions is eager (schema on the wire) and is
	// allowed, matching the direct-call path.
	if !t.isEagerTool(targetName) && t.isDeferredTool(targetName) && !(t.searchedAtRequest[targetName] && t.c.isSearchedDeferred(targetName)) {
		t.denyUnloadedTool(tc, targetName, targetArgs)
		return true
	}
	return false
}
