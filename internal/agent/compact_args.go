package agent

import (
	"encoding/json"
	"fmt"
	"strings"

	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/textutil"
	"nook/internal/tools"
)

// prunedArgMinSaving is the smallest net byte saving that justifies replacing
// a tool-call argument body with a stub at a checkpoint. Below it the stub
// (which must stay explicit so the model does not mistake it for the real
// body) saves too little to be worth losing the verbatim record.
const prunedArgMinSaving = 1024

// prunedArgStub is the harness-generated replacement for a pruned argument
// body. It is never empty: an empty write content or edit text would read as
// "the file was written empty", inviting the model to rely on a false memory
// instead of re-reading the file.
func prunedArgStub(tool, field string, originalBytes int, targets []string) string {
	where := ""
	if len(targets) > 0 {
		where = " for " + strings.Join(targets, ", ")
	}
	return fmt.Sprintf("[harness: earlier %s %s%s pruned to save context; original %d bytes; re-read the file or use git diff instead of relying on memory]",
		tool, field, where, originalBytes)
}

const (
	// prunedArgMaxPatchTargets caps how many apply_patch target paths a stub
	// lists individually before summarising the rest as "+N more".
	prunedArgMaxPatchTargets = 8
	// prunedArgPatchTargetsMaxBytes caps the total bytes of listed target
	// paths so a patch touching many files cannot make the stub itself large.
	prunedArgPatchTargetsMaxBytes = 256
)

// escapeStubTarget makes a model-supplied patch target path safe to embed
// inside the bracketed harness stub: brackets, quotes, backslashes and
// control characters are backslash-escaped so a crafted path cannot close
// the harness label and pose as harness or instruction text after it.
// Bidi controls and zero-width/format characters (U+202A-202E, U+2066-2069,
// U+200B-200F, U+FEFF) are collapsed to spaces via sanitizeApprovalDisplay,
// the same sanitization approval prompts use, so a crafted path cannot
// visually reorder or hide stub text. Ordinary paths render identically.
func escapeStubTarget(p string) string {
	var b strings.Builder
	for _, r := range sanitizeApprovalDisplay(p) {
		switch {
		case r == '\\' || r == '[' || r == ']' || r == '"':
			b.WriteByte('\\')
			b.WriteRune(r)
		case r < 0x20 || r == 0x7f:
			b.WriteByte(' ')
		default:
			b.WriteRune(r)
		}
	}
	return b.String()
}

// boundedPatchTargets renders apply_patch target paths for the stub, capping
// count and total length so a patch touching many files cannot make the stub
// itself large. Paths are model-supplied, so collapse them to one line and
// escape them for the bracketed stub label. The "+N more" count covers only
// deduped, non-empty paths actually omitted.
func boundedPatchTargets(patch string) []string {
	paths := tools.PatchTargetPaths(patch)
	seen := make(map[string]bool, len(paths))
	var out []string
	total, omitted := 0, 0
	for _, p := range paths {
		p = escapeStubTarget(strings.NewReplacer("\n", " ", "\r", " ").Replace(p))
		if p == "" || seen[p] {
			continue
		}
		seen[p] = true
		if len(out) == 0 && len(p) > prunedArgPatchTargetsMaxBytes {
			// A single very long first path is truncated rather than
			// dropped, so the stub still names a target.
			p = textutil.Prefix(p, prunedArgPatchTargetsMaxBytes-3) + "..."
		}
		if len(out) >= prunedArgMaxPatchTargets || total+len(p) > prunedArgPatchTargetsMaxBytes {
			omitted++
			continue
		}
		out = append(out, p)
		total += len(p)
	}
	if omitted > 0 {
		out = append(out, fmt.Sprintf("+%d more", omitted))
	}
	return out
}

// marshalJSONNoHTMLEscape marshals v without HTML-escaping <, > and &.
// The default json.Marshal escapes them as \u003c etc. (6x expansion),
// including inside untouched json.RawMessage fields, which could make
// stubbed arguments larger than the originals they replace.
func marshalJSONNoHTMLEscape(v any) (string, error) {
	var b strings.Builder
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return "", err
	}
	return strings.TrimSuffix(b.String(), "\n"), nil
}

// stubArgumentFields replaces large body fields of one tool's arguments with
// explicit stubs, preserving every other field verbatim. It returns the new
// arguments JSON and whether anything was stubbed. Arguments that do not
// parse as a JSON object, or whose bodies are all below the saving
// threshold, are returned unchanged. originalLen is the byte length of the
// serialized arguments the fields came from; the stubbed result is only
// accepted when it is at least prunedArgMinSaving bytes smaller, so
// re-serialization can never make pruning grow the arguments.
func stubArgumentFields(tool string, fields map[string]json.RawMessage, originalLen int) (string, bool) {
	var bodies []string
	switch tool {
	case "write":
		bodies = []string{"content"}
	case "edit":
		bodies = []string{"oldText", "newText"}
	case tools.ApplyPatchTool:
		bodies = []string{"patch"}
	default:
		return "", false
	}
	changed := false
	for _, field := range bodies {
		raw, ok := fields[field]
		if !ok {
			continue
		}
		var body string
		if json.Unmarshal(raw, &body) != nil {
			continue
		}
		var targets []string
		if tool == tools.ApplyPatchTool {
			targets = boundedPatchTargets(body)
		}
		stub := prunedArgStub(tool, field, len(body), targets)
		if len(body)-len(stub) < prunedArgMinSaving {
			continue
		}
		encoded, err := marshalJSONNoHTMLEscape(stub)
		if err != nil {
			continue
		}
		fields[field] = json.RawMessage(encoded)
		changed = true
	}
	if !changed {
		return "", false
	}
	out, err := marshalJSONNoHTMLEscape(fields)
	if err != nil || originalLen-len(out) < prunedArgMinSaving {
		return "", false
	}
	return out, true
}

// stubToolCallArguments returns checkpoint-pruned arguments for a write,
// edit or apply_patch call, unwrapping the deferred tool_call proxy so a
// deferred write is treated the same as an eager one. The result stays valid
// JSON and schema-valid: stub bodies are non-empty (satisfying minLength),
// and path/overwrite/startLine/endLine and any other fields are preserved.
func stubToolCallArguments(name, arguments string) (string, bool) {
	if name == tools.ToolCallTool {
		innerName, innerArguments, err := unwrapToolCallProxy(arguments)
		if err != nil {
			return "", false
		}
		var innerArgs map[string]json.RawMessage
		if json.Unmarshal([]byte(innerArguments), &innerArgs) != nil || innerArgs == nil {
			return "", false
		}
		stubbed, ok := stubArgumentFields(innerName, innerArgs, len(innerArguments))
		if !ok {
			return "", false
		}
		var fields map[string]json.RawMessage
		if json.Unmarshal([]byte(arguments), &fields) != nil || fields == nil {
			return "", false
		}
		fields["arguments"] = json.RawMessage(stubbed)
		out, err := marshalJSONNoHTMLEscape(fields)
		if err != nil || len(arguments)-len(out) < prunedArgMinSaving {
			return "", false
		}
		return out, true
	}
	var fields map[string]json.RawMessage
	if json.Unmarshal([]byte(arguments), &fields) != nil || fields == nil {
		return "", false
	}
	return stubArgumentFields(name, fields, len(arguments))
}

// argPruneAccounting carries pruneCheckpointWithStats' reclaim accounting
// into pruneArgsAt, mirroring how pruneAt credits a pruned result: the
// prompt estimate counts argument bytes verbatim, so the byte delta is the
// exact credit. Pointers share the caller's running totals.
type argPruneAccounting struct {
	totalBytes, lastTokens, prunedCount *int
	reclaimed, prunedAny, pvValid       *bool
	pv                                  *[]llm.Message
	anchored                            bool
	reclaimTarget                       int
	tokensFor                           func(int) int
	contextTokens                       func([]llm.Message) int
	promptViewRepaired                  func([]llm.Message) []llm.Message
}

// pruneArgsAt replaces one older tool call's argument bodies with stubs.
// ToolCalls and ToolInvocations slices are copied before mutating because
// RepairToolBatches shares them with the caller's history, which must stay
// untouched if pruning is not committed. The embedded invocation record
// for this call instance (matched by CallIndex as well as ToolCallID, so a
// same-ID sibling call's record is never stubbed) has its
// OriginalArguments and Arguments stubbed too, so the copies that can
// reach the model do not retain the full bodies. Two persisted
// copies are deliberately not rewritten: ToolInvocations[].Rewrites[].
// Arguments and AnthropicContent[].Input may still retain full bodies in
// the persisted checkpoint. Those are never sent to the model, so the only
// consequence is checkpoint size, not context.
func (a *argPruneAccounting) pruneArgsAt(out []llm.Message, i, callIndex int, stubbed string) {
	call := out[i].ToolCalls[callIndex]
	calls := append([]llm.ToolCall(nil), out[i].ToolCalls...)
	calls[callIndex].Function.Arguments = stubbed
	out[i].ToolCalls = calls
	if len(out[i].ToolInvocations) > 0 {
		invs := append([]llm.ToolInvocation(nil), out[i].ToolInvocations...)
		for j := range invs {
			// CallIndex is the index into this message's ToolCalls
			// (task_run.go records it that way and session validation
			// enforces ToolCalls[CallIndex].ID == ToolCallID), so it
			// identifies the call instance even when two calls share
			// a ToolCallID. Matching on the ID alone would stub a
			// failed sibling's invocation record too.
			if invs[j].CallIndex != callIndex || invs[j].ToolCallID != call.ID {
				continue
			}
			if s, ok := stubToolCallArguments(invs[j].ToolName, invs[j].OriginalArguments); ok {
				invs[j].OriginalArguments = s
			}
			if s, ok := stubToolCallArguments(invs[j].ToolName, invs[j].Arguments); ok {
				invs[j].Arguments = s
			}
		}
		out[i].ToolInvocations = invs
	}
	*a.prunedAny = true
	*a.prunedCount++
	pv := *a.pv
	if !a.anchored {
		*a.totalBytes += len(stubbed) - len(call.Function.Arguments)
		*a.lastTokens = a.tokensFor(*a.totalBytes)
		*a.reclaimed = *a.lastTokens <= a.reclaimTarget
	} else if *a.pvValid && len(pv) == len(out) && pv[i].Role == out[i].Role && pv[i].Kind == out[i].Kind &&
		len(pv[i].ToolCalls) == len(calls) && pv[i].ToolCalls[callIndex].ID == call.ID {
		pvCalls := append([]llm.ToolCall(nil), pv[i].ToolCalls...)
		*a.totalBytes += len(stubbed) - len(pvCalls[callIndex].Function.Arguments)
		pvCalls[callIndex].Function.Arguments = stubbed
		pv[i].ToolCalls = pvCalls
		*a.lastTokens = a.tokensFor(*a.totalBytes)
		if *a.lastTokens <= a.reclaimTarget {
			*a.lastTokens = a.contextTokens(pv)
			*a.reclaimed = *a.lastTokens <= a.reclaimTarget
		}
	} else {
		*a.pvValid = false
		*a.lastTokens = a.contextTokens(a.promptViewRepaired(out))
		*a.reclaimed = *a.lastTokens <= a.reclaimTarget
	}
}

// pruneArgumentBodies stubs large write/edit/apply_patch argument bodies of
// calls older than the newest batch. Failed calls keep their arguments:
// unlike a resolved failure's output, the attempted body is the diagnostic
// record of what was tried. Calls without a recorded successful result
// (pending, interrupted, not executed) are likewise left alone. Calls at
// or before the latest checkpoint are also skipped, conservatively: the
// prompt view only drops superseded checkpoint markers, so pre-checkpoint
// calls may still be sent; skipping them forgoes possible reclaim rather
// than rewriting pre-checkpoint history.
func pruneArgumentBodies(out, source []llm.Message, newestBatch int, reclaimed func() bool, pruneArgsAt func(out []llm.Message, i, callIndex int, stubbed string)) {
	// Success is keyed to the specific call instance, paired with the
	// result in its own batch segment. Keying by tool-call ID alone
	// would let a later successful call that reuses an ID (crafted or
	// resumed history) mark an earlier failed call with the same ID as
	// successful and stub the failed call's diagnostic arguments.
	// Within a segment, results pair to call instances in order: the
	// first result for an ID belongs to the first unmatched call with
	// that ID, the second to the next, and so on. Pairing reads the
	// pre-repair source history, deliberately diverging from
	// RepairToolBatches, which collapses duplicate IDs
	// last-result-wins because it only needs one provider-valid result
	// per call; by the time pruning runs on the repaired history an
	// [error, success] pair sharing an ID has already become two
	// successes. Pruning instead decides per instance whether the
	// attempted body is a failed call's diagnostic record, so that
	// pair must retain the first call and may stub only the second.
	// Call instances are matched between source and repaired history
	// by assistant-message ordinal plus call index: repair preserves
	// assistant messages in order, so ordinals line up even though
	// message indexes shift when orphan results drop or interrupted
	// results are inserted.
	type callRef struct{ assistant, call int }
	successful := make(map[callRef]bool)
	assistantOrdinal := -1
	for i := range source {
		if source[i].Role != "assistant" {
			continue
		}
		assistantOrdinal++
		if len(source[i].ToolCalls) == 0 {
			continue
		}
		results := make(map[string][]llm.Message, len(source[i].ToolCalls))
		for k := i + 1; k < len(source); k++ {
			next := source[k]
			if next.Role == "assistant" || (next.Role == "user" && session.IsTurnStart(next)) {
				break
			}
			if next.Role == "tool" {
				results[next.ToolCallID] = append(results[next.ToolCallID], next)
			}
		}
		matched := make(map[string]int, len(results))
		for j, call := range source[i].ToolCalls {
			queue := results[call.ID]
			if matched[call.ID] >= len(queue) {
				continue
			}
			m := queue[matched[call.ID]]
			matched[call.ID]++
			if !m.ToolError && m.Kind != session.SubtaskResultKind &&
				m.Kind != guidanceDeferredKind && m.Kind != notExecutedKind && m.Kind != stopPendingKind {
				successful[callRef{assistantOrdinal, j}] = true
			}
		}
	}
	ordinals := make([]int, len(out))
	assistantOrdinal = -1
	for i := range out {
		if out[i].Role == "assistant" {
			assistantOrdinal++
		}
		ordinals[i] = assistantOrdinal
	}
	for i := lastCheckpointIndex(out) + 1; !reclaimed() && i < newestBatch; i++ {
		if out[i].Role != "assistant" {
			continue
		}
		for j, call := range out[i].ToolCalls {
			if reclaimed() {
				break
			}
			if !successful[callRef{ordinals[i], j}] {
				continue
			}
			if stubbed, ok := stubToolCallArguments(call.Function.Name, call.Function.Arguments); ok {
				pruneArgsAt(out, i, j, stubbed)
			}
		}
	}
}
