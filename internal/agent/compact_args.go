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

// prunedFailedArgMinSaving is the net saving that justifies stubbing a
// failed call's argument bodies even when no later success resolved the
// failure. It is far above prunedArgMinSaving: small failed bodies stay
// verbatim as the diagnostic record of what was tried, while a huge one
// has decayed diagnostic value by checkpoint time and the error result
// itself remains subject to normal result pruning.
const prunedFailedArgMinSaving = 8 * 1024

// prunedArgStub is the harness-generated replacement for a pruned argument
// body. It is never empty: an empty write content or edit text would read as
// "the file was written empty", inviting the model to rely on a false memory
// instead of re-reading the file.
func prunedArgStub(tool, field string, originalBytes int, targets []string, failed bool) string {
	where := ""
	if len(targets) > 0 {
		where = " for " + strings.Join(targets, ", ")
	}
	kind := ""
	if failed {
		kind = "failed "
	}
	return fmt.Sprintf("[harness: earlier %s%s %s%s pruned to save context; original %d bytes; re-read the file or use git diff instead of relying on memory]",
		kind, tool, field, where, originalBytes)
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
// accepted when it is at least minNetSaving bytes smaller, so
// re-serialization can never make pruning grow the arguments. A field
// stubs only when its own saving clears fieldMinSaving. For the call
// itself both bars are prunedArgMinSaving, with minNetSaving higher for
// an unresolved failed call (see prunedFailedArgMinSaving), where the
// total reclaim must justify losing the diagnostic record. Persisted
// copies of an already-stubbed call use bars of 1 (see
// stubPersistedCopyArguments): any strict shrink is worth taking.
func stubArgumentFields(tool string, fields map[string]json.RawMessage, originalLen int, failed bool, minNetSaving, fieldMinSaving int) (string, bool) {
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
		stub := prunedArgStub(tool, field, len(body), targets, failed)
		if len(body)-len(stub) < fieldMinSaving {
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
	if err != nil || originalLen-len(out) < minNetSaving {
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
	return stubToolCallArgumentsFailed(name, arguments, false, prunedArgMinSaving)
}

// stubToolCallArgumentsFailed is stubToolCallArguments for a call whose
// outcome is known: failed calls get a stub that says so, and an
// unresolved failure must clear the higher minNetSaving bar.
func stubToolCallArgumentsFailed(name, arguments string, failed bool, minNetSaving int) (string, bool) {
	return stubToolCallArgumentsThresholds(name, arguments, failed, minNetSaving, prunedArgMinSaving)
}

// stubPersistedCopyArguments stubs a persisted copy (invocation record,
// rewrite, AnthropicContent Input) of a call that has already been found
// eligible and stubbed. The eligibility decision was made on the call
// itself, so the copy needs no saving threshold of its own: stub whenever
// doing so strictly shrinks the copy. A threshold here would let a
// hook-expanded copy just under the bar retain its full body in the
// persisted checkpoint, partially defeating the stubbing. A copy too
// small to shrink (the stub would grow it) stays verbatim.
func stubPersistedCopyArguments(name, arguments string, failed bool) (string, bool) {
	return stubToolCallArgumentsThresholds(name, arguments, failed, 1, 1)
}

// stubRewriteArguments stubs one invocation rewrite copy. Deferred
// tool_call invocations store the wrapped proxy envelope in
// OriginalArguments/Arguments but the unwrapped target arguments in
// Rewrites (task_run appends the bound target args), so when the
// envelope form does not stub, fall back to the inner tool name
// unwrapped from OriginalArguments.
func stubRewriteArguments(inv llm.ToolInvocation, arguments string, failed bool) (string, bool) {
	if s, ok := stubPersistedCopyArguments(inv.ToolName, arguments, failed); ok {
		return s, true
	}
	if inv.ToolName != tools.ToolCallTool {
		return "", false
	}
	innerName, _, err := unwrapToolCallProxy(inv.OriginalArguments)
	if err != nil {
		return "", false
	}
	return stubPersistedCopyArguments(innerName, arguments, failed)
}

func stubToolCallArgumentsThresholds(name, arguments string, failed bool, minNetSaving, fieldMinSaving int) (string, bool) {
	if name == tools.ToolCallTool {
		innerName, innerArguments, err := unwrapToolCallProxy(arguments)
		if err != nil {
			return "", false
		}
		var innerArgs map[string]json.RawMessage
		if json.Unmarshal([]byte(innerArguments), &innerArgs) != nil || innerArgs == nil {
			return "", false
		}
		stubbed, ok := stubArgumentFields(innerName, innerArgs, len(innerArguments), failed, minNetSaving, fieldMinSaving)
		if !ok {
			return "", false
		}
		var fields map[string]json.RawMessage
		if json.Unmarshal([]byte(arguments), &fields) != nil || fields == nil {
			return "", false
		}
		fields["arguments"] = json.RawMessage(stubbed)
		out, err := marshalJSONNoHTMLEscape(fields)
		if err != nil || len(arguments)-len(out) < minNetSaving {
			return "", false
		}
		return out, true
	}
	var fields map[string]json.RawMessage
	if json.Unmarshal([]byte(arguments), &fields) != nil || fields == nil {
		return "", false
	}
	return stubArgumentFields(name, fields, len(arguments), failed, minNetSaving, fieldMinSaving)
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
// ToolCalls, ToolInvocations and AnthropicContent slices are copied before
// mutating because RepairToolBatches shares them with the caller's
// history, which must stay untouched if pruning is not committed. The
// embedded invocation record for this call instance (matched by CallIndex
// as well as ToolCallID, so a same-ID sibling call's record is never
// stubbed) has its OriginalArguments, Arguments and every Rewrites entry
// stubbed too. The matching AnthropicContent tool_use block's Input is
// stubbed as well: blocks carry no CallIndex, so the n-th block with this
// ID is paired with the n-th call with this ID, and only when the counts
// agree. Anthropic replay overwrites tool_use Input from the ToolCalls
// arguments, so these copies never change model-sent content; stubbing
// them only shrinks the persisted checkpoint (a retained multi-MiB copy
// would otherwise force summary fallback), so they earn no prompt reclaim
// credit and do not increment the pruned count. Copies stub on any strict
// shrink (stubPersistedCopyArguments), without re-applying the call's
// saving thresholds to their own lengths.
func (a *argPruneAccounting) pruneArgsAt(out []llm.Message, i, callIndex int, stubbed string, failed bool) {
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
			if s, ok := stubPersistedCopyArguments(invs[j].ToolName, invs[j].OriginalArguments, failed); ok {
				invs[j].OriginalArguments = s
			}
			if s, ok := stubPersistedCopyArguments(invs[j].ToolName, invs[j].Arguments, failed); ok {
				invs[j].Arguments = s
			}
			if len(invs[j].Rewrites) > 0 {
				rewrites := append([]llm.ArgumentRewrite(nil), invs[j].Rewrites...)
				for k := range rewrites {
					if s, ok := stubRewriteArguments(invs[j], rewrites[k].Arguments, failed); ok {
						rewrites[k].Arguments = s
					}
				}
				invs[j].Rewrites = rewrites
			}
		}
		out[i].ToolInvocations = invs
	}
	stubAnthropicToolUseInput(&out[i], callIndex, failed)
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

// stubAnthropicToolUseInput stubs the persisted AnthropicContent tool_use
// Input belonging to the call at callIndex. Blocks carry only the tool-call
// ID, so pairing is by occurrence order within the message: the n-th
// tool_use block with an ID belongs to the n-th call with that ID. When the
// block and call counts for the ID disagree the pairing is unprovable, so
// nothing is stubbed rather than risk stubbing a failed sibling's block.
func stubAnthropicToolUseInput(m *llm.Message, callIndex int, failed bool) {
	call := m.ToolCalls[callIndex]
	occurrence, total := 0, 0
	for j, other := range m.ToolCalls {
		if other.ID != call.ID {
			continue
		}
		if j < callIndex {
			occurrence++
		}
		total++
	}
	var blocks []int
	for j, block := range m.AnthropicContent {
		if block.Type == "tool_use" && block.ID == call.ID {
			blocks = append(blocks, j)
		}
	}
	if len(blocks) != total {
		return
	}
	target := blocks[occurrence]
	block := m.AnthropicContent[target]
	if block.Name != call.Function.Name {
		return
	}
	stubbed, ok := stubPersistedCopyArguments(block.Name, string(block.Input), failed)
	if !ok {
		return
	}
	content := append([]llm.AnthropicContentBlock(nil), m.AnthropicContent...)
	content[target].Input = json.RawMessage(stubbed)
	m.AnthropicContent = content
}

// mutationPaths returns the paths a write/edit/apply_patch call touches
// (unwrapping the deferred tool_call proxy), or nil for any other tool.
// Paths compare verbatim, whitespace included: a differently-spelled
// path (./a.go vs a.go, or " a.go " vs a.go) simply does not count as
// resolving an earlier failure, which only forgoes stubbing, never stubs
// wrongly. Trimming here would let a write to " a.go " falsely resolve a
// failed a.go.
func mutationPaths(name, arguments string) []string {
	if name == tools.ToolCallTool {
		innerName, innerArguments, err := unwrapToolCallProxy(arguments)
		if err != nil {
			return nil
		}
		name, arguments = innerName, innerArguments
	}
	if name != "write" && name != "edit" && name != tools.ApplyPatchTool {
		return nil
	}
	var fields map[string]json.RawMessage
	if json.Unmarshal([]byte(arguments), &fields) != nil {
		return nil
	}
	var paths []string
	switch name {
	case "write", "edit":
		var path string
		if json.Unmarshal(fields["path"], &path) == nil {
			paths = []string{path}
		}
	case tools.ApplyPatchTool:
		var patch string
		if json.Unmarshal(fields["patch"], &patch) == nil {
			paths = tools.PatchTargetPaths(patch)
		}
	}
	seen := make(map[string]bool, len(paths))
	out := paths[:0]
	for _, path := range paths {
		if path == "" || seen[path] {
			continue
		}
		seen[path] = true
		out = append(out, path)
	}
	return out
}

// pruneArgumentBodies stubs large write/edit/apply_patch argument bodies of
// calls older than the newest batch. A failed call's bodies are stubbed
// only when later successful write/edit/apply_patch calls (in strictly
// later assistant messages; same-batch parallel order is unknown) touched
// every path the failed call touched (the failure is resolved; the files
// on disk supersede the attempt — a multi-target patch with one target
// still unresolved keeps its whole body as that target's diagnostic)
// or when the net saving clears prunedFailedArgMinSaving (a huge body's
// diagnostic value has decayed by checkpoint time). Small unresolved
// failures keep their arguments as the diagnostic record of what was
// tried. Calls without a recorded outcome (pending, interrupted, not
// executed) are likewise left alone. Calls at
// or before the latest checkpoint are also skipped, conservatively: the
// prompt view only drops superseded checkpoint markers, so pre-checkpoint
// calls may still be sent; skipping them forgoes possible reclaim rather
// than rewriting pre-checkpoint history.
func pruneArgumentBodies(out, source []llm.Message, newestBatch int, reclaimed func() bool, pruneArgsAt func(out []llm.Message, i, callIndex int, stubbed string, failed bool)) {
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
	failed := make(map[callRef]bool)
	// latestSuccessPathAssistant records, per path, the latest assistant
	// ordinal of a successful write/edit/apply_patch touching it. A
	// failure is resolved only by successes in strictly later assistant
	// messages: calls in the same message ran as one parallel batch, so
	// a same-batch success at a higher call index may not have run after
	// the failure. One pass recording maxima answers every resolution
	// query without rescanning.
	latestSuccessPathAssistant := make(map[string]int)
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
			// Interrupted/recovery outcomes are unknown (the call may
			// or may not have written to disk), never failed: their
			// arguments stay as the record of what was attempted.
			if m.Kind == session.SubtaskResultKind || m.Kind == "interrupted" ||
				(m.Observation != nil && m.Observation.Recovery) ||
				m.Kind == guidanceDeferredKind || m.Kind == notExecutedKind || m.Kind == stopPendingKind {
				continue
			}
			ref := callRef{assistantOrdinal, j}
			if m.ToolError {
				failed[ref] = true
				continue
			}
			successful[ref] = true
			for _, path := range mutationPaths(call.Function.Name, call.Function.Arguments) {
				if ref.assistant > latestSuccessPathAssistant[path] {
					latestSuccessPathAssistant[path] = ref.assistant
				}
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
			ref := callRef{ordinals[i], j}
			isFailed := failed[ref]
			if !successful[ref] && !isFailed {
				continue
			}
			minNetSaving := prunedArgMinSaving
			if isFailed {
				paths := mutationPaths(call.Function.Name, call.Function.Arguments)
				resolved := len(paths) > 0
				for _, path := range paths {
					if latestSuccessPathAssistant[path] <= ref.assistant {
						resolved = false
						break
					}
				}
				if !resolved {
					minNetSaving = prunedFailedArgMinSaving
				}
			}
			if stubbed, ok := stubToolCallArgumentsFailed(call.Function.Name, call.Function.Arguments, isFailed, minNetSaving); ok {
				pruneArgsAt(out, i, j, stubbed, isFailed)
			}
		}
	}
}
