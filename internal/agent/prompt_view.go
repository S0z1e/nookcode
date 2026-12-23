package agent

import (
	"bytes"
	"encoding/json"
	"hash/maphash"
	"os"
	"sync"
	"time"

	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/textutil"
)

const unavailableGuidancePlaceholder = "[Earlier project guidance is unavailable in this workspace.]"

type toolDefsCacheKey struct {
	hash     uint64
	count    int
	totalLen int
}

var (
	toolDefsSeed = maphash.MakeSeed()
	toolDefsMu   sync.RWMutex
	toolDefsLen  = make(map[toolDefsCacheKey]int, 16)
)

// toolDefsByteLen returns the exact len(json.Marshal(defs)), memoized by a
// stack-allocated content hash so repeated token estimations avoid marshaling
// tool JSON schemas on every step.
func toolDefsByteLen(defs []llm.ToolDef) int {
	if defs == nil {
		return 4 // "null"
	}
	if len(defs) == 0 {
		return 2 // "[]"
	}
	var h maphash.Hash
	h.SetSeed(toolDefsSeed)
	totalLen := 0
	for i := range defs {
		d := &defs[i]
		h.WriteString(d.Type)
		h.WriteByte(0)
		h.WriteString(d.Function.Name)
		h.WriteByte(0)
		h.WriteString(d.Function.Description)
		h.WriteByte(0)
		h.Write(d.Function.Parameters)
		h.WriteByte(0)
		totalLen += len(d.Type) + len(d.Function.Name) + len(d.Function.Description) + len(d.Function.Parameters)
	}
	key := toolDefsCacheKey{hash: h.Sum64(), count: len(defs), totalLen: totalLen}

	toolDefsMu.RLock()
	n, ok := toolDefsLen[key]
	toolDefsMu.RUnlock()
	if ok {
		return n
	}

	schemas, _ := json.Marshal(defs)
	n = len(schemas)
	toolDefsMu.Lock()
	if len(toolDefsLen) >= 64 {
		clear(toolDefsLen)
	}
	toolDefsLen[key] = n
	toolDefsMu.Unlock()
	return n
}

func decimalDigits(n int) int {
	if n < 0 {
		return 1 + decimalDigits(-n)
	}
	d := 1
	for n >= 10 {
		n /= 10
		d++
	}
	return d
}

// cappedTextLen returns the exact byte length of capText(s, maxChars) without allocating.
func cappedTextLen(s string, maxChars int) int {
	if len(s) <= maxChars {
		return len(s)
	}
	head := maxChars * 3 / 4
	tail := maxChars - head
	return len(textutil.Prefix(s, head)) +
		len("\n... [truncated: ") + decimalDigits(maxChars) +
		len(" chars shown of ") + decimalDigits(len(s)) +
		len("] ...\n") + len(textutil.Suffix(s, tail))
}

func messageBaseBytes(m *llm.Message, contentLen int) (int, int) {
	total := contentLen + len(m.Role) + len(m.ToolCallID) + 24
	for i := range m.Files {
		total += len(m.Files[i].Content) + len(m.Files[i].Path) + 64
	}
	for i := range m.AnthropicContent {
		block := &m.AnthropicContent[i]
		total += len(block.Thinking) + len(block.Signature) + len(block.Data) + 24
	}
	for i := range m.ToolCalls {
		tc := &m.ToolCalls[i]
		total += len(tc.Function.Arguments) + len(tc.Function.Name) + len(tc.ID) + 24
	}
	return total, len(m.Images)
}

// estimatePromptStats is a conservative local guard, not provider usage.
// Schema and framing overhead count too; image cost varies by provider.
func estimatePromptStats(msgs []llm.Message, defs []llm.ToolDef) (int, int) {
	totalBytes, images := toolDefsByteLen(defs), 0
	for i := range msgs {
		b, img := messageBaseBytes(&msgs[i], len(msgs[i].Content))
		totalBytes += b
		images += img
	}
	return totalBytes, images
}

// estimateRepairedPromptStats computes the exact estimatePromptStats of
// c.promptViewRepaired(repaired) without allocating a copy when repaired has
// no anchored stopped-job displays.
func estimateRepairedPromptStats(repaired []llm.Message, defs []llm.ToolDef, guidanceEnabled, pruneToolOutput bool) (int, int) {
	if pruneToolOutput {
		repaired = pruneOldToolResults(repaired)
	}
	totalBytes, images := toolDefsByteLen(defs), 0
	for i := range repaired {
		m := &repaired[i]
		contentLen := len(m.Content)
		if m.Role == "tool" {
			contentLen = cappedTextLen(m.Content, toolResultMaxChars)
		}
		switch m.Kind {
		case "checkpoint":
			contentLen += len(checkpointNotice)
		case guidanceMessageKind, guidanceChunkKind:
			if !guidanceEnabled {
				contentLen = len(unavailableGuidancePlaceholder)
			}
		}
		b, img := messageBaseBytes(m, contentLen)
		totalBytes += b
		images += img
	}
	return totalBytes, images
}

func estimatePromptTokens(msgs []llm.Message, defs []llm.ToolDef) int {
	totalBytes, images := estimatePromptStats(msgs, defs)
	return (totalBytes+2)/3 + images*2048
}

func hasAnchoredJob(msgs []llm.Message) bool {
	for i := range msgs {
		if m := &msgs[i]; m.Kind == "job" && m.Observation != nil && m.Observation.BeforeInvocationID != "" {
			return true
		}
	}
	return false
}

func (c *Config) promptView(msgs []llm.Message) []llm.Message {
	out := stoppedResultsView(session.RepairToolBatches(msgs))
	if c.ToolOutputPruning {
		out = pruneOldToolResults(out)
	}
	truncateToolResultsInPlace(out, toolResultMaxChars)
	return c.decoratePromptView(out)
}

func (c *Config) promptViewRepaired(repaired []llm.Message) []llm.Message {
	out := stoppedResultsView(repaired)
	if c.ToolOutputPruning {
		out = pruneOldToolResults(out)
	}
	out = truncateToolResults(out, toolResultMaxChars)
	return c.decoratePromptView(out)
}

// pruneOldToolResults replaces tool outputs from turns before the latest
// turn-start user message with a short placeholder. The current turn is kept
// whole on purpose: the reference implementation also ages older outputs
// inside the current turn, but a sliding window would rewrite the already
// sent prefix on every step, and the prompt cache depends on that prefix being
// append-only. A new turn moves the boundary and the caller rebuilds.
func pruneOldToolResults(msgs []llm.Message) []llm.Message {
	lastTurn := -1
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role == "user" && session.IsTurnStart(msgs[i]) {
			lastTurn = i
			break
		}
	}
	if lastTurn <= 0 {
		return msgs
	}
	callNames := make(map[string]string)
	for i := 0; i < lastTurn; i++ {
		for _, call := range msgs[i].ToolCalls {
			callNames[call.ID] = call.Function.Name
		}
	}
	out := msgs
	copied := false
	for i := 0; i < lastTurn; i++ {
		if !prunableToolResult(&msgs[i], callNames) {
			continue
		}
		if !copied {
			out = append([]llm.Message(nil), msgs...)
			copied = true
		}
		out[i].Content = prunedToolOutput(out[i].Content)
	}
	return out
}

func (c *Config) decoratePromptView(out []llm.Message) []llm.Message {
	guidanceEnabled := c.Exec.GuidanceEnabled()
	for i := range out {
		switch out[i].Kind {
		case "checkpoint":
			out[i].Content = checkpointNotice + out[i].Content
		case guidanceMessageKind, guidanceChunkKind:
			if !guidanceEnabled {
				out[i].Content = unavailableGuidancePlaceholder
				out[i].GuidanceOffers = nil
			}
		}
	}
	return out
}

// promptViewCache maintains an append-only rendered promptView prefix across
// steps in one turn so maybeCompact and streamTurnStep avoid O(M^2) full-history
// repairs and truncations.
type promptViewCache struct {
	view             []llm.Message
	srcLen           int
	lastBoundarySrc  int
	lastBoundaryView int
	guidanceEnabled  bool
	hasAnchored      bool
	hasSubtaskStart  bool
	valid            bool
}

func (p *promptViewCache) invalidate() {
	p.valid = false
	p.srcLen = 0
	p.lastBoundarySrc = 0
	p.lastBoundaryView = 0
	p.hasAnchored = false
	p.hasSubtaskStart = false
	p.view = nil
}

func isRepairBoundary(m llm.Message) bool {
	return m.Role == "assistant" || (m.Role == "user" && session.IsTurnStart(m))
}

func (p *promptViewCache) rebuild(c *Config, msgs []llm.Message, guidanceEnabled bool) []llm.Message {
	p.hasAnchored = false
	p.hasSubtaskStart = false
	lastSrc := 0
	for i := range msgs {
		m := msgs[i]
		if m.Kind == "job" && m.Observation != nil && m.Observation.BeforeInvocationID != "" {
			p.hasAnchored = true
		}
		if m.Role == "__subtask_start__" {
			p.hasSubtaskStart = true
		}
		if isRepairBoundary(m) {
			lastSrc = i
		}
	}
	p.view = c.promptView(msgs)
	lastView := 0
	for i := len(p.view) - 1; i >= 0; i-- {
		if isRepairBoundary(p.view[i]) {
			lastView = i
			break
		}
	}
	p.srcLen = len(msgs)
	p.lastBoundarySrc = lastSrc
	p.lastBoundaryView = lastView
	p.guidanceEnabled = guidanceEnabled
	p.valid = true
	return p.view
}

func (p *promptViewCache) render(c *Config, msgs []llm.Message) []llm.Message {
	guidanceEnabled := c.Exec.GuidanceEnabled()
	if !p.valid || p.guidanceEnabled != guidanceEnabled || len(msgs) < p.srcLen || p.hasAnchored || p.hasSubtaskStart {
		return p.rebuild(c, msgs, guidanceEnabled)
	}
	if len(msgs) == p.srcLen {
		return p.view
	}
	added := msgs[p.srcLen:]
	for i := range added {
		m := &added[i]
		if c.ToolOutputPruning && m.Role == "user" && session.IsTurnStart(*m) {
			// A new turn moves the pruning boundary into the cached
			// prefix, so the append-only shortcut is no longer valid.
			return p.rebuild(c, msgs, guidanceEnabled)
		}
		if (m.Kind == "job" && m.Observation != nil && m.Observation.BeforeInvocationID != "") || m.Role == "__subtask_start__" {
			return p.rebuild(c, msgs, guidanceEnabled)
		}
	}
	fromSrc := p.lastBoundarySrc
	fromView := p.lastBoundaryView
	if isRepairBoundary(added[0]) {
		fromSrc = p.srcLen
		fromView = len(p.view)
	}
	tail := c.promptView(msgs[fromSrc:])
	p.view = append(p.view[:fromView], tail...)
	for i := len(msgs) - 1; i >= fromSrc; i-- {
		if isRepairBoundary(msgs[i]) {
			p.lastBoundarySrc = i
			break
		}
	}
	for i := len(tail) - 1; i >= 0; i-- {
		if isRepairBoundary(tail[i]) {
			p.lastBoundaryView = fromView + i
			break
		}
	}
	p.srcLen = len(msgs)
	return p.view
}

// sessionSyncState caches the last verified match between in-memory repaired
// history and the on-disk session file so pruneCheckpoint avoids re-reading and
// double-marshaling the entire JSONL transcript when unchanged.
type sessionSyncState struct {
	path    string
	size    int64
	modTime time.Time
	digest  uint64
	count   int
}

func skipPersistedComparison(m *llm.Message, skipSystem bool) bool {
	if skipSystem && m.Role == "system" {
		return true
	}
	return m.Kind == guidanceMessageKind || (m.Kind == guidanceChunkKind && m.Role != "tool")
}

func persistedContent(m *llm.Message) string {
	if m.Kind == guidanceChunkKind && m.Role == "tool" {
		return guidanceOmittedChunkText
	}
	return m.Content
}

func hashPersistedHistory(out []llm.Message) (uint64, int, bool) {
	var h maphash.Hash
	h.SetSeed(toolDefsSeed)
	count := 0
	for i := range out {
		m := &out[i]
		if skipPersistedComparison(m, true) {
			continue
		}
		if len(m.Images) > 0 || len(m.Files) > 0 || len(m.AnthropicContent) > 0 || len(m.GeminiThoughtSignatures) > 0 || m.Observation != nil || len(m.ToolInvocations) > 0 {
			return 0, 0, false
		}
		count++
		h.WriteString(m.Role)
		h.WriteByte(0)
		h.WriteString(m.Kind)
		h.WriteByte(0)
		if m.ToolError {
			h.WriteByte(1)
		} else {
			h.WriteByte(0)
		}
		h.WriteString(m.FinishReason)
		h.WriteByte(0)
		h.WriteString(m.Refusal)
		h.WriteByte(0)
		h.WriteString(persistedContent(m))
		h.WriteByte(0)
		h.WriteString(m.ToolCallID)
		h.WriteByte(0)
		h.WriteString(m.InvocationID)
		h.WriteByte(0)
		for j := range m.ToolCalls {
			tc := &m.ToolCalls[j]
			h.WriteString(tc.ID)
			h.WriteByte(0)
			h.WriteString(tc.Type)
			h.WriteByte(0)
			h.WriteString(tc.Function.Name)
			h.WriteByte(0)
			h.WriteString(tc.Function.Arguments)
			h.WriteByte(0)
		}
	}
	return h.Sum64(), count, true
}

func jsonEqual(a, b any) bool {
	ab, aerr := json.Marshal(a)
	bb, berr := json.Marshal(b)
	return aerr == nil && berr == nil && bytes.Equal(ab, bb)
}

func messagesMatchPersisted(out, saved []llm.Message) bool {
	i, j := 0, 0
	for {
		for i < len(out) && skipPersistedComparison(&out[i], true) {
			i++
		}
		for j < len(saved) && skipPersistedComparison(&saved[j], false) {
			j++
		}
		if i == len(out) || j == len(saved) {
			return i == len(out) && j == len(saved)
		}
		a, b := &out[i], &saved[j]
		if a.Role != b.Role || a.Kind != b.Kind || a.ToolError != b.ToolError ||
			a.FinishReason != b.FinishReason || a.Refusal != b.Refusal ||
			persistedContent(a) != persistedContent(b) || a.ToolCallID != b.ToolCallID ||
			a.InvocationID != b.InvocationID || len(a.ToolCalls) != len(b.ToolCalls) {
			return false
		}
		for k := range a.ToolCalls {
			if a.ToolCalls[k] != b.ToolCalls[k] {
				return false
			}
		}
		if len(a.ToolInvocations) != 0 || len(b.ToolInvocations) != 0 {
			if !jsonEqual(a.ToolInvocations, b.ToolInvocations) {
				return false
			}
		}
		if len(a.Files) != 0 || len(b.Files) != 0 {
			if !jsonEqual(a.Files, b.Files) {
				return false
			}
		}
		if len(a.AnthropicContent) != 0 || len(b.AnthropicContent) != 0 {
			if !jsonEqual(a.AnthropicContent, b.AnthropicContent) {
				return false
			}
		}
		if len(a.GeminiThoughtSignatures) != 0 || len(b.GeminiThoughtSignatures) != 0 {
			if !jsonEqual(a.GeminiThoughtSignatures, b.GeminiThoughtSignatures) {
				return false
			}
		}
		if a.Observation != nil || b.Observation != nil {
			if !jsonEqual(a.Observation, b.Observation) {
				return false
			}
		}
		if len(a.Images) != 0 || len(b.Images) != 0 {
			norm, err := session.ImageReferences([]llm.Message{*a})
			if err != nil || !jsonEqual(norm[0].Images, b.Images) {
				return false
			}
		}
		i++
		j++
	}
}

func (c *Config) sessionMatchesRepaired(out []llm.Message) bool {
	if c.Session == nil {
		return true
	}
	info, statErr := os.Stat(c.Session.Path)
	digest, count, hashable := hashPersistedHistory(out)
	if statErr == nil && hashable && c.sessionSync != nil &&
		c.sessionSync.path == c.Session.Path &&
		c.sessionSync.size == info.Size() &&
		c.sessionSync.modTime.Equal(info.ModTime()) &&
		c.sessionSync.count == count &&
		c.sessionSync.digest == digest {
		return true
	}
	saved, err := c.Session.Load()
	if err != nil {
		return false
	}
	if !messagesMatchPersisted(out, saved) {
		return false
	}
	if statErr == nil && hashable {
		c.sessionSync = &sessionSyncState{
			path:    c.Session.Path,
			size:    info.Size(),
			modTime: info.ModTime(),
			digest:  digest,
			count:   count,
		}
	}
	return true
}
