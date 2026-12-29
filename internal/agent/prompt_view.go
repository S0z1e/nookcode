package agent

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"hash/maphash"
	"maps"
	"os"
	"slices"
	"sync"
	"time"

	"nook/internal/checkpoint"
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

// lastCheckpointIndex returns the index of the latest structured checkpoint
// message in msgs, or -1 when none is present. Earlier checkpoints (such as
// the rollback baseline preserved before the active task for /rollback) are
// already folded into the latest checkpoint and are omitted from LLM requests.
func lastCheckpointIndex(msgs []llm.Message) int {
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Kind == "checkpoint" {
			return i
		}
	}
	return -1
}

// turnLocalNotice reports whether m is a harness notice that only applies to
// the turn that injected it: step-budget reminders and wrap-up instructions,
// grace closing instructions, and empty-reply re-prompts. Once a later user
// turn starts, the counters those notices describe have been reset, so stale
// copies are left out of prompts while the transcript keeps them.
func turnLocalNotice(m *llm.Message) bool {
	if m.Role != "user" {
		return false
	}
	switch m.Kind {
	case "step_reminder", "step_extend", "early_finish_verify", "grace", "empty_reply_retry":
		return true
	}
	return false
}

// lastTurnStartIndex returns the index of the latest user turn start in msgs,
// or -1 when the slice contains none (for example a mid-turn incremental tail).
func lastTurnStartIndex(msgs []llm.Message) int {
	for i := len(msgs) - 1; i >= 0; i-- {
		if session.IsTurnStart(msgs[i]) {
			return i
		}
	}
	return -1
}

// estimateRepairedPromptStats computes the exact estimatePromptStats of
// c.promptViewRepaired(repaired) without allocating a copy when repaired has
// no anchored stopped-job displays.
func estimateRepairedPromptStats(repaired []llm.Message, defs []llm.ToolDef, guidanceEnabled bool) (int, int) {
	totalBytes, images := toolDefsByteLen(defs), 0
	lastCP := lastCheckpointIndex(repaired)
	turnStart := lastTurnStartIndex(repaired)
	for i := range repaired {
		m := &repaired[i]
		if m.Kind == "checkpoint" && i < lastCP {
			continue
		}
		if i < turnStart && turnLocalNotice(m) {
			continue
		}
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
	truncateToolResultsInPlace(out, toolResultMaxChars)
	return c.decoratePromptView(out)
}

func (c *Config) promptViewRepaired(repaired []llm.Message) []llm.Message {
	out := truncateToolResults(stoppedResultsView(repaired), toolResultMaxChars)
	return c.decoratePromptView(out)
}

func (c *Config) decoratePromptView(out []llm.Message) []llm.Message {
	guidanceEnabled := c.Exec.GuidanceEnabled()
	lastCP := lastCheckpointIndex(out)
	turnStart := lastTurnStartIndex(out)
	hasSuperseded := false
	for i := 0; i < lastCP; i++ {
		if out[i].Kind == "checkpoint" {
			hasSuperseded = true
			break
		}
	}
	hasStaleNotice := false
	for i := 0; i < turnStart; i++ {
		if turnLocalNotice(&out[i]) {
			hasStaleNotice = true
			break
		}
	}
	if hasSuperseded || hasStaleNotice {
		filtered := make([]llm.Message, 0, len(out))
		for i := range out {
			if out[i].Kind == "checkpoint" && i < lastCP {
				continue
			}
			if i < turnStart && turnLocalNotice(&out[i]) {
				continue
			}
			m := out[i]
			switch m.Kind {
			case "checkpoint":
				m.Content = checkpointNotice + m.Content
			case guidanceMessageKind, guidanceChunkKind:
				if !guidanceEnabled {
					m.Content = unavailableGuidancePlaceholder
					m.GuidanceOffers = nil
				}
			}
			filtered = append(filtered, m)
		}
		return filtered
	}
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
		if (m.Kind == "job" && m.Observation != nil && m.Observation.BeforeInvocationID != "") || m.Role == "__subtask_start__" || m.Kind == "checkpoint" {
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

func hashInt64(h *maphash.Hash, v int64) {
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], uint64(v))
	_, _ = h.Write(buf[:])
}

func hashBool(h *maphash.Hash, v bool) {
	if v {
		_ = h.WriteByte(1)
	} else {
		_ = h.WriteByte(0)
	}
}

func hashStr(h *maphash.Hash, s string) {
	hashInt64(h, int64(len(s)))
	_, _ = h.WriteString(s)
}

func hashTime(h *maphash.Hash, t time.Time) {
	hashBool(h, !t.IsZero())
	if !t.IsZero() {
		hashInt64(h, t.Unix())
		hashInt64(h, int64(t.Nanosecond()))
		_, off := t.Zone()
		hashInt64(h, int64(off))
	}
}

func hashExcerpt(h *maphash.Hash, ex *checkpoint.Excerpt) {
	hashBool(h, ex != nil)
	if ex == nil {
		return
	}
	hashStr(h, ex.Head)
	hashStr(h, ex.Tail)
	hashStr(h, ex.SHA256)
	hashInt64(h, int64(ex.Bytes))
}

func hashCheckpointJob(h *maphash.Hash, j *checkpoint.Job) {
	hashStr(h, j.ID)
	hashTime(h, j.Started)
	hashTime(h, j.Deadline)
	hashBool(h, j.Unlimited)
	hashStr(h, j.InvocationID)
	hashStr(h, j.Command)
	hashStr(h, j.Cwd)
	hashStr(h, j.OutputFile)
	hashStr(h, j.OutputID)
	hashStr(h, j.OutputReceipt)
	hashInt64(h, int64(j.PID))
	hashInt64(h, int64(j.PGID))
	hashStr(h, j.ProcessStarted)
	hashStr(h, string(j.Status))
	hashBool(h, j.ExitCode != nil)
	if j.ExitCode != nil {
		hashInt64(h, int64(*j.ExitCode))
	}
	hashStr(h, j.Error)
	hashBool(h, j.Delivered)
	hashBool(h, j.AdoptionNoticed)
	hashBool(h, j.UnknownNoticed)
}

func hashJobCompletion(h *maphash.Hash, c *llm.JobCompletion) {
	hashBool(h, c != nil)
	if c == nil {
		return
	}
	hashCheckpointJob(h, &c.Job)
	hashStr(h, c.Fingerprint)
	hashStr(h, c.Cwd)
	hashExcerpt(h, c.Failure)
}

func hashObservation(h *maphash.Hash, o *llm.ToolObservation) {
	hashBool(h, o != nil)
	if o == nil {
		return
	}
	hashStr(h, o.Tool)
	hashStr(h, o.Fingerprint)
	hashStr(h, o.Command)
	hashStr(h, o.Cwd)
	hashStr(h, o.OutputFile)
	hashExcerpt(h, o.Failure)
	hashBool(h, o.Answer != nil)
	if o.Answer != nil {
		hashStr(h, *o.Answer)
	}
	hashInt64(h, int64(len(o.Jobs)))
	for i := range o.Jobs {
		hashCheckpointJob(h, &o.Jobs[i])
	}
	hashJobCompletion(h, o.CompletedJob)
	hashInt64(h, int64(len(o.CompletedJobs)))
	for i := range o.CompletedJobs {
		hashJobCompletion(h, &o.CompletedJobs[i])
	}
	hashStr(h, o.BeforeInvocationID)
	hashBool(h, o.JobDisplay != nil)
	if o.JobDisplay != nil {
		hashStr(h, o.JobDisplay.Header)
		hashStr(h, o.JobDisplay.Head)
		hashStr(h, o.JobDisplay.Tail)
		hashStr(h, o.JobDisplay.Note)
		hashStr(h, o.JobDisplay.Notice)
	}
	hashBool(h, o.PendingStop != nil)
	if o.PendingStop != nil {
		hashStr(h, o.PendingStop.ID)
		hashTime(h, o.PendingStop.Started)
	}
	hashBool(h, o.Recovery)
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
		count++
		hashStr(&h, m.Role)
		hashStr(&h, m.Kind)
		hashBool(&h, m.ToolError)
		hashStr(&h, m.FinishReason)
		hashStr(&h, m.Refusal)
		hashStr(&h, persistedContent(m))
		hashStr(&h, m.ToolCallID)
		hashStr(&h, m.InvocationID)
		hashInt64(&h, int64(len(m.ToolCalls)))
		for j := range m.ToolCalls {
			tc := &m.ToolCalls[j]
			hashStr(&h, tc.ID)
			hashStr(&h, tc.Type)
			hashStr(&h, tc.Function.Name)
			hashStr(&h, tc.Function.Arguments)
		}
		hashInt64(&h, int64(len(m.ToolInvocations)))
		for j := range m.ToolInvocations {
			inv := &m.ToolInvocations[j]
			hashStr(&h, inv.ID)
			hashInt64(&h, int64(inv.CallIndex))
			hashStr(&h, inv.ToolCallID)
			hashStr(&h, inv.ToolName)
			hashStr(&h, inv.OriginalArguments)
			hashStr(&h, inv.Arguments)
			hashStr(&h, inv.TargetPath)
			hashInt64(&h, int64(len(inv.Rewrites)))
			for k := range inv.Rewrites {
				hashStr(&h, inv.Rewrites[k].Source)
				hashStr(&h, inv.Rewrites[k].Arguments)
			}
		}
		hashObservation(&h, m.Observation)
		hashInt64(&h, int64(len(m.Files)))
		for j := range m.Files {
			hashStr(&h, m.Files[j].Path)
			hashStr(&h, m.Files[j].Content)
		}
		hashInt64(&h, int64(len(m.Images)))
		for j := range m.Images {
			img := &m.Images[j]
			hashStr(&h, img.Path)
			hashStr(&h, img.Digest)
			hashBool(&h, img.Workspace)
			hashStr(&h, img.MediaType)
			hashInt64(&h, int64(img.Width))
			hashInt64(&h, int64(img.Height))
			hashInt64(&h, int64(img.Bytes))
			if img.Digest == "" {
				hashStr(&h, img.Data)
			}
		}
		hashInt64(&h, int64(len(m.AnthropicContent)))
		for j := range m.AnthropicContent {
			b := &m.AnthropicContent[j]
			hashStr(&h, b.Type)
			hashStr(&h, b.Thinking)
			hashStr(&h, b.Signature)
			hashStr(&h, b.Data)
			hashStr(&h, b.Text)
			hashStr(&h, b.ID)
			hashStr(&h, b.Name)
			hashInt64(&h, int64(len(b.Input)))
			_, _ = h.Write(b.Input)
			hashStr(&h, b.ToolUseID)
			hashStr(&h, b.Content)
			hashBool(&h, b.IsError)
			hashBool(&h, b.Source != nil)
			if b.Source != nil {
				hashStr(&h, b.Source.Type)
				hashStr(&h, b.Source.MediaType)
				hashStr(&h, b.Source.Data)
			}
		}
		hashInt64(&h, int64(len(m.GeminiThoughtSignatures)))
		if len(m.GeminiThoughtSignatures) > 0 {
			keys := make([]string, 0, len(m.GeminiThoughtSignatures))
			for k := range m.GeminiThoughtSignatures {
				keys = append(keys, k)
			}
			slices.Sort(keys)
			for _, k := range keys {
				hashStr(&h, k)
				hashStr(&h, m.GeminiThoughtSignatures[k])
			}
		}
	}
	return h.Sum64(), count, true
}

func toolInvocationsEqual(a, b []llm.ToolInvocation) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		x, y := &a[i], &b[i]
		if x.ID != y.ID || x.CallIndex != y.CallIndex || x.ToolCallID != y.ToolCallID ||
			x.ToolName != y.ToolName || x.OriginalArguments != y.OriginalArguments ||
			x.Arguments != y.Arguments || x.TargetPath != y.TargetPath ||
			!slices.Equal(x.Rewrites, y.Rewrites) {
			return false
		}
	}
	return true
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
			if !toolInvocationsEqual(a.ToolInvocations, b.ToolInvocations) {
				return false
			}
		}
		if len(a.Files) != 0 || len(b.Files) != 0 {
			if !slices.Equal(a.Files, b.Files) {
				return false
			}
		}
		if len(a.AnthropicContent) != 0 || len(b.AnthropicContent) != 0 {
			if !jsonEqual(a.AnthropicContent, b.AnthropicContent) {
				return false
			}
		}
		if len(a.GeminiThoughtSignatures) != 0 || len(b.GeminiThoughtSignatures) != 0 {
			if !maps.Equal(a.GeminiThoughtSignatures, b.GeminiThoughtSignatures) {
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
