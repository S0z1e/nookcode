package checkpoint

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sync"

	"nook/internal/textutil"
)

// EncodeForSummary encodes an independent view of the checkpoint within the
// summary's available bytes, retaining the full state for persistence.
// Like MergeWithEviction, EncodeForSummary never drops unresolved Failures
// (compacting >1 into an aggregate entry if needed) and never evicts Constraints.
func EncodeForSummary(s State, maxBytes int) ([]byte, error) {
	b, _, err := EncodeForSummaryStats(s, maxBytes)
	return b, err
}

// EncodeForSummaryStats is EncodeForSummary returning structured eviction counts.
func EncodeForSummaryStats(s State, maxBytes int) ([]byte, EvictionStats, error) {
	// Eviction may move job/failure entries in place.
	s.Jobs = append([]Job(nil), s.Jobs...)
	s.Failures = append([]Failure(nil), s.Failures...)
	for i := range s.Failures {
		s.Failures[i].Members = append([]FailureMember(nil), s.Failures[i].Members...)
	}
	ensureFailureSeqs(s.Failures)
	s.Evictions = clonePtr(s.Evictions)
	var stats EvictionStats
	b, err := encodeWithEviction(&s, maxBytes, &stats, false)
	return b, stats, err
}

var encodeBufPool = sync.Pool{
	New: func() any { return bytes.NewBuffer(make([]byte, 0, 16*1024)) },
}

func encodeToScratch(s *State, maxBytes int, dst *[]byte) (int, error) {
	if err := s.validateLimitsFor(maxBytes); err != nil {
		return 0, err
	}
	buf := encodeBufPool.Get().(*bytes.Buffer)
	buf.Reset()
	defer func() {
		if buf.Cap() <= 512*1024 {
			encodeBufPool.Put(buf)
		}
	}()
	if err := json.NewEncoder(buf).Encode(*s); err != nil {
		return 0, err
	}
	raw := buf.Bytes()
	if len(raw) > 0 && raw[len(raw)-1] == '\n' {
		raw = raw[:len(raw)-1]
	}
	n := len(raw)
	if n > maxBytes {
		return n, fmt.Errorf("checkpoint exceeds %d bytes", maxBytes)
	}
	if dst != nil {
		*dst = append((*dst)[:0], raw...)
	}
	return n, nil
}

func encodeWithinLimit(s *State, maxBytes int) ([]byte, error) {
	var out []byte
	if _, err := encodeToScratch(s, maxBytes, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// evictTierBatch uses interpolation-seeded binary search to find the minimal
// count k in [1, total] of evictions within a strictly monotonic drop tier so
// the encoded checkpoint fits within maxBytes and MaxEntries/MaxBytes bounds.
func evictTierBatch(s *State, maxBytes int, stats *EvictionStats, total int, needBytes bool, apply func(base State, k int) State, record func(*EvictionStats, int)) ([]byte, bool) {
	if total <= 0 {
		return nil, false
	}
	buildCand := func(k int) State {
		cand := apply(*s, k)
		if cand.Evictions == nil {
			cand.Evictions = &EvictionStats{}
		} else {
			cand.Evictions = clonePtr(cand.Evictions)
		}
		record(cand.Evictions, k)
		return cand
	}
	var bestEnc []byte
	var dst *[]byte
	if needBytes {
		dst = &bestEnc
	}
	commit := func(st State, k int) ([]byte, bool) {
		*s = st
		if stats != nil {
			record(stats, k)
		}
		return bestEnc, true
	}
	full := buildCand(total)
	fullBytes, err := encodeToScratch(&full, maxBytes, dst)
	if err != nil {
		commit(full, total)
		return nil, false
	}
	if total == 1 {
		return commit(full, 1)
	}
	lo, hi, bestState, bestK, loBytes, hiBytes := 1, total, full, total, 0, fullBytes
	for iter := 0; lo < hi; iter++ {
		mid := lo + (hi-lo)/2
		if iter%2 == 1 && loBytes > maxBytes && hiBytes > 0 && loBytes > hiBytes {
			if est := lo + int(int64(loBytes-maxBytes)*int64(hi-lo)/int64(loBytes-hiBytes)); est > lo && est < hi {
				mid = est
			}
		}
		cand := buildCand(mid)
		if n, e := encodeToScratch(&cand, maxBytes, dst); e == nil {
			bestState, bestK, hi, hiBytes = cand, mid, mid, n
		} else {
			lo, loBytes = mid+1, n
		}
	}
	return commit(bestState, bestK)
}

func matchingIndices[T any](items []T, match func(T) bool) []int {
	var idxs []int
	for i, item := range items {
		if match(item) {
			idxs = append(idxs, i)
		}
	}
	return idxs
}

func encodeWithEviction(s *State, maxBytes int, stats *EvictionStats, evictConstraints bool) ([]byte, error) {
	// Never mask structural validation errors by evicting historical records.
	if err := s.validateStructure(); err != nil {
		return nil, err
	}
	return encodeWithEvictionValidated(s, maxBytes, stats, evictConstraints, true)
}

func encodeWithEvictionValidated(s *State, maxBytes int, stats *EvictionStats, evictConstraints bool, needBytes bool) ([]byte, error) {
	var enc []byte
	var dst *[]byte
	if needBytes {
		dst = &enc
	}
	if _, err := encodeToScratch(s, maxBytes, dst); err == nil {
		return enc, nil
	}

	// Tier 1: Artifacts (oldest first).
	if out, ok := evictTierBatch(s, maxBytes, stats, len(s.Artifacts), needBytes,
		func(base State, k int) State { base.Artifacts = base.Artifacts[k:]; return base },
		func(e *EvictionStats, k int) { e.Artifacts = saturatingAddInt(e.Artifacts, k) },
	); ok {
		return out, nil
	}

	// Tier 2: Done && Delivered jobs; Tier 3: Done || Unknown jobs.
	for _, pred := range [2]func(Job) bool{
		func(j Job) bool { return j.Status == Done && j.Delivered },
		func(j Job) bool { return j.Status == Done || j.Status == Unknown },
	} {
		idxs := matchingIndices(s.Jobs, pred)
		if out, ok := evictTierBatch(s, maxBytes, stats, len(idxs), needBytes,
			func(base State, k int) State { base.Jobs = dropIndices(base.Jobs, idxs[:k]); return base },
			func(e *EvictionStats, k int) { e.Jobs = saturatingAddInt(e.Jobs, k) },
		); ok {
			return out, nil
		}
	}

	// Tier 4: Decisions (oldest first).
	if out, ok := evictTierBatch(s, maxBytes, stats, len(s.Decisions), needBytes,
		func(base State, k int) State { base.Decisions = base.Decisions[k:]; return base },
		func(e *EvictionStats, k int) { e.Decisions = saturatingAddInt(e.Decisions, k) },
	); ok {
		return out, nil
	}

	// Tier 5: Compact unresolved failures with provable lower-bound batch stepping.
	if out, ok := compactFailuresBatch(s, maxBytes, stats, needBytes); ok {
		return out, nil
	}

	// Tier 6: Non-active constraints (oldest first), if permitted.
	if evictConstraints {
		idxs := matchingIndices(s.Constraints, func(c Text) bool { return s.ActiveTask == nil || c != *s.ActiveTask })
		if out, ok := evictTierBatch(s, maxBytes, stats, len(idxs), needBytes,
			func(base State, k int) State { base.Constraints = dropIndices(base.Constraints, idxs[:k]); return base },
			func(e *EvictionStats, k int) { e.Constraints = saturatingAddInt(e.Constraints, k) },
		); ok {
			return out, nil
		}
	}

	if _, err := encodeToScratch(s, maxBytes, dst); err != nil {
		return nil, err
	}
	return enc, nil
}

func dropIndices[T any](items []T, drop []int) []T {
	if len(drop) >= len(items) {
		return nil
	}
	out := make([]T, 0, len(items)-len(drop))
	d := 0
	for i, item := range items {
		if d < len(drop) && drop[d] == i {
			d++
			continue
		}
		out = append(out, item)
	}
	return out
}

func recordEviction(s *State, stats *EvictionStats, apply func(*EvictionStats)) {
	if stats != nil {
		apply(stats)
	}
	if s.Evictions == nil {
		s.Evictions = &EvictionStats{}
	}
	apply(s.Evictions)
}

func foldVictimIntoAggregate(agg *Failure, victim Failure, isFirst bool) FailureMember {
	if isFirst || victim.Seq >= agg.Seq {
		agg.Source = victim.Source
		agg.Tool = victim.Tool
		agg.Command = victim.Command
		agg.Cwd = victim.Cwd
		agg.Output = victim.Output
		agg.Seq = victim.Seq
		agg.ExcerptFingerprint = victim.Fingerprint
	}
	agg.Count = saturatingAddInt(agg.Count, victim.occurrences())
	member := FailureMember{
		Fingerprint: victim.Fingerprint,
		Interrupted: victim.Interrupted,
		Count:       victim.Count,
		Seq:         victim.Seq,
		Tool:        textutil.Prefix(victim.Tool, MaxMemberToolBytes),
		Command:     textutil.Prefix(victim.Command, MaxMemberCommandBytes),
		Preview:     compactExcerptPreview(victim.Output, MaxMemberPreviewBytes),
	}
	agg.Members = append(agg.Members, member)
	if victim.Interrupted {
		agg.InterruptedCount = saturatingAddInt(agg.InterruptedCount, 1)
	} else {
		agg.ConfirmedCount = saturatingAddInt(agg.ConfirmedCount, 1)
	}
	return member
}

// compactFailuresBatch compacts non-aggregate failures in exact priority order
// (interrupted oldest-first, then confirmed oldest-first) using O(1)-per-step
// mathematical byte lower bounds, verifying candidate stops with encodeToScratch.
// Matches compactOneFailure step-by-step bit-for-bit even across non-monotonic steps.
func compactFailuresBatch(s *State, maxBytes int, stats *EvictionStats, needBytes bool) ([]byte, bool) {
	aggIdx := -1
	var interruptedIdxs, confirmedIdxs []int
	for i, f := range s.Failures {
		if f.Aggregate {
			aggIdx = i
			continue
		}
		if f.Interrupted {
			interruptedIdxs = append(interruptedIdxs, i)
		} else {
			confirmedIdxs = append(confirmedIdxs, i)
		}
	}
	victimIdxs := append(interruptedIdxs, confirmedIdxs...)
	nVictims := len(victimIdxs)
	if nVictims == 0 || (aggIdx < 0 && nVictims < 2) {
		return nil, false
	}

	fixedBytes, err := marshalFixedStateLen(s)
	if err != nil {
		return nil, false
	}

	remNonAggText := 0
	for _, idx := range victimIdxs {
		remNonAggText += s.Failures[idx].headerTextBytes()
	}
	remNonAggCount := nVictims

	var agg Failure
	aggMembersText, aggHeaderText := 0, 0
	if aggIdx >= 0 {
		agg = s.Failures[aggIdx]
		agg.Members = make([]FailureMember, len(s.Failures[aggIdx].Members), len(s.Failures[aggIdx].Members)+nVictims)
		copy(agg.Members, s.Failures[aggIdx].Members)
		for _, m := range agg.Members {
			aggMembersText += m.textBytes()
		}
		aggHeaderText = agg.headerTextBytes()
	} else {
		agg = Failure{
			Fingerprint: AggregateFailureFingerprint,
			Aggregate:   true,
			Members:     make([]FailureMember, 0, nVictims),
		}
	}

	curEntries := s.entryCount()
	curTextBytes := 0
	_ = s.visitAllStrings(func(field string) error {
		curTextBytes += len(field)
		return nil
	})

	var ev EvictionStats
	if s.Evictions != nil {
		ev = *s.Evictions
	}
	var intEvicted, confEvicted int
	compacted := make([]bool, len(s.Failures))
	minActualJSON := 0

	var enc []byte
	var dst *[]byte
	if needBytes {
		dst = &enc
	}

	buildFailures := func() []Failure {
		rest := make([]Failure, 0, 1+remNonAggCount)
		aggCopy := agg
		aggCopy.Members = append([]FailureMember(nil), agg.Members...)
		rest = append(rest, aggCopy)
		for i, f := range s.Failures {
			if i == aggIdx || compacted[i] {
				continue
			}
			rest = append(rest, f)
		}
		return rest
	}

	commitCompact := func(cand State) {
		*s = cand
		if stats != nil {
			stats.InterruptedFailures = saturatingAddInt(stats.InterruptedFailures, intEvicted)
			stats.Failures = saturatingAddInt(stats.Failures, confEvicted)
		}
	}

	for step, vIdx := range victimIdxs {
		victim := s.Failures[vIdx]
		compacted[vIdx] = true
		victimText := victim.headerTextBytes()
		remNonAggText -= victimText
		remNonAggCount--

		member := foldVictimIntoAggregate(&agg, victim, aggIdx < 0 && step == 0)
		memberText := member.textBytes()
		aggMembersText += memberText

		if victim.Interrupted {
			intEvicted = saturatingAddInt(intEvicted, 1)
			ev.InterruptedFailures = saturatingAddInt(ev.InterruptedFailures, 1)
		} else {
			confEvicted = saturatingAddInt(confEvicted, 1)
			ev.Failures = saturatingAddInt(ev.Failures, 1)
		}
		if !(aggIdx < 0 && step == 0) {
			curEntries--
		}
		oldAggHeaderText := aggHeaderText
		aggHeaderText = agg.headerTextBytes()
		curTextBytes = curTextBytes - victimText + memberText + (aggHeaderText - oldAggHeaderText)
		if minActualJSON > 0 {
			maxDrop := 6*victimText + 300
			if oldAggHeaderText > aggHeaderText {
				maxDrop += 6 * (oldAggHeaderText - aggHeaderText)
			}
			minActualJSON -= maxDrop
		}

		// Provable lower bound on encoded JSON bytes across non-monotonic steps.
		lowerBoundJSON := fixedBytes + 158 + aggHeaderText + aggMembersText + 16*len(agg.Members) + remNonAggText + 80*remNonAggCount
		if curEntries <= MaxEntries && curTextBytes <= MaxBytes && lowerBoundJSON <= maxBytes && minActualJSON <= maxBytes {
			cand := *s
			cand.Failures = buildFailures()
			evCopy := ev
			cand.Evictions = &evCopy
			if n, e := encodeToScratch(&cand, maxBytes, dst); e == nil {
				commitCompact(cand)
				return enc, true
			} else if n > maxBytes {
				minActualJSON = n
			}
		}
	}

	cand := *s
	cand.Failures = buildFailures()
	evCopy := ev
	cand.Evictions = &evCopy
	commitCompact(cand)
	return nil, false
}

func compactExcerptPreview(ex Excerpt, limit int) string {
	if limit < 8 || (ex.Head == "" && ex.Tail == "") {
		return ""
	}
	if ex.Tail == "" {
		return textutil.Prefix(ex.Head, limit)
	}
	const sep = "\n...\n"
	if len(ex.Head)+len(sep)+len(ex.Tail) <= limit {
		return ex.Head + sep + ex.Tail
	}
	avail := limit - len(sep)
	if avail < 2 {
		return textutil.Prefix(ex.Head, limit)
	}
	return textutil.Prefix(ex.Head, avail/2) + sep + textutil.Suffix(ex.Tail, avail-avail/2)
}

func boundConstraints(s *State, stats *EvictionStats) {
	totalBytes := 0
	for _, c := range s.Constraints {
		totalBytes += len(c.Source) + len(c.Content)
	}
	if len(s.Constraints) <= MaxConstraintEntries && totalBytes <= MaxConstraintBytes {
		return
	}
	var drop []int
	remCount := len(s.Constraints)
	for i, c := range s.Constraints {
		if remCount <= MaxConstraintEntries && totalBytes <= MaxConstraintBytes {
			break
		}
		if s.ActiveTask != nil && c == *s.ActiveTask {
			continue
		}
		drop = append(drop, i)
		remCount--
		totalBytes -= len(c.Source) + len(c.Content)
	}
	if len(drop) > 0 {
		s.Constraints = dropIndices(s.Constraints, drop)
		recordEviction(s, stats, func(e *EvictionStats) { e.Constraints = saturatingAddInt(e.Constraints, len(drop)) })
	}
}

func marshalFixedStateLen(s *State) (int, error) {
	base := *s
	base.Failures = nil
	base.Evictions = nil
	buf := encodeBufPool.Get().(*bytes.Buffer)
	buf.Reset()
	defer func() {
		if buf.Cap() <= 512*1024 {
			encodeBufPool.Put(buf)
		}
	}()
	if err := json.NewEncoder(buf).Encode(base); err != nil {
		return 0, err
	}
	n := buf.Len()
	if n > 0 && buf.Bytes()[n-1] == '\n' {
		n--
	}
	return n, nil
}
