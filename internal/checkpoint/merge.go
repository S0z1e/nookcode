package checkpoint

import (
	"fmt"
	"slices"

	"nook/internal/verification"
)

// Merge owns its result and leaves both inputs unchanged, including on errors.
// Bounds fail closed instead of evicting or compacting historical records.
func Merge(previous State, d Delta) (State, error) {
	if err := d.validate(true); err != nil {
		return State{}, err
	}
	if err := preparePreviousState(&previous, true); err != nil {
		return State{}, err
	}
	out := Clone(previous)
	if err := applyDeltaInPlace(&out, d, false); err != nil {
		return State{}, err
	}
	normalizeEmptySlices(&out)
	if _, err := encodeToScratch(&out, MaxBytes, nil); err != nil {
		return State{}, err
	}
	return out, nil
}

// MergeWithEviction behaves like Merge, but deduplicates and bounds older
// non-active constraints and, when the combined state exceeds MaxEntries or
// MaxBytes, deterministically evicts historical records and compacts failures.
func MergeWithEviction(previous State, d Delta) (State, error) {
	out, _, err := MergeWithEvictionStats(previous, d)
	return out, err
}

// MergeWithEvictionStats is MergeWithEviction returning structured eviction counts.
func MergeWithEvictionStats(previous State, d Delta) (State, EvictionStats, error) {
	return MergeWithBudgetStats(previous, d, MaxBytes)
}

// MergeWithBudgetStats merges d onto previous and bounds the result to
// maxBytes (clamped to MaxBytes), returning structured eviction counts.
func MergeWithBudgetStats(previous State, d Delta, maxBytes int) (State, EvictionStats, error) {
	merged, err := MergeUnbounded(previous, d)
	if err != nil {
		return State{}, EvictionStats{}, err
	}
	return finalizeOwnedWithBudgetStats(&merged, normalizeBudget(maxBytes))
}

// MergeUnbounded applies Delta onto previous without enforcing checkpoint-wide
// MaxEntries/MaxBytes bounds or evicting records. Per-record validation and
// source/pending invariants still apply.
func MergeUnbounded(previous State, d Delta) (State, error) {
	if err := d.validate(false); err != nil {
		return State{}, err
	}
	if err := preparePreviousState(&previous, false); err != nil {
		return State{}, err
	}
	out := Clone(previous)
	if err := applyDeltaInPlace(&out, d, false); err != nil {
		return State{}, err
	}
	return out, nil
}

// MergeUnboundedInPlace mutates s directly with d without enforcing
// checkpoint-wide entry or byte bounds. On error, s is guaranteed unchanged.
func MergeUnboundedInPlace(s *State, d Delta) error {
	setVersion := s.Version == 0
	if setVersion {
		if hasState(*s) {
			return fmt.Errorf("unversioned checkpoint contains state")
		}
	} else if s.Version != Version {
		return fmt.Errorf("unsupported checkpoint version %d", s.Version)
	}
	if err := d.validate(false); err != nil {
		return err
	}
	return applyDeltaInPlace(s, d, setVersion)
}

// MergeUnboundedBatch applies a slice of deltas onto previous in a single clone.
func MergeUnboundedBatch(previous State, deltas []Delta) (State, error) {
	if err := preparePreviousState(&previous, false); err != nil {
		return State{}, err
	}
	out := Clone(previous)
	for _, d := range deltas {
		if err := MergeUnboundedInPlace(&out, d); err != nil {
			return State{}, err
		}
	}
	return out, nil
}

// FinalizeWithEvictionStats bounds constraints and evicts/compacts historical
// records as needed so s fits within MaxEntries and MaxBytes.
func FinalizeWithEvictionStats(s State) (State, EvictionStats, error) {
	return FinalizeWithBudgetStats(s, MaxBytes)
}

// FinalizeWithBudgetStats bounds constraints and evicts/compacts historical
// records as needed so s fits within MaxEntries and maxBytes (clamped to MaxBytes).
func FinalizeWithBudgetStats(s State, maxBytes int) (State, EvictionStats, error) {
	out := Clone(s)
	if err := preparePreviousState(&out, false); err != nil {
		return State{}, EvictionStats{}, err
	}
	return finalizeOwnedWithBudgetStats(&out, normalizeBudget(maxBytes))
}

func normalizeBudget(maxBytes int) int {
	if maxBytes <= 0 || maxBytes > MaxBytes {
		return MaxBytes
	}
	return maxBytes
}

func finalizeOwnedWithBudgetStats(out *State, maxBytes int) (State, EvictionStats, error) {
	ensureFailureSeqs(out.Failures)
	var stats EvictionStats
	boundConstraints(out, &stats)
	if _, err := encodeWithEvictionValidated(out, maxBytes, &stats, true, false); err != nil {
		return State{}, EvictionStats{}, err
	}
	normalizeEmptySlices(out)
	return *out, stats, nil
}

func preparePreviousState(s *State, checkLimits bool) error {
	if s.Version == 0 {
		if hasState(*s) {
			return fmt.Errorf("unversioned checkpoint contains state")
		}
		s.Version = Version
		return nil
	}
	if checkLimits {
		return s.validate()
	}
	return s.validateStructure()
}

func hasState(s State) bool {
	return s.ActiveTask != nil || s.entryCount() != 0 || s.Evictions != nil
}

func nilIfEmpty[T any](s []T) []T {
	if len(s) == 0 {
		return nil
	}
	return s
}

func normalizeEmptySlices(s *State) {
	s.Constraints = nilIfEmpty(s.Constraints)
	s.Decisions = nilIfEmpty(s.Decisions)
	s.Verification = nilIfEmpty(s.Verification)
	s.Failures = nilIfEmpty(s.Failures)
	for i := range s.Failures {
		s.Failures[i].Members = nilIfEmpty(s.Failures[i].Members)
	}
	s.Pending = nilIfEmpty(s.Pending)
	s.Jobs = nilIfEmpty(s.Jobs)
	s.Artifacts = nilIfEmpty(s.Artifacts)
}

func checkCrossSliceSources(out *State, incomingConstraints, incomingDecisions []Text, constraintSources map[string]Text) error {
	if len(incomingConstraints) > 0 {
		for _, list := range [2][]Text{out.Decisions, incomingDecisions} {
			for _, dec := range list {
				if _, dup := constraintSources[dec.Source]; dup {
					return fmt.Errorf("duplicate checkpoint text source")
				}
			}
		}
		return nil
	}
	if len(incomingDecisions) == 0 || len(out.Constraints) == 0 {
		return nil
	}
	if len(incomingDecisions) == 1 {
		if slices.ContainsFunc(out.Constraints, func(c Text) bool { return c.Source == incomingDecisions[0].Source }) {
			return fmt.Errorf("duplicate checkpoint text source")
		}
		return nil
	}
	cSources := strSetPool.get(len(out.Constraints))
	defer strSetPool.put(cSources)
	for _, c := range out.Constraints {
		cSources.m[c.Source] = struct{}{}
	}
	for _, dec := range incomingDecisions {
		if _, dup := cSources.m[dec.Source]; dup {
			return fmt.Errorf("duplicate checkpoint text source")
		}
	}
	return nil
}

// applyDeltaInPlace mutates an owned State with a validated Delta. All conflict
// and immutability checks run before any field of out is modified so errors
// leave *out bit-for-bit unchanged.
func applyDeltaInPlace(out *State, d Delta, setVersion bool) error {
	// Phase A: pure validation and conflict detection (zero mutations to *out).
	nextActive := out.ActiveTask
	if d.ActiveTask != nil {
		nextActive = clonePtr(d.ActiveTask)
	}
	incomingConstraints := d.Constraints
	if d.ActiveTask != nil {
		incomingConstraints = make([]Text, len(d.Constraints)+1)
		copy(incomingConstraints, d.Constraints)
		incomingConstraints[len(d.Constraints)] = *d.ActiveTask
	}
	var newConstraints []Text
	var constraintSources map[string]Text
	if len(incomingConstraints) > 0 {
		var err error
		newConstraints, constraintSources, err = mergeConstraints(out.Constraints, incomingConstraints, nextActive)
		if err != nil {
			return err
		}
	}
	var decisionsToAppend []Text
	if len(d.Decisions) > 0 {
		var err error
		decisionsToAppend, err = planMergeText(out.Decisions, d.Decisions)
		if err != nil {
			return err
		}
	}
	if err := checkCrossSliceSources(out, incomingConstraints, d.Decisions, constraintSources); err != nil {
		return err
	}
	// Validate Pending identity against pre-mutation out.Pending BEFORE
	// ResolvedCalls removal so a single Delta cannot resolve and rewrite ID.
	if len(d.Pending) > 0 {
		knownCalls := make(map[string]PendingCall, len(out.Pending)+len(d.Pending))
		for _, old := range out.Pending {
			knownCalls[old.ID] = old
		}
		for _, added := range d.Pending {
			if old, ok := knownCalls[added.ID]; ok && old != added {
				return fmt.Errorf("pending checkpoint call identity changed")
			}
			knownCalls[added.ID] = added
		}
	}

	// Phase B: infallible commit.
	if setVersion {
		out.Version = Version
	}
	if len(incomingConstraints) > 0 {
		out.Constraints = newConstraints
	}
	if len(decisionsToAppend) > 0 {
		out.Decisions = append(out.Decisions, decisionsToAppend...)
	}
	if d.ActiveTask != nil {
		out.ActiveTask = nextActive
	}
	if len(d.Verification) > 0 {
		addedVer := slices.Clone(d.Verification)
		for i := range addedVer {
			addedVer[i].ExitCode = clonePtr(addedVer[i].ExitCode)
		}
		out.Verification = upsertKey(out.Verification, addedVer, func(e verification.Evidence) string { return e.Check })
	}
	if len(d.ResolvedFailures) > 0 {
		out.Failures = removeFailures(out.Failures, d.ResolvedFailures)
	}
	if len(d.Failures) > 0 {
		out.Failures = upsertFailuresInPlace(out.Failures, d.Failures)
	}
	if len(d.ResolvedCalls) > 0 {
		out.Pending = remove(out.Pending, d.ResolvedCalls, func(p PendingCall) string { return p.ID })
	}
	if len(d.Pending) > 0 {
		out.Pending = upsertKey(out.Pending, d.Pending, func(p PendingCall) string { return p.ID })
	}
	if d.RefreshJobs {
		seen := jobSetPool.get(len(d.Jobs))
		for _, job := range d.Jobs {
			seen.m[jobKey(job)] = struct{}{}
		}
		for i := range out.Jobs {
			if out.Jobs[i].Status == Running {
				if _, ok := seen.m[jobKey(out.Jobs[i])]; !ok {
					out.Jobs[i].Status = Unknown
				}
			}
		}
		jobSetPool.put(seen)
	}
	if len(d.Jobs) > 0 {
		addedJobs := slices.Clone(d.Jobs)
		for i := range addedJobs {
			addedJobs[i].ExitCode = clonePtr(addedJobs[i].ExitCode)
		}
		out.Jobs = upsertKey(out.Jobs, addedJobs, jobKey)
	}
	if len(d.Artifacts) > 0 {
		out.Artifacts = upsertKey(out.Artifacts, d.Artifacts, func(a Artifact) Artifact { return a })
	}
	return nil
}

func mergeConstraints(old, added []Text, nextActive *Text) ([]Text, map[string]Text, error) {
	bySource := make(map[string]Text, len(old)+len(added))
	for _, list := range [2][]Text{old, added} {
		for _, item := range list {
			if prev, ok := bySource[item.Source]; ok {
				if prev != item {
					return nil, nil, fmt.Errorf("checkpoint source %q changed", item.Source)
				}
				continue
			}
			bySource[item.Source] = item
		}
	}
	buf := make([]Text, 0, len(old)+len(added))
	alive := make([]bool, 0, len(old)+len(added))
	liveSource := make(map[string]struct{}, len(old)+len(added))
	contentIdx := make(map[string]int, len(old)+len(added))
	for _, item := range old {
		buf, alive = append(buf, item), append(alive, true)
		liveSource[item.Source] = struct{}{}
		if _, exists := contentIdx[item.Content]; !exists {
			contentIdx[item.Content] = len(buf) - 1
		}
	}
	for _, item := range added {
		if _, ok := liveSource[item.Source]; ok {
			continue
		}
		if dupIdx, ok := contentIdx[item.Content]; ok && alive[dupIdx] {
			if nextActive != nil && buf[dupIdx] == *nextActive && nextActive.Source != item.Source {
				continue
			}
			alive[dupIdx] = false
			delete(liveSource, buf[dupIdx].Source)
		}
		buf, alive = append(buf, item), append(alive, true)
		liveSource[item.Source], contentIdx[item.Content] = struct{}{}, len(buf)-1
	}
	merged := make([]Text, 0, len(liveSource))
	for i, item := range buf {
		if alive[i] {
			merged = append(merged, item)
		}
	}
	return merged, bySource, nil
}

func planMergeText(old, added []Text) ([]Text, error) {
	if len(added) == 1 {
		item := added[0]
		for i := range old {
			if old[i].Source == item.Source {
				if old[i] != item {
					return nil, fmt.Errorf("checkpoint source %q changed", item.Source)
				}
				return nil, nil
			}
		}
		return added, nil
	}
	bySource := make(map[string]Text, len(old)+len(added))
	for _, item := range old {
		bySource[item.Source] = item
	}
	var toAppend []Text
	for _, item := range added {
		if prev, ok := bySource[item.Source]; ok {
			if prev != item {
				return nil, fmt.Errorf("checkpoint source %q changed", item.Source)
			}
			continue
		}
		bySource[item.Source] = item
		toAppend = append(toAppend, item)
	}
	return toAppend, nil
}

// upsertKey updates existing items or appends new ones, placing every updated
// item at the end so slice order reflects the last occurrence.
func upsertKey[T any, K comparable](old, added []T, key func(T) K) []T {
	if len(added) == 0 {
		return old
	}
	if len(added) == 1 {
		item := added[0]
		k := key(item)
		for i := range old {
			if key(old[i]) == k {
				copy(old[i:], old[i+1:])
				old[len(old)-1] = item
				return old
			}
		}
		return append(old, item)
	}
	lastIdx := make(map[K]int, len(added))
	for i, item := range added {
		lastIdx[key(item)] = i
	}
	out := make([]T, 0, len(old)+len(added))
	for _, item := range old {
		if _, replaced := lastIdx[key(item)]; !replaced {
			out = append(out, item)
		}
	}
	for i, item := range added {
		if lastIdx[key(item)] == i {
			out = append(out, item)
		}
	}
	return out
}

func upsertFailuresInPlace(out, added []Failure) []Failure {
	nextSeq := ensureFailureSeqs(out)
	for _, item := range added {
		if len(item.Members) > 0 {
			item.Members = slices.Clone(item.Members)
		}
		idx := slices.IndexFunc(out, func(f Failure) bool { return f.Fingerprint == item.Fingerprint })
		if idx >= 0 {
			prev := out[idx]
			if !item.Aggregate && !prev.Aggregate {
				item.Count = saturatingAddInt(prev.occurrences(), item.occurrences())
			}
			out = append(out[:idx], out[idx+1:]...)
		} else if !item.Aggregate {
			for ai := range out {
				if !out[ai].Aggregate {
					continue
				}
				removed, keep := detachAggregateMembers(&out[ai], func(m FailureMember) bool {
					return m.Fingerprint == item.Fingerprint
				})
				if len(removed) == 0 {
					continue
				}
				item.Count = saturatingAddInt(removed[0].occurrences(), item.occurrences())
				if !keep {
					out = append(out[:ai], out[ai+1:]...)
				}
				break
			}
		}
		if item.Aggregate {
			out = append([]Failure{item}, out...)
		} else {
			nextSeq = nextFailureSeq(nextSeq)
			item.Seq = nextSeq
			out = append(out, item)
		}
	}
	return out
}

func removeFailures(old []Failure, keys []string) []Failure {
	if len(keys) == 0 || len(old) == 0 {
		return old
	}
	removed := strSetPool.get(len(keys))
	defer strSetPool.put(removed)
	for _, k := range keys {
		removed.m[k] = struct{}{}
	}
	out := make([]Failure, 0, len(old))
	for _, item := range old {
		if !item.Aggregate {
			if _, ok := removed.m[item.Fingerprint]; !ok {
				out = append(out, item)
			}
			continue
		}
		if len(item.Members) == 0 {
			out = append(out, item)
			continue
		}
		if _, keep := detachAggregateMembers(&item, func(m FailureMember) bool { _, ok := removed.m[m.Fingerprint]; return ok }); keep {
			out = append(out, item)
		}
	}
	return out
}

func remove[T any](old []T, keys []string, key func(T) string) []T {
	removed := strSetPool.get(len(keys))
	defer strSetPool.put(removed)
	for _, k := range keys {
		removed.m[k] = struct{}{}
	}
	out := old[:0]
	for _, item := range old {
		if _, ok := removed.m[key(item)]; !ok {
			out = append(out, item)
		}
	}
	return out
}
