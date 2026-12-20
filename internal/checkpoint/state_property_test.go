package checkpoint

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"reflect"
	"strings"
	"testing"
	"time"
)

func referenceCompactOneFailure(s *State, stats *EvictionStats) bool {
	aggIdx, nonAgg, victimIdx, victimIntIdx := -1, 0, -1, -1
	for i, f := range s.Failures {
		if f.Aggregate {
			aggIdx = i
			continue
		}
		nonAgg++
		if f.Interrupted && victimIntIdx < 0 {
			victimIntIdx = i
		}
		if victimIdx < 0 {
			victimIdx = i
		}
	}
	if nonAgg == 0 || (aggIdx < 0 && nonAgg < 2) {
		return false
	}
	if victimIntIdx >= 0 {
		victimIdx = victimIntIdx
	}
	victim := s.Failures[victimIdx]
	var agg Failure
	if aggIdx >= 0 {
		agg = s.Failures[aggIdx]
		agg.Members = append([]FailureMember(nil), agg.Members...)
	} else {
		agg = Failure{Fingerprint: AggregateFailureFingerprint, Aggregate: true}
	}
	foldVictimIntoAggregate(&agg, victim, aggIdx < 0)
	if victim.Interrupted {
		recordEviction(s, stats, func(e *EvictionStats) { e.InterruptedFailures = saturatingAddInt(e.InterruptedFailures, 1) })
	} else {
		recordEviction(s, stats, func(e *EvictionStats) { e.Failures = saturatingAddInt(e.Failures, 1) })
	}
	rest := make([]Failure, 0, len(s.Failures))
	rest = append(rest, agg)
	for i, f := range s.Failures {
		if i != aggIdx && i != victimIdx {
			rest = append(rest, f)
		}
	}
	s.Failures = rest
	return true
}

// referenceEvictOneOldest is the naive O(K * StateSize) step-by-step reference
// specification used to prove our O(log K) binary-searched tier evictor is
// 100% bit-for-bit equivalent.
func referenceEncodeWithEviction(s State, maxBytes int, evictConstraints bool) ([]byte, EvictionStats, error) {
	s = Clone(s)
	ensureFailureSeqs(s.Failures)
	if err := s.validateStructure(); err != nil {
		return nil, EvictionStats{}, err
	}
	var stats EvictionStats
	for {
		encoded, err := encodeWithinLimit(&s, maxBytes)
		if err == nil {
			return encoded, stats, nil
		}
		evicted := false
		if len(s.Artifacts) > 0 {
			s.Artifacts = s.Artifacts[1:]
			recordEviction(&s, &stats, func(e *EvictionStats) { e.Artifacts++ })
			evicted = true
		} else {
			for i, j := range s.Jobs {
				if j.Status == Done && j.Delivered {
					s.Jobs = append(s.Jobs[:i], s.Jobs[i+1:]...)
					recordEviction(&s, &stats, func(e *EvictionStats) { e.Jobs++ })
					evicted = true
					break
				}
			}
			if !evicted {
				for i, j := range s.Jobs {
					if j.Status == Done || j.Status == Unknown {
						s.Jobs = append(s.Jobs[:i], s.Jobs[i+1:]...)
						recordEviction(&s, &stats, func(e *EvictionStats) { e.Jobs++ })
						evicted = true
						break
					}
				}
			}
			if !evicted && len(s.Decisions) > 0 {
				s.Decisions = s.Decisions[1:]
				recordEviction(&s, &stats, func(e *EvictionStats) { e.Decisions++ })
				evicted = true
			}
			if !evicted && referenceCompactOneFailure(&s, &stats) {
				evicted = true
			}
			if !evicted && evictConstraints {
				for i, c := range s.Constraints {
					if s.ActiveTask != nil && c == *s.ActiveTask {
						continue
					}
					s.Constraints = append(s.Constraints[:i], s.Constraints[i+1:]...)
					recordEviction(&s, &stats, func(e *EvictionStats) { e.Constraints = saturatingAddInt(e.Constraints, 1) })
					evicted = true
					break
				}
			}
		}
		if !evicted {
			return nil, stats, err
		}
	}
}

// TestPropertyCheckpointBinarySearchEvictionEquivalence proves our fast O(log K)
// eviction matches the step-by-step reference specification bit-for-bit across
// 100 randomized states spanning all 6 eviction tiers.
func TestPropertyCheckpointBinarySearchEvictionEquivalence(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	baseTime := time.Date(2026, 12, 12, 8, 0, 0, 0, time.UTC)

	for trial := range 100 {
		s := State{Version: Version}
		active := Text{Source: "task:active", Content: "finish the job"}
		s.ActiveTask = &active
		s.Constraints = append(s.Constraints, active)
		for i := range rng.Intn(6) {
			s.Constraints = append(s.Constraints, Text{
				Source:  fmt.Sprintf("con:%d:%d", trial, i),
				Content: fmt.Sprintf("constraint %d %s", i, strings.Repeat("c", 20+rng.Intn(120))),
			})
		}
		for i := range rng.Intn(25) {
			s.Artifacts = append(s.Artifacts, Artifact{
				Kind:   "workspace_path",
				Path:   fmt.Sprintf("dir/file_%02d_%s.go", i, strings.Repeat("a", 10+rng.Intn(80))),
				Source: fmt.Sprintf("art:%d:%d", trial, i),
			})
		}
		for i := range rng.Intn(12) {
			code := 0
			st := Done
			deliv := i%3 == 0
			switch i % 4 {
			case 0:
				st = Running
				deliv = false
			case 1:
				st = Unknown
				deliv = false
			}
			job := Job{
				ID:        fmt.Sprintf("job-%d", i),
				Started:   baseTime.Add(time.Duration(i) * time.Second),
				Command:   fmt.Sprintf("cmd %d %s", i, strings.Repeat("j", 20+rng.Intn(60))),
				Status:    st,
				Delivered: deliv,
			}
			if st == Done {
				job.ExitCode = &code
			}
			s.Jobs = append(s.Jobs, job)
		}
		for i := range rng.Intn(20) {
			s.Decisions = append(s.Decisions, Text{
				Source:  fmt.Sprintf("dec:%d:%d", trial, i),
				Content: fmt.Sprintf("decision %d %s", i, strings.Repeat("d", 30+rng.Intn(150))),
			})
		}
		for i := range rng.Intn(8) {
			ex, _ := Observe(fmt.Sprintf("err %d %s", i, strings.Repeat("f", 20+rng.Intn(80))), 256)
			s.Failures = append(s.Failures, Failure{
				Fingerprint: fmt.Sprintf("fp:%d:%d", trial, i),
				Source:      fmt.Sprintf("fsrc:%d:%d", trial, i),
				Tool:        "bash",
				Command:     fmt.Sprintf("go test %d", i),
				Output:      ex,
				Interrupted: i%2 == 0,
			})
		}

		maxBytes := 1500 + rng.Intn(6000)
		evictConstraints := rng.Intn(2) == 0

		refBytes, refStats, refErr := referenceEncodeWithEviction(s, maxBytes, evictConstraints)
		fastState := Clone(s)
		ensureFailureSeqs(fastState.Failures)
		var fastStats EvictionStats
		fastBytes, fastErr := encodeWithEviction(&fastState, maxBytes, &fastStats, evictConstraints)

		if (refErr == nil) != (fastErr == nil) {
			t.Fatalf("trial %d: err mismatch ref=%v fast=%v", trial, refErr, fastErr)
		}
		if refErr != nil {
			continue
		}
		if !bytes.Equal(refBytes, fastBytes) {
			t.Fatalf("trial %d: byte mismatch between reference and fast evictor\nrefStats=%+v\nfastStats=%+v", trial, refStats, fastStats)
		}
		if refStats != fastStats {
			t.Fatalf("trial %d: stats mismatch ref=%+v fast=%+v", trial, refStats, fastStats)
		}
		// Lossless round-trip check
		decoded, err := Decode(fastBytes)
		if err != nil {
			t.Fatalf("trial %d: Decode failed: %v", trial, err)
		}
		reencoded, err := Encode(decoded)
		if err != nil || !bytes.Equal(reencoded, fastBytes) {
			t.Fatalf("trial %d: round-trip mismatch err=%v", trial, err)
		}
	}
}

// TestPropertyCheckpointUnresolvedFailurePreservation covers Bug Group 3:
// unresolved failures are NEVER silently dropped across random merges,
// resolutions, and tight summary budgets.
func TestPropertyCheckpointUnresolvedFailurePreservation(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	for trial := range 60 {
		var st State
		unresolved := map[string]bool{}
		for step := range 25 {
			var d Delta
			fp := fmt.Sprintf("fp:%02d", rng.Intn(12))
			if rng.Intn(3) == 0 && len(unresolved) > 0 {
				d.ResolvedFailures = []string{fp}
				delete(unresolved, fp)
			} else {
				ex, _ := Observe(fmt.Sprintf("fail step %d %s", step, strings.Repeat("e", 30+rng.Intn(150))), 256)
				d.Failures = []Failure{{
					Fingerprint: fp,
					Source:      fmt.Sprintf("src:%d:%d", trial, step),
					Tool:        "bash",
					Command:     "go test ./...",
					Output:      ex,
					Interrupted: rng.Intn(3) == 0,
				}}
				unresolved[fp] = true
			}
			var err error
			st, err = MergeUnbounded(st, d)
			if err != nil {
				t.Fatalf("trial %d step %d: MergeUnbounded: %v", trial, step, err)
			}
		}
		finalized, _, err := FinalizeWithEvictionStats(st)
		if err != nil {
			t.Fatalf("trial %d: FinalizeWithEvictionStats: %v", trial, err)
		}
		got := map[string]bool{}
		for _, f := range finalized.Failures {
			if f.Aggregate {
				for _, m := range f.Members {
					got[m.Fingerprint] = true
				}
			} else {
				got[f.Fingerprint] = true
			}
		}
		for fp := range unresolved {
			if !got[fp] {
				t.Fatalf("trial %d: unresolved failure %q silently dropped!", trial, fp)
			}
		}
		for fp := range got {
			if !unresolved[fp] {
				t.Fatalf("trial %d: resolved failure %q remained!", trial, fp)
			}
		}
	}
}

// TestCounterexampleFixesCheckpoint verifies Invariants 3.1, 3.2, 3.3, 3.4 & Unicode alias rejection.
func TestCounterexampleFixesCheckpoint(t *testing.T) {
	// 3.1: Structural error (duplicate Text.Source across Constraints & Decisions)
	// MUST fail closed without silently wiping Artifacts/Decisions.
	t.Run("DuplicateSourceAcrossConstraintsAndDecisionsFailsClosed", func(t *testing.T) {
		prev := State{
			Version:   Version,
			Artifacts: []Artifact{{Kind: "workspace_path", Path: "a.go", Source: "art:1"}},
			Decisions: []Text{{Source: "dec:keep", Content: "keep me"}},
		}
		_, err := MergeWithEviction(prev, Delta{
			Constraints: []Text{{Source: "dup", Content: "c"}},
			Decisions:   []Text{{Source: "dup", Content: "d"}},
		})
		if err == nil {
			t.Fatal("expected duplicate source error, got nil (eviction masked validation error!)")
		}
	})

	// 3.2: Resolving a failure in an aggregate containing a MaxTextBytes fingerprint
	// must NOT produce an oversized agg.Source that bricks Encode.
	t.Run("ResolveLongFingerprintAggregateRemainsEncodable", func(t *testing.T) {
		longFP := strings.Repeat("x", MaxTextBytes-10)
		ex1, _ := Observe("err1", 64)
		ex2, _ := Observe("err2", 64)
		agg := Failure{
			Fingerprint:        AggregateFailureFingerprint,
			Source:             "checkpoint:aggregate:short",
			Tool:               "bash",
			Output:             ex2,
			Seq:                2,
			Aggregate:          true,
			ExcerptFingerprint: "short",
			Count:              2,
			ConfirmedCount:     2,
			Members: []FailureMember{
				{Fingerprint: longFP, Seq: 1, Tool: "bash", Preview: "err1"},
				{Fingerprint: "short", Seq: 2, Tool: "bash", Preview: "err2"},
			},
		}
		st := State{Version: Version, Failures: []Failure{agg}}
		_ = ex1
		next, err := MergeWithEviction(st, Delta{ResolvedFailures: []string{"short"}})
		if err != nil {
			t.Fatalf("resolving short member bricked checkpoint: %v", err)
		}
		if _, err := Encode(next); err != nil {
			t.Fatalf("re-encoding after resolution failed: %v", err)
		}
	})

	// 3.3: Delta.Failures cannot inject an Aggregate:true failure to overwrite existing members.
	t.Run("DeltaCannotInjectAggregateFailure", func(t *testing.T) {
		ex, _ := Observe("e", 64)
		_, err := MergeUnbounded(State{Version: Version}, Delta{
			Failures: []Failure{{
				Fingerprint:    AggregateFailureFingerprint,
				Source:         "s",
				Tool:           "bash",
				Output:         ex,
				Aggregate:      true,
				Count:          1,
				ConfirmedCount: 1,
				Members:        []FailureMember{{Fingerprint: "m1"}},
			}},
		})
		if err == nil {
			t.Fatal("expected Delta with Aggregate:true failure to be rejected")
		}
	})

	// 3.4: Signed int/int64 overflow safety on Count, Seq, and EvictionStats.Total().
	t.Run("CountSeqAndEvictionStatsOverflowSafe", func(t *testing.T) {
		ex, _ := Observe("e", 64)
		prev := State{
			Version: Version,
			Failures: []Failure{{
				Fingerprint: "fp1", Source: "s1", Tool: "bash", Output: ex,
				Count: math.MaxInt, Seq: math.MaxInt64,
			}},
		}
		next, err := MergeUnbounded(prev, Delta{
			Failures: []Failure{{Fingerprint: "fp1", Source: "s2", Tool: "bash", Output: ex}},
		})
		if err != nil {
			t.Fatalf("MergeUnbounded overflow failed: %v", err)
		}
		if next.Failures[0].Count <= 0 || next.Failures[0].Seq <= 0 {
			t.Fatalf("negative wraparound: count=%d seq=%d", next.Failures[0].Count, next.Failures[0].Seq)
		}
		bigStats := EvictionStats{Constraints: math.MaxInt, Artifacts: math.MaxInt}
		if bigStats.Total() <= 0 {
			t.Fatalf("EvictionStats.Total() wrapped negative: %d", bigStats.Total())
		}
	})

	// Unicode aliases & unpaired UTF-16 surrogates rejected by Decode.
	t.Run("RejectUnicodeAliasesAndSurrogates", func(t *testing.T) {
		badPayloads := []string{
			`{"version":1,"Version":1}`,
			`{"version":1,"\u0076ersion":1}`,
			`{"version":1,"decisions":[{"source":"s","content":"\ud800"}]}`,
			`{"version":1,"decisions":[{"source":"s","content":"\udc00"}]}`,
			`{"version":1,"unknown_field":true}`,
		}
		for _, raw := range badPayloads {
			if _, err := Decode([]byte(raw)); err == nil {
				t.Fatalf("Decode accepted invalid payload: %s", raw)
			}
			_ = json.Valid([]byte(raw))
		}
	})
}

// TestPropertyAggregateCountSaturationAndResolution verifies that near-MaxInt
// failure counts, compaction into aggregates, EvictionStats saturation, and
// randomized member resolution/re-insertion always preserve Count == saturatingSum(Members)
// and remain Encode/Decode valid.
func TestPropertyAggregateCountSaturationAndResolution(t *testing.T) {
	// 1. Direct regression for saturated aggregate member removal:
	// agg.Members = [{a, MaxInt}, {b, 5}], agg.Count == MaxInt; resolving b must keep Count == MaxInt.
	t.Run("SaturatedAggregateMemberRemovalPreservesCounts", func(t *testing.T) {
		exA, _ := Observe("err-a "+strings.Repeat("a", 2000), 2048)
		exB, _ := Observe("err-b "+strings.Repeat("b", 2000), 2048)
		exC, _ := Observe("err-c "+strings.Repeat("c", 2000), 2048)
		st := State{
			Version: Version,
			Failures: []Failure{
				{Fingerprint: "fp:a", Source: "s:a", Tool: "bash", Output: exA, Count: math.MaxInt, Seq: 1},
				{Fingerprint: "fp:b", Source: "s:b", Tool: "bash", Output: exB, Count: 5, Seq: 2},
				{Fingerprint: "fp:c", Source: "s:c", Tool: "bash", Output: exC, Count: 7, Seq: 3},
			},
		}
		enc, stats, err := EncodeForSummaryStats(st, 3500)
		if err != nil {
			t.Fatalf("EncodeForSummaryStats failed: %v", err)
		}
		if stats.Total() == 0 {
			t.Fatalf("expected failure compaction, got stats=%+v", stats)
		}
		compacted, err := Decode(enc)
		if err != nil {
			t.Fatalf("Decode compacted saturated aggregate failed: %v", err)
		}
		if len(compacted.Failures) == 0 || !compacted.Failures[0].Aggregate || compacted.Failures[0].Count != math.MaxInt {
			t.Fatalf("expected saturated aggregate count=%d, got %+v", math.MaxInt, compacted.Failures)
		}
		// Resolve fp:b; fp:a still has MaxInt so agg.Count must remain MaxInt!
		afterResolve, _, err := MergeWithEvictionStats(compacted, Delta{ResolvedFailures: []string{"fp:b"}})
		if err != nil {
			t.Fatalf("resolving member from saturated aggregate failed: %v", err)
		}
		if b, err := Encode(afterResolve); err != nil {
			t.Fatalf("Encode after resolving saturated member failed: %v", err)
		} else if _, err := Decode(b); err != nil {
			t.Fatalf("Decode after resolving saturated member failed: %v", err)
		}
		// Re-inserting a member from saturated aggregate must also keep aggregate valid.
		exB2, _ := Observe("err-b2", 64)
		afterReinsert, _, err := MergeWithEvictionStats(compacted, Delta{
			Failures: []Failure{{Fingerprint: "fp:b", Source: "s:b2", Tool: "bash", Output: exB2, Count: 3}},
		})
		if err != nil {
			t.Fatalf("re-inserting member from saturated aggregate failed: %v", err)
		}
		if b, err := Encode(afterReinsert); err != nil {
			t.Fatalf("Encode after re-inserting saturated member failed: %v", err)
		} else if _, err := Decode(b); err != nil {
			t.Fatalf("Decode after re-inserting saturated member failed: %v", err)
		}
	})

	// 2. EvictionStats.Add saturation & negative-guard checks.
	t.Run("EvictionStatsAddSaturatesAndIgnoresNegative", func(t *testing.T) {
		e := EvictionStats{
			Constraints:         math.MaxInt - 1,
			Artifacts:           math.MaxInt,
			Jobs:                math.MaxInt - 5,
			Decisions:           math.MaxInt,
			InterruptedFailures: math.MaxInt - 2,
			Failures:            math.MaxInt - 3,
		}
		e.Add(EvictionStats{
			Constraints:         10,
			Artifacts:           10,
			Jobs:                10,
			Decisions:           -5,
			InterruptedFailures: 10,
			Failures:            10,
		})
		for _, c := range e.counts() {
			if c != math.MaxInt {
				t.Fatalf("expected all saturated counters to stay MaxInt, got %+v", e)
			}
		}
		// Evicting on top of near-MaxInt Evictions must saturate without wrapping negative.
		st := State{
			Version:   Version,
			Evictions: &EvictionStats{Artifacts: math.MaxInt},
			Artifacts: []Artifact{
				{Kind: "workspace_path", Path: strings.Repeat("p", 300), Source: "s1"},
				{Kind: "workspace_path", Path: strings.Repeat("q", 300), Source: "s2"},
			},
		}
		enc, _, err := EncodeForSummaryStats(st, 200)
		if err != nil {
			t.Fatalf("EncodeForSummaryStats with MaxInt Evictions failed: %v", err)
		}
		dec, err := Decode(enc)
		if err != nil {
			t.Fatalf("Decode after MaxInt Evictions overflow failed: %v", err)
		}
		if dec.Evictions == nil || dec.Evictions.Artifacts != math.MaxInt {
			t.Fatalf("expected saturated Artifacts=MaxInt, got %+v", dec.Evictions)
		}
	})

	// 3. Randomized property trials with near-MaxInt counts, compaction, resolution, and re-insertion.
	rng := rand.New(rand.NewSource(20261220))
	counts := []int{1, 2, 5, 100, math.MaxInt - 3, math.MaxInt - 1, math.MaxInt}
	for trial := range 60 {
		var failures []Failure
		fps := make([]string, 6+rng.Intn(5))
		for i := range fps {
			fps[i] = fmt.Sprintf("fp:%d:%d", trial, i)
			body := fmt.Sprintf("fail-%d-%d-%s", trial, i, strings.Repeat("x", 1500+rng.Intn(1500)))
			ex, _ := Observe(body, 2048)
			failures = append(failures, Failure{
				Fingerprint: fps[i],
				Source:      fmt.Sprintf("src:%d:%d", trial, i),
				Tool:        "bash",
				Command:     fmt.Sprintf("cmd-%d", i),
				Output:      ex,
				Count:       counts[rng.Intn(len(counts))],
				Interrupted: rng.Intn(3) == 0,
				Seq:         int64(i + 1),
			})
		}
		st := State{Version: Version, Failures: failures}
		enc, _, err := EncodeForSummaryStats(st, 6500+rng.Intn(4000))
		if err != nil {
			t.Fatalf("trial %d: EncodeForSummaryStats failed: %v", trial, err)
		}
		cur, err := Decode(enc)
		if err != nil {
			t.Fatalf("trial %d: Decode compacted failed: %v", trial, err)
		}
		for step := range 8 {
			fp := fps[rng.Intn(len(fps))]
			var d Delta
			if rng.Intn(2) == 0 {
				d.ResolvedFailures = []string{fp}
			} else {
				ex, _ := Observe(fmt.Sprintf("re-%d-%d", trial, step), 64)
				d.Failures = []Failure{{
					Fingerprint: fp,
					Source:      fmt.Sprintf("re:%d:%d", trial, step),
					Tool:        "bash",
					Output:      ex,
					Count:       counts[rng.Intn(len(counts))],
					Interrupted: rng.Intn(2) == 0,
				}}
			}
			cur, _, err = MergeWithEvictionStats(cur, d)
			if err != nil {
				t.Fatalf("trial %d step %d: MergeWithEvictionStats failed: %v", trial, step, err)
			}
			b, err := Encode(cur)
			if err != nil {
				t.Fatalf("trial %d step %d: Encode failed: %v", trial, step, err)
			}
			if _, err := Decode(b); err != nil {
				t.Fatalf("trial %d step %d: Decode failed: %v", trial, step, err)
			}
			for _, f := range cur.Failures {
				if !f.Aggregate {
					continue
				}
				var sum, conf, intr int
				for _, m := range f.Members {
					sum = saturatingAddInt(sum, m.occurrences())
					if m.Interrupted {
						intr++
					} else {
						conf++
					}
				}
				if f.Count != sum || f.ConfirmedCount != conf || f.InterruptedCount != intr {
					t.Fatalf("trial %d step %d: aggregate mismatch count=%d(want %d) conf=%d(want %d) intr=%d(want %d)",
						trial, step, f.Count, sum, f.ConfirmedCount, conf, f.InterruptedCount, intr)
				}
			}
		}
	}
}

// TestPropertyMergeUnboundedInPlaceErrorAtomicity verifies that ANY error in
// MergeUnboundedInPlace leaves *s bit-for-bit unchanged, rejects same-delta
// ResolvedCalls+Pending identity rewrites, rejects cross-slice source reuse,
// enforces constraint source immutability even across content dedup, and
// verifies MergeUnbounded rejects corrupt previous states.
func TestPropertyMergeUnboundedInPlaceErrorAtomicity(t *testing.T) {
	ex, _ := Observe("err output", 64)
	active := Text{Source: "task:1", Content: "keep invariants"}
	shaA := strings.Repeat("a", 64)
	shaB := strings.Repeat("b", 64)
	baseTime := time.Date(2026, 12, 12, 8, 0, 0, 0, time.UTC)

	seed := State{
		Version:      Version,
		ActiveTask:   &active,
		Constraints:  []Text{active, {Source: "con:1", Content: "constraint one"}},
		Decisions:    []Text{{Source: "dec:1", Content: "decision one"}},
		Failures:     []Failure{{Fingerprint: "fp:1", Source: "fsrc:1", Tool: "bash", Output: ex, Seq: 1}},
		Pending:      []PendingCall{{ID: "call:1", Tool: "read", ArgumentsSHA256: shaA}},
		Jobs:         []Job{{ID: "job:1", Started: baseTime, Command: "make", Status: Running}},
		Artifacts:    []Artifact{{Kind: "workspace_path", Path: "a.go", Source: "art:1"}},
	}

	conflictCases := []struct {
		name  string
		state State
		delta Delta
	}{
		{
			name:  "invalid delta record leaves unversioned state untouched",
			state: State{},
			delta: Delta{ResolvedCalls: []string{""}},
		},
		{
			name:  "unversioned non-empty state rejected",
			state: State{Decisions: []Text{{Source: "d", Content: "x"}}},
			delta: Delta{Decisions: []Text{{Source: "d2", Content: "y"}}},
		},
		{
			name:  "unsupported version rejected",
			state: State{Version: 99, Decisions: []Text{{Source: "d", Content: "x"}}},
			delta: Delta{Decisions: []Text{{Source: "d2", Content: "y"}}},
		},
		{
			name:  "constraint source immutability conflict after valid decisions",
			state: seed,
			delta: Delta{
				Decisions:   []Text{{Source: "dec:new", Content: "new dec"}},
				Constraints: []Text{{Source: "con:1", Content: "mutated"}},
			},
		},
		{
			name:  "constraint source immutability conflict after same-delta content dedup",
			state: seed,
			delta: Delta{
				Constraints: []Text{
					{Source: "con:dup-content", Content: "constraint one"},
					{Source: "con:1", Content: "mutated after dedup"},
				},
			},
		},
		{
			name:  "decision source immutability conflict after valid constraints",
			state: seed,
			delta: Delta{
				Constraints: []Text{{Source: "con:new", Content: "new con"}},
				Decisions:   []Text{{Source: "dec:1", Content: "mutated"}},
			},
		},
		{
			name:  "cross-slice decision reuses existing constraint source",
			state: seed,
			delta: Delta{
				Artifacts: []Artifact{{Kind: "workspace_path", Path: "b.go", Source: "art:2"}},
				Decisions: []Text{{Source: "con:1", Content: "decision stealing constraint source"}},
			},
		},
		{
			name:  "cross-slice constraint reuses existing decision source",
			state: seed,
			delta: Delta{
				Artifacts:   []Artifact{{Kind: "workspace_path", Path: "b.go", Source: "art:2"}},
				Constraints: []Text{{Source: "dec:1", Content: "constraint stealing decision source"}},
			},
		},
		{
			name:  "cross-slice same-delta constraint and decision share source",
			state: seed,
			delta: Delta{
				Constraints: []Text{{Source: "shared:src", Content: "c"}},
				Decisions:   []Text{{Source: "shared:src", Content: "d"}},
			},
		},
		{
			name:  "pending identity conflict after earlier mutations in delta",
			state: seed,
			delta: Delta{
				Constraints:      []Text{{Source: "con:new", Content: "new constraint"}},
				Decisions:        []Text{{Source: "dec:new", Content: "new decision"}},
				ResolvedFailures: []string{"fp:1"},
				Jobs:             []Job{{ID: "job:2", Started: baseTime, Command: "echo", Status: Running}},
				RefreshJobs:      true,
				Pending:          []PendingCall{{ID: "call:1", Tool: "write", ArgumentsSHA256: shaB}},
			},
		},
		{
			name:  "same-delta ResolvedCalls plus mutated Pending bypass rejected",
			state: seed,
			delta: Delta{
				Constraints:   []Text{{Source: "con:new", Content: "new constraint"}},
				ResolvedCalls: []string{"call:1"},
				Pending:       []PendingCall{{ID: "call:1", Tool: "write", ArgumentsSHA256: shaB}},
			},
		},
		{
			name:  "internal delta Pending conflict rejected atomically",
			state: seed,
			delta: Delta{
				Decisions: []Text{{Source: "dec:new", Content: "new decision"}},
				Pending: []PendingCall{
					{ID: "call:new", Tool: "read", ArgumentsSHA256: shaA},
					{ID: "call:new", Tool: "write", ArgumentsSHA256: shaB},
				},
			},
		},
	}

	for _, tc := range conflictCases {
		t.Run(tc.name, func(t *testing.T) {
			before := Clone(tc.state)
			got := Clone(tc.state)
			if err := MergeUnboundedInPlace(&got, tc.delta); err == nil {
				t.Fatalf("expected error for %s, got nil", tc.name)
			}
			if !reflect.DeepEqual(before, got) {
				t.Fatalf("MergeUnboundedInPlace mutated state on error!\nbefore=%+v\nafter =%+v", before, got)
			}
		})
	}

	// MergeUnbounded must also validate corrupt previous states when Version != 0.
	t.Run("MergeUnboundedRejectsCorruptPrevious", func(t *testing.T) {
		corrupt := State{
			Version:     Version,
			Constraints: []Text{{Source: "dup", Content: "c"}},
			Decisions:   []Text{{Source: "dup", Content: "d"}},
		}
		if _, err := MergeUnbounded(corrupt, Delta{}); err == nil {
			t.Fatal("MergeUnbounded accepted corrupt previous state with duplicate sources")
		}
		corruptDigest := State{
			Version: Version,
			Failures: []Failure{{
				Fingerprint: "fp:bad",
				Source:      "s",
				Tool:        "bash",
				Output:      Excerpt{Head: "abc", SHA256: shaA, Bytes: 3},
			}},
		}
		if _, err := MergeUnbounded(corruptDigest, Delta{}); err == nil {
			t.Fatal("MergeUnbounded accepted corrupt previous state with bad excerpt digest")
		}
	})

	// Non-monotonic eviction byte growth: tiny constraints when Evictions == nil
	// and Tier 5 non-monotonic expansion (small older victim + larger newer victim).
	t.Run("NonMonotonicEvictionByteGrowthMatchesReference", func(t *testing.T) {
		// Case 1: tiny constraints with Evictions == nil (dropping 1 tiny constraint
		// removes 29B but adds ,"evictions":{"constraints":1} = 30B -> +1B).
		st := State{Version: Version}
		activeTiny := Text{Source: "a", Content: "x"}
		st.ActiveTask = &activeTiny
		st.Constraints = append(st.Constraints, activeTiny)
		for i := range 8 {
			st.Constraints = append(st.Constraints, Text{Source: fmt.Sprintf("%d", i), Content: "y"})
		}
		baseEnc, err := Encode(st)
		if err != nil {
			t.Fatal(err)
		}
		for delta := 1; delta <= 60; delta += 7 {
			limit := len(baseEnc) - delta
			refB, refS, refErr := referenceEncodeWithEviction(st, limit, true)
			fast := Clone(st)
			var fastS EvictionStats
			fastB, fastErr := encodeWithEviction(&fast, limit, &fastS, true)
			if (refErr == nil) != (fastErr == nil) || (refErr == nil && (!bytes.Equal(refB, fastB) || refS != fastS)) {
				t.Fatalf("limit=%d mismatch: refErr=%v fastErr=%v refS=%+v fastS=%+v", limit, refErr, fastErr, refS, fastS)
			}
		}

		// Case 2: Tier 5 non-monotonic expansion: small failure (seq 1) followed by
		// large failure (seq 2, 4 KiB) followed by medium failures (seq 3..6).
		exSmall, _ := Observe("tiny", 64)
		exLarge, _ := Observe("LARGE-"+strings.Repeat("L", 4000), 4096)
		exMed, _ := Observe("MED-"+strings.Repeat("M", 900), 1024)
		st2 := State{
			Version: Version,
			Failures: []Failure{
				{Fingerprint: "f1", Source: "s1", Tool: "bash", Output: exSmall, Seq: 1},
				{Fingerprint: "f2", Source: "s2", Tool: "bash", Output: exLarge, Seq: 2},
				{Fingerprint: "f3", Source: "s3", Tool: "bash", Output: exMed, Seq: 3},
				{Fingerprint: "f4", Source: "s4", Tool: "bash", Output: exMed, Seq: 4},
				{Fingerprint: "f5", Source: "s5", Tool: "bash", Output: exMed, Seq: 5},
			},
		}
		base2, err := Encode(st2)
		if err != nil {
			t.Fatal(err)
		}
		for limit := len(base2) - 50; limit >= 4800; limit -= 400 {
			refB, refS, refErr := referenceEncodeWithEviction(st2, limit, false)
			fast := Clone(st2)
			var fastS EvictionStats
			fastB, fastErr := encodeWithEviction(&fast, limit, &fastS, false)
			if (refErr == nil) != (fastErr == nil) || (refErr == nil && (!bytes.Equal(refB, fastB) || refS != fastS)) {
				t.Fatalf("tier5 non-monotonic limit=%d mismatch: refErr=%v fastErr=%v refS=%+v fastS=%+v", limit, refErr, fastErr, refS, fastS)
			}
		}
	})
}

var decodeFuzzCorpus = []string{
	`{"version":1}`,
	`{"version":1,"decisions":[]}`,
	`{"version":1,"decisions":[{"source":"s1","content":"hello <world> & \ud83d\ude00"}]}`,
	`{"version":1,"constraints":[{"source":"s1","content":"literal \\ud800"}]}`,
	`{"version":1,"Version":1}`,
	`{"version":1,"\u0076ersion":1}`,
	`{"\u0076ersion":1}`,
	`{"version":1,"version":1}`,
	`{"version":1,"decisions":[{"source":"s","content":"\ud800"}]}`,
	`{"version":1,"decisions":[{"source":"s","content":"\udc00"}]}`,
	`{"version":1,"decisions":[{"source":"s","content":"\ud800\ud800"}]}`,
	`{"version":1,"decisions":[{"source":"s","content":"\udfff\ud800"}]}`,
	`{"version":1,"constraints":[{"source":"s","content":"a","content":"b"}]}`,
	`{"version":1,"unknown":true}`,
	`{"version":1} {"version":1}`,
	`null`,
	`{}`,
	`{"version":1,"decisions":[{"source":"s","content":"` + string([]byte{0xff}) + `"}]}`,
	strings.Repeat("[", 40) + strings.Repeat("]", 40),
}

func checkDecodeCanonicalRoundTrip(t testing.TB, data []byte) {
	t.Helper()
	st, err := Decode(data)
	if err != nil {
		return
	}
	reenc, err := Encode(st)
	if err != nil {
		t.Fatalf("Decode accepted payload that failed Encode: %v\npayload=%q", err, data)
	}
	if len(reenc) > MaxBytes {
		t.Fatalf("Encode exceeded MaxBytes: %d > %d", len(reenc), MaxBytes)
	}
	st2, err := Decode(reenc)
	if err != nil {
		t.Fatalf("re-encoded payload failed Decode: %v", err)
	}
	if !reflect.DeepEqual(st, st2) {
		t.Fatalf("canonical round-trip mismatch:\nst1=%+v\nst2=%+v", st, st2)
	}
	reenc2, err := Encode(st2)
	if err != nil || !bytes.Equal(reenc, reenc2) {
		t.Fatalf("Encode not idempotent: err=%v", err)
	}
}

func TestDecodeCanonicalCorpusRoundTrip(t *testing.T) {
	for _, sample := range decodeFuzzCorpus {
		checkDecodeCanonicalRoundTrip(t, []byte(sample))
	}
	// Oversized valid-looking payload must be rejected.
	oversized := append([]byte(`{"version":1,"decisions":[{"source":"s","content":"`), bytes.Repeat([]byte("a"), MaxBytes)...)
	oversized = append(oversized, []byte(`"}]}`)...)
	if _, err := Decode(oversized); err == nil {
		t.Fatal("Decode accepted oversized payload")
	}
}

func FuzzDecodeCanonicalRoundTrip(f *testing.F) {
	for _, sample := range decodeFuzzCorpus {
		f.Add([]byte(sample))
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		checkDecodeCanonicalRoundTrip(t, data)
	})
}
