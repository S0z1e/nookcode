package checkpoint

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"hash"
	"math"
	"slices"
	"strings"
	"sync"
	"unicode/utf8"

	"nook/internal/verification"
)

type jobIDKey struct {
	id   string
	sec  int64
	nsec int32
}

func jobKey(j Job) jobIDKey {
	return jobIDKey{id: j.ID, sec: j.Started.Unix(), nsec: int32(j.Started.Nanosecond())}
}

type sha256Scratch struct {
	h   hash.Hash
	buf [4096]byte
	sum [sha256.Size]byte
}

var sha256Pool = sync.Pool{
	New: func() any { return &sha256Scratch{h: sha256.New()} },
}

func hashStringSHA256(s string) [sha256.Size]byte {
	sc := sha256Pool.Get().(*sha256Scratch)
	sc.h.Reset()
	for len(s) > 0 {
		n := copy(sc.buf[:], s)
		_, _ = sc.h.Write(sc.buf[:n])
		s = s[n:]
	}
	sc.h.Sum(sc.sum[:0])
	sum := sc.sum
	sha256Pool.Put(sc)
	return sum
}

type pooledSet[K comparable] struct {
	m map[K]struct{}
}

type setPool[K comparable] struct {
	pool sync.Pool
}

func (p *setPool[K]) get(hint int) *pooledSet[K] {
	if v := p.pool.Get(); v != nil {
		return v.(*pooledSet[K])
	}
	return &pooledSet[K]{m: make(map[K]struct{}, hint)}
}

func (p *setPool[K]) put(ps *pooledSet[K]) {
	if len(ps.m) <= MaxEntries {
		clear(ps.m)
		p.pool.Put(ps)
	}
}

var (
	strSetPool      setPool[string]
	jobSetPool      setPool[jobIDKey]
	artifactSetPool setPool[Artifact]
)

func digest(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') {
			return false
		}
	}
	return true
}

func hexDigestEqual(sum [sha256.Size]byte, want string) bool {
	if len(want) != 64 {
		return false
	}
	var buf [64]byte
	hex.Encode(buf[:], sum[:])
	for i := 0; i < 64; i++ {
		if buf[i] != want[i] {
			return false
		}
	}
	return true
}

func checkTextField(field string) error {
	if len(field) > MaxTextBytes || !utf8.ValidString(field) {
		return fmt.Errorf("invalid or oversized checkpoint text")
	}
	return nil
}

func validateAll[T any](items []T, check func(T) error) error {
	for _, item := range items {
		if err := check(item); err != nil {
			return err
		}
	}
	return nil
}

func validateUnique[T any, K comparable](items []T, kind string, pool *setPool[K], check func(T) error, key func(T) K) error {
	if len(items) == 0 {
		return nil
	}
	seen := pool.get(len(items))
	defer pool.put(seen)
	for _, item := range items {
		if err := check(item); err != nil {
			return err
		}
		k := key(item)
		if _, ok := seen.m[k]; ok {
			return fmt.Errorf("duplicate checkpoint %s key", kind)
		}
		seen.m[k] = struct{}{}
	}
	return nil
}

func validateResolutionKey(key string) error {
	if key == "" || len(key) > MaxTextBytes || !utf8.ValidString(key) {
		return fmt.Errorf("invalid checkpoint resolution key")
	}
	return nil
}

// Check incoming facts before upsert/removal can hide an invalid record behind
// a later observation. The limit covers all inputs, including resolutions.
func (d Delta) validate(enforceEntryLimit bool) error {
	entries := len(d.Constraints) + len(d.Decisions) + len(d.Verification) + len(d.Failures) +
		len(d.Pending) + len(d.Jobs) + len(d.Artifacts) + len(d.ResolvedCalls) + len(d.ResolvedFailures)
	if d.ActiveTask != nil {
		entries++
	}
	if enforceEntryLimit && entries > MaxEntries {
		return fmt.Errorf("checkpoint delta exceeds %d entries", MaxEntries)
	}
	if d.ActiveTask != nil {
		if err := validateTextRecord(*d.ActiveTask); err != nil {
			return err
		}
	}
	if err := validateAll(d.Constraints, validateTextRecord); err != nil {
		return err
	}
	if err := validateAll(d.Decisions, validateTextRecord); err != nil {
		return err
	}
	if err := validateAll(d.Verification, validateVerificationRecord); err != nil {
		return err
	}
	if err := validateAll(d.Failures, func(record Failure) error {
		if record.Aggregate {
			return fmt.Errorf("checkpoint delta cannot directly inject aggregate failure")
		}
		return validateFailureRecord(record, nil)
	}); err != nil {
		return err
	}
	if err := validateAll(d.Pending, validatePendingRecord); err != nil {
		return err
	}
	if err := validateAll(d.Jobs, validateJobRecord); err != nil {
		return err
	}
	if err := validateAll(d.Artifacts, validateArtifactRecord); err != nil {
		return err
	}
	if err := validateAll(d.ResolvedCalls, validateResolutionKey); err != nil {
		return err
	}
	return validateAll(d.ResolvedFailures, validateResolutionKey)
}

func validateTextRecord(item Text) error {
	if item.Source == "" || strings.TrimSpace(item.Content) == "" {
		return fmt.Errorf("checkpoint text requires source and content")
	}
	return item.visitStrings(checkTextField)
}

func validateVerificationRecord(e verification.Evidence) error {
	if e.Check == "" || e.Command == "" || e.Cwd == "" || e.Started.IsZero() || e.Finished.Before(e.Started) || (e.ExitCode == nil && e.Error == "") {
		return fmt.Errorf("invalid historical verification evidence")
	}
	return visitVerificationStrings(e, checkTextField)
}

func validateFailureRecord(f Failure, unique func(key string) error) error {
	if f.Fingerprint == "" || f.Source == "" || f.Tool == "" || !digest(f.Output.SHA256) || f.Output.Bytes < len(f.Output.Head)+len(f.Output.Tail) {
		return fmt.Errorf("invalid checkpoint failure observation")
	}
	if f.Seq < 0 || f.Count < 0 || f.ConfirmedCount < 0 || f.InterruptedCount < 0 {
		return fmt.Errorf("invalid checkpoint failure counts")
	}
	if f.Aggregate {
		if f.Fingerprint != AggregateFailureFingerprint || f.Interrupted ||
			f.ConfirmedCount > math.MaxInt-f.InterruptedCount ||
			f.ConfirmedCount+f.InterruptedCount == 0 || f.Count < f.ConfirmedCount+f.InterruptedCount {
			return fmt.Errorf("invalid checkpoint aggregate failure")
		}
		var memberConfirmed, memberInterrupted, memberOccurrences int
		for _, m := range f.Members {
			if m.Fingerprint == "" || m.Fingerprint == AggregateFailureFingerprint || m.Count < 0 || m.Seq < 0 {
				return fmt.Errorf("invalid checkpoint aggregate member")
			}
			if unique != nil {
				if err := unique(m.Fingerprint); err != nil {
					return err
				}
			}
			if m.Interrupted {
				memberInterrupted++
			} else {
				memberConfirmed++
			}
			memberOccurrences = saturatingAddInt(memberOccurrences, m.occurrences())
		}
		if memberConfirmed != f.ConfirmedCount || memberInterrupted != f.InterruptedCount || memberOccurrences != f.Count {
			return fmt.Errorf("checkpoint aggregate counts do not match members")
		}
		if f.ExcerptFingerprint != "" && !slices.ContainsFunc(f.Members, func(m FailureMember) bool { return m.Fingerprint == f.ExcerptFingerprint }) {
			return fmt.Errorf("checkpoint aggregate excerpt fingerprint is not an unresolved member")
		}
	} else {
		if f.Fingerprint == AggregateFailureFingerprint {
			return fmt.Errorf("reserved checkpoint aggregate failure fingerprint")
		}
		if f.ExcerptFingerprint != "" || f.ConfirmedCount != 0 || f.InterruptedCount != 0 || len(f.Members) != 0 {
			return fmt.Errorf("non-aggregate checkpoint failure carries aggregate counts")
		}
	}
	if (f.Output.Tail == "" && f.Output.Bytes != len(f.Output.Head)) || (f.Output.Tail != "" && f.Output.Bytes <= len(f.Output.Head)+len(f.Output.Tail)) {
		return fmt.Errorf("inconsistent checkpoint excerpt bounds")
	}
	if f.Output.Tail == "" {
		if !hexDigestEqual(hashStringSHA256(f.Output.Head), f.Output.SHA256) {
			return fmt.Errorf("checkpoint excerpt digest mismatch")
		}
	}
	if err := f.visitStrings(checkTextField); err != nil {
		return err
	}
	if unique != nil {
		return unique(f.Fingerprint)
	}
	return nil
}

func validatePendingRecord(p PendingCall) error {
	if p.ID == "" || p.Tool == "" || !digest(p.ArgumentsSHA256) {
		return fmt.Errorf("invalid pending checkpoint call")
	}
	return p.visitStrings(checkTextField)
}

func validateJobRecord(j Job) error {
	if j.ID == "" || j.Started.IsZero() || j.Command == "" {
		return fmt.Errorf("checkpoint job requires identity and command")
	}
	if j.PID < 0 || j.PGID < 0 {
		return fmt.Errorf("checkpoint job process identity must be non-negative")
	}
	if !j.Deadline.IsZero() && j.Unlimited {
		return fmt.Errorf("checkpoint job cannot set both deadline and unlimited")
	}
	switch j.Status {
	case Running, Unknown:
		if j.ExitCode != nil || j.Error != "" || j.Delivered || j.OutputReceipt != "" {
			return fmt.Errorf("unfinished checkpoint job claims a delivered result")
		}
	case Done:
		if j.ExitCode == nil && j.Error == "" {
			return fmt.Errorf("finished checkpoint job has no result")
		}
		if !j.Delivered && j.OutputReceipt != "" {
			return fmt.Errorf("undelivered checkpoint job claims an output receipt")
		}
	default:
		return fmt.Errorf("unknown checkpoint job status")
	}
	return j.visitStrings(checkTextField)
}

func validateArtifactRecord(a Artifact) error {
	switch a.Kind {
	case "image", "video", "tool_output", "transcript", "workspace_path":
	default:
		return fmt.Errorf("unknown checkpoint artifact kind")
	}
	if a.Path == "" || a.Source == "" || (a.SHA256 != "" && !digest(a.SHA256)) {
		return fmt.Errorf("invalid checkpoint artifact reference")
	}
	return a.visitStrings(checkTextField)
}

func (s State) entryCount() int {
	return len(s.Constraints) + len(s.Decisions) + len(s.Verification) + len(s.Failures) + len(s.Pending) + len(s.Jobs) + len(s.Artifacts)
}

func (s State) visitAllStrings(fn func(string) error) error {
	for _, item := range s.Constraints {
		if err := item.visitStrings(fn); err != nil {
			return err
		}
	}
	for _, item := range s.Decisions {
		if err := item.visitStrings(fn); err != nil {
			return err
		}
	}
	for _, e := range s.Verification {
		if err := visitVerificationStrings(e, fn); err != nil {
			return err
		}
	}
	for _, f := range s.Failures {
		if err := f.visitStrings(fn); err != nil {
			return err
		}
	}
	for _, p := range s.Pending {
		if err := p.visitStrings(fn); err != nil {
			return err
		}
	}
	for _, j := range s.Jobs {
		if err := j.visitStrings(fn); err != nil {
			return err
		}
	}
	for _, a := range s.Artifacts {
		if err := a.visitStrings(fn); err != nil {
			return err
		}
	}
	return nil
}

func (s State) validateLimits() error {
	return s.validateLimitsFor(MaxBytes)
}

func (s State) validateLimitsFor(maxBytes int) error {
	if s.entryCount() > MaxEntries {
		return fmt.Errorf("checkpoint exceeds %d entries", MaxEntries)
	}
	limit := min(MaxBytes, maxBytes)
	total := 0
	return s.visitAllStrings(func(field string) error {
		total += len(field)
		if total > limit {
			return fmt.Errorf("checkpoint exceeds %d text bytes", limit)
		}
		return nil
	})
}

func (s State) validateStructure() error {
	if s.Version != Version {
		return fmt.Errorf("unsupported checkpoint version %d", s.Version)
	}
	if len(s.Constraints)+len(s.Decisions) > 0 {
		sources := strSetPool.get(len(s.Constraints) + len(s.Decisions))
		for _, list := range [2][]Text{s.Constraints, s.Decisions} {
			for _, item := range list {
				if err := validateTextRecord(item); err != nil {
					strSetPool.put(sources)
					return err
				}
				if _, ok := sources.m[item.Source]; ok {
					strSetPool.put(sources)
					return fmt.Errorf("duplicate checkpoint text source")
				}
				sources.m[item.Source] = struct{}{}
			}
		}
		strSetPool.put(sources)
	}
	if s.ActiveTask != nil && !slices.Contains(s.Constraints, *s.ActiveTask) {
		return fmt.Errorf("active task is not a preserved instruction source")
	}
	if err := validateUnique(s.Verification, "verification", &strSetPool, validateVerificationRecord, func(e verification.Evidence) string { return e.Check }); err != nil {
		return err
	}
	if len(s.Failures) > 0 {
		seen := strSetPool.get(len(s.Failures))
		uniqueFailure := func(key string) error {
			if _, ok := seen.m[key]; ok {
				return fmt.Errorf("duplicate checkpoint failure key")
			}
			seen.m[key] = struct{}{}
			return nil
		}
		for _, f := range s.Failures {
			if err := validateFailureRecord(f, uniqueFailure); err != nil {
				strSetPool.put(seen)
				return err
			}
		}
		strSetPool.put(seen)
	}
	if err := validateUnique(s.Pending, "pending", &strSetPool, validatePendingRecord, func(p PendingCall) string { return p.ID }); err != nil {
		return err
	}
	if err := validateUnique(s.Jobs, "job", &jobSetPool, validateJobRecord, jobKey); err != nil {
		return err
	}
	if err := validateUnique(s.Artifacts, "artifact", &artifactSetPool, validateArtifactRecord, func(a Artifact) Artifact { return a }); err != nil {
		return err
	}
	if s.Evictions != nil {
		for _, c := range s.Evictions.counts() {
			if c < 0 {
				return fmt.Errorf("invalid checkpoint eviction counts")
			}
		}
		if s.Evictions.Total() == 0 {
			return fmt.Errorf("invalid checkpoint eviction counts")
		}
	}
	return nil
}

func (s State) validate() error {
	if err := s.validateStructure(); err != nil {
		return err
	}
	return s.validateLimits()
}
