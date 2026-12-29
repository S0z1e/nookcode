// Package checkpoint preserves source facts independently of model summaries.
// A checkpoint describes history; it never grants approval or certifies the
// current workspace. Callers must still consult live policy and verification.
package checkpoint

import (
	"encoding/hex"
	"fmt"
	"math"
	"slices"
	"time"
	"unicode/utf8"

	"nook/internal/textutil"
	"nook/internal/verification"
)

const (
	Version                     = 1
	MaxBytes                    = 256 << 10
	MaxEntries                  = 2048
	MaxTextBytes                = 64 << 10
	MaxConstraintBytes          = 64 << 10
	MaxConstraintEntries        = 128
	MaxMemberToolBytes          = 64
	MaxMemberCommandBytes       = 128
	MaxMemberPreviewBytes       = 256
	AggregateFailureFingerprint = "checkpoint:aggregated_unresolved_failures"
)

// Text retains an exact source statement. Source is a stable transcript record
// identity, not a model-generated paraphrase.
type Text struct {
	Source  string `json:"source"`
	Content string `json:"content"`
}

func (t Text) visitStrings(fn func(string) error) error {
	if err := fn(t.Source); err != nil {
		return err
	}
	return fn(t.Content)
}

// Excerpt keeps both ends of a large observation and its full-content digest.
// Bytes is the original byte count; omitted middle text is never implied present.
type Excerpt struct {
	Head   string `json:"head"`
	Tail   string `json:"tail,omitempty"`
	SHA256 string `json:"sha256"`
	Bytes  int    `json:"bytes"`
}

func Observe(text string, limit int) (Excerpt, error) {
	if !utf8.ValidString(text) || limit < 8 || limit > MaxTextBytes {
		return Excerpt{}, fmt.Errorf("invalid checkpoint observation or limit")
	}
	sum := hashStringSHA256(text)
	out := Excerpt{SHA256: hex.EncodeToString(sum[:]), Bytes: len(text)}
	if len(text) <= limit {
		out.Head = text
		return out, nil
	}
	head, tail := limit/2, len(text)-(limit-limit/2)
	for head > 0 && !utf8.RuneStart(text[head]) {
		head--
	}
	for tail < len(text) && !utf8.RuneStart(text[tail]) {
		tail++
	}
	out.Head, out.Tail = text[:head], text[tail:]
	return out, nil
}

type FailureMember struct {
	Fingerprint string `json:"fingerprint"`
	Interrupted bool   `json:"interrupted,omitempty"`
	Count       int    `json:"count,omitempty"`
	Seq         int64  `json:"seq,omitempty"`
	Tool        string `json:"tool,omitempty"`
	Command     string `json:"command,omitempty"`
	Preview     string `json:"preview,omitempty"`
}

func (m FailureMember) occurrences() int {
	if m.Count > 1 {
		return m.Count
	}
	return 1
}

func (m FailureMember) textBytes() int {
	return len(m.Fingerprint) + len(m.Tool) + len(m.Command) + len(m.Preview)
}

func (m FailureMember) visitStrings(fn func(string) error) error {
	for _, s := range [4]string{m.Fingerprint, m.Tool, m.Command, m.Preview} {
		if err := fn(s); err != nil {
			return err
		}
	}
	return nil
}

type Failure struct {
	Fingerprint        string          `json:"fingerprint"`
	Source             string          `json:"source"`
	Tool               string          `json:"tool"`
	Command            string          `json:"command,omitempty"`
	Cwd                string          `json:"cwd,omitempty"`
	Output             Excerpt         `json:"output"`
	Interrupted        bool            `json:"interrupted,omitempty"`
	Seq                int64           `json:"seq,omitempty"`
	Aggregate          bool            `json:"aggregate,omitempty"`
	ExcerptFingerprint string          `json:"excerpt_fingerprint,omitempty"`
	Count              int             `json:"count,omitempty"`
	ConfirmedCount     int             `json:"confirmed_count,omitempty"`
	InterruptedCount   int             `json:"interrupted_count,omitempty"`
	Members            []FailureMember `json:"members,omitempty"`
}

func (f Failure) occurrences() int {
	if f.Count > 1 {
		return f.Count
	}
	return 1
}

func (f Failure) headerTextBytes() int {
	n := len(f.Fingerprint) + len(f.Source) + len(f.Tool) + len(f.Command) + len(f.Cwd) + len(f.Output.Head) + len(f.Output.Tail) + len(f.Output.SHA256)
	if f.Aggregate && f.ExcerptFingerprint != "" {
		n += len(f.ExcerptFingerprint)
	}
	return n
}

func (f Failure) visitStrings(fn func(string) error) error {
	if f.Aggregate {
		for _, m := range f.Members {
			if err := m.visitStrings(fn); err != nil {
				return err
			}
		}
		if f.ExcerptFingerprint != "" {
			if err := fn(f.ExcerptFingerprint); err != nil {
				return err
			}
		}
	}
	for _, s := range [8]string{f.Fingerprint, f.Source, f.Tool, f.Command, f.Cwd, f.Output.Head, f.Output.Tail, f.Output.SHA256} {
		if err := fn(s); err != nil {
			return err
		}
	}
	return nil
}

// recomputeAggregateCounts derives agg's Count, ConfirmedCount, and
// InterruptedCount from its remaining Members using saturating arithmetic so
// member removal after Count saturation can never mismatch validateFailureRecord.
func recomputeAggregateCounts(agg *Failure) {
	var total, confirmed, interrupted int
	for _, m := range agg.Members {
		total = saturatingAddInt(total, m.occurrences())
		if m.Interrupted {
			interrupted = saturatingAddInt(interrupted, 1)
		} else {
			confirmed = saturatingAddInt(confirmed, 1)
		}
	}
	agg.Count, agg.ConfirmedCount, agg.InterruptedCount = total, confirmed, interrupted
}

// detachAggregateMembers removes all members matching match from agg,
// recomputing counts and refreshing the excerpt supplier when needed.
func detachAggregateMembers(agg *Failure, match func(FailureMember) bool) ([]FailureMember, bool) {
	var removed []FailureMember
	excerptRemoved := false
	for _, m := range agg.Members {
		if match(m) {
			removed = append(removed, m)
			if agg.ExcerptFingerprint == m.Fingerprint {
				excerptRemoved = true
			}
		}
	}
	if len(removed) == 0 {
		return nil, true
	}
	kept := make([]FailureMember, 0, len(agg.Members)-len(removed))
	for _, m := range agg.Members {
		if !match(m) {
			kept = append(kept, m)
		}
	}
	agg.Members = kept
	if len(agg.Members) == 0 {
		agg.Count, agg.ConfirmedCount, agg.InterruptedCount = 0, 0, 0
		return removed, false
	}
	recomputeAggregateCounts(agg)
	if excerptRemoved {
		refreshAggregateExcerpt(agg)
	}
	return removed, true
}

func refreshAggregateExcerpt(agg *Failure) {
	if len(agg.Members) == 0 {
		return
	}
	latest := agg.Members[len(agg.Members)-1]
	for _, m := range agg.Members {
		if m.Seq >= latest.Seq {
			latest = m
		}
	}
	agg.ExcerptFingerprint = latest.Fingerprint
	agg.Seq = latest.Seq
	if latest.Tool != "" {
		agg.Tool = latest.Tool
	} else {
		agg.Tool = "unknown"
	}
	agg.Command = latest.Command
	agg.Cwd = ""
	const aggPrefix = "checkpoint:aggregate:"
	agg.Source = aggPrefix + textutil.Prefix(latest.Fingerprint, MaxTextBytes-len(aggPrefix))
	if ex, err := Observe(latest.Preview, MaxTextBytes); err == nil {
		agg.Output = ex
	}
}

func nextFailureSeq(cur int64) int64 {
	if cur >= math.MaxInt64 {
		return math.MaxInt64
	}
	return cur + 1
}

func ensureFailureSeqs(failures []Failure) int64 {
	var nextSeq int64
	for _, f := range failures {
		if f.Seq > nextSeq {
			nextSeq = f.Seq
		}
	}
	for i := range failures {
		if !failures[i].Aggregate && failures[i].Seq == 0 {
			nextSeq = nextFailureSeq(nextSeq)
			failures[i].Seq = nextSeq
		}
	}
	return nextSeq
}

type PendingCall struct {
	ID              string `json:"id"`
	Tool            string `json:"tool"`
	ArgumentsSHA256 string `json:"arguments_sha256"`
}

func (p PendingCall) visitStrings(fn func(string) error) error {
	for _, s := range [3]string{p.ID, p.Tool, p.ArgumentsSHA256} {
		if err := fn(s); err != nil {
			return err
		}
	}
	return nil
}

type JobStatus string

const (
	Running JobStatus = "running"
	Done    JobStatus = "done"
	Unknown JobStatus = "unknown"
)

// ID plus Started identifies a job incarnation, including registries that reuse
// display IDs after restart. Running is only an observation at checkpoint time.
type Job struct {
	ID              string    `json:"id"`
	Started         time.Time `json:"started"`
	Deadline        time.Time `json:"deadline,omitempty"`
	Unlimited       bool      `json:"unlimited,omitempty"`
	InvocationID    string    `json:"invocation_id,omitempty"`
	Command         string    `json:"command"`
	Cwd             string    `json:"cwd,omitempty"`
	OutputFile      string    `json:"output_file,omitempty"`
	OutputID        string    `json:"output_id,omitempty"`
	OutputReceipt   string    `json:"output_receipt,omitempty"`
	PID             int       `json:"pid,omitempty"`
	PGID            int       `json:"pgid,omitempty"`
	ProcessStarted  string    `json:"process_started,omitempty"`
	Status          JobStatus `json:"status"`
	ExitCode        *int      `json:"exit_code,omitempty"`
	Error           string    `json:"error,omitempty"`
	Delivered       bool      `json:"delivered,omitempty"`
	AdoptionNoticed bool      `json:"adoption_noticed,omitempty"`
	UnknownNoticed  bool      `json:"unknown_noticed,omitempty"`
}

func (j Job) visitStrings(fn func(string) error) error {
	for _, s := range [9]string{j.ID, j.InvocationID, j.Command, j.Cwd, j.OutputFile, j.OutputID, j.OutputReceipt, j.ProcessStarted, j.Error} {
		if err := fn(s); err != nil {
			return err
		}
	}
	return nil
}

// Artifact is a reference, never file contents or proof that a mutable path
// still exists. SHA256, when present, identifies immutable captured bytes.
type Artifact struct {
	Kind      string `json:"kind"` // image, video, tool_output, transcript, workspace_path
	Path      string `json:"path"`
	Source    string `json:"source"`
	SHA256    string `json:"sha256,omitempty"`
	MediaType string `json:"media_type,omitempty"`
}

func (a Artifact) visitStrings(fn func(string) error) error {
	for _, s := range [5]string{a.Kind, a.Path, a.Source, a.SHA256, a.MediaType} {
		if err := fn(s); err != nil {
			return err
		}
	}
	return nil
}

func visitVerificationStrings(e verification.Evidence, fn func(string) error) error {
	for _, s := range [7]string{e.Check, e.Command, e.Cwd, e.Version, e.Error, e.InvocationID, e.ToolCallID} {
		if err := fn(s); err != nil {
			return err
		}
	}
	return nil
}

type State struct {
	Version      int                     `json:"version"`
	ActiveTask   *Text                   `json:"active_task,omitempty"`
	Constraints  []Text                  `json:"constraints,omitempty"`
	Decisions    []Text                  `json:"decisions,omitempty"`
	Verification []verification.Evidence `json:"verification,omitempty"`
	Failures     []Failure               `json:"failures,omitempty"`
	Pending      []PendingCall           `json:"pending,omitempty"`
	Jobs         []Job                   `json:"jobs,omitempty"`
	Artifacts    []Artifact              `json:"artifacts,omitempty"`
	Evictions    *EvictionStats          `json:"evictions,omitempty"`
}

// Delta contains facts in observation order, not model proposals.
type Delta struct {
	ActiveTask       *Text
	Constraints      []Text
	Decisions        []Text
	Verification     []verification.Evidence
	Failures         []Failure
	ResolvedFailures []string
	Pending          []PendingCall
	ResolvedCalls    []string
	Jobs             []Job
	RefreshJobs      bool
	Artifacts        []Artifact
}

// EvictionStats reports how many records of each class were evicted or
// compacted to keep a checkpoint within bounds.
type EvictionStats struct {
	Constraints         int `json:"constraints,omitempty"`
	Artifacts           int `json:"artifacts,omitempty"`
	Jobs                int `json:"jobs,omitempty"`
	Decisions           int `json:"decisions,omitempty"`
	InterruptedFailures int `json:"interrupted_failures,omitempty"`
	Failures            int `json:"failures,omitempty"`
}

func (e EvictionStats) counts() [6]int {
	return [6]int{e.Constraints, e.Artifacts, e.Jobs, e.Decisions, e.InterruptedFailures, e.Failures}
}

func (e EvictionStats) Total() int {
	sum := 0
	for _, v := range e.counts() {
		if v > 0 {
			sum = saturatingAddInt(sum, v)
		}
	}
	return sum
}

func (e *EvictionStats) Add(other EvictionStats) {
	e.Constraints = saturatingAddNonNeg(e.Constraints, other.Constraints)
	e.Artifacts = saturatingAddNonNeg(e.Artifacts, other.Artifacts)
	e.Jobs = saturatingAddNonNeg(e.Jobs, other.Jobs)
	e.Decisions = saturatingAddNonNeg(e.Decisions, other.Decisions)
	e.InterruptedFailures = saturatingAddNonNeg(e.InterruptedFailures, other.InterruptedFailures)
	e.Failures = saturatingAddNonNeg(e.Failures, other.Failures)
}

func (e EvictionStats) String() string {
	return fmt.Sprintf("constraints=%d artifacts=%d jobs=%d decisions=%d interrupted_failures=%d failures=%d",
		e.Constraints, e.Artifacts, e.Jobs, e.Decisions, e.InterruptedFailures, e.Failures)
}

func saturatingAddInt(a, b int) int {
	if b < 0 {
		if a < math.MinInt-b {
			return math.MinInt
		}
		return a + b
	}
	if a > math.MaxInt-b {
		return math.MaxInt
	}
	return a + b
}

func saturatingAddNonNeg(a, delta int) int {
	if delta <= 0 {
		return a
	}
	if a > math.MaxInt-delta {
		return math.MaxInt
	}
	return a + delta
}

func clonePtr[T any](p *T) *T {
	if p == nil {
		return nil
	}
	cp := *p
	return &cp
}

// Clone returns a detached deep copy of s.
func Clone(s State) State {
	out := s
	out.ActiveTask = clonePtr(s.ActiveTask)
	out.Constraints = slices.Clone(s.Constraints)
	out.Decisions = slices.Clone(s.Decisions)
	out.Verification = slices.Clone(s.Verification)
	for i := range out.Verification {
		out.Verification[i].ExitCode = clonePtr(out.Verification[i].ExitCode)
	}
	out.Failures = slices.Clone(s.Failures)
	for i := range out.Failures {
		out.Failures[i].Members = slices.Clone(out.Failures[i].Members)
	}
	out.Pending = slices.Clone(s.Pending)
	out.Jobs = slices.Clone(s.Jobs)
	for i := range out.Jobs {
		out.Jobs[i].ExitCode = clonePtr(out.Jobs[i].ExitCode)
	}
	out.Artifacts = slices.Clone(s.Artifacts)
	out.Evictions = clonePtr(s.Evictions)
	return out
}
