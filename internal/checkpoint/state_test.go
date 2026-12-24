package checkpoint

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"nook/internal/verification"
)

func testEvidence(code int, note string) verification.Evidence {
	return verification.Evidence{Check: "tests", Command: "go test ./...", Cwd: "/workspace", Version: "version", ExitCode: &code,
		Started: time.Unix(10, 0).UTC(), Finished: time.Unix(11, 0).UTC(), Error: note}
}

func observe(t *testing.T, text string, limit int) Excerpt {
	t.Helper()
	out, err := Observe(text, limit)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func roundTrip(t *testing.T, s State) State {
	t.Helper()
	b, err := Encode(s)
	if err != nil {
		t.Fatal(err)
	}
	out, err := Decode(b)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func TestRepeatedCheckpointsRetainInstructionsAndLatestEvidence(t *testing.T) {
	first := Text{Source: "task:1", Content: "Keep the public API. Finish the tests before reporting completion."}
	decision := Text{Source: "assistant:2", Content: "The storage format remains version one; the migration is still pending."}
	failure := Failure{Fingerprint: "test-cmd", Source: "tool:3", Tool: "bash", Command: "go test ./...", Cwd: "/workspace",
		Output: observe(t, "compile failed\n"+strings.Repeat("detail\n", 1000)+"TAIL: missing symbol", 512)}
	job := Job{ID: "job1", Started: time.Unix(12, 0).UTC(), Command: "watch tests", Status: Running, OutputFile: "/output/job1"}
	artifact := Artifact{Kind: "image", Path: "screen.png", SHA256: strings.Repeat("a", 64), Source: "task:1", MediaType: "image/png"}
	s, err := Merge(State{}, Delta{ActiveTask: &first, Decisions: []Text{decision}, Failures: []Failure{failure}, Verification: []verification.Evidence{testEvidence(0, "")}, Jobs: []Job{job}, Artifacts: []Artifact{artifact}})
	if err != nil {
		t.Fatal(err)
	}
	s = roundTrip(t, s)
	second := Text{Source: "task:4", Content: "Continue, and keep the CLI compatible too."}
	newerFailure := testEvidence(1, "latest attempt failed")
	s, err = Merge(s, Delta{ActiveTask: &second, Verification: []verification.Evidence{newerFailure}, RefreshJobs: true})
	if err != nil {
		t.Fatal(err)
	}
	s = roundTrip(t, s)
	for range 4 {
		s, err = Merge(s, Delta{})
		if err != nil {
			t.Fatal(err)
		}
		s = roundTrip(t, s)
	}
	if s.ActiveTask == nil || *s.ActiveTask != second || !reflect.DeepEqual(s.Constraints, []Text{first, second}) || !reflect.DeepEqual(s.Decisions, []Text{decision}) {
		t.Fatalf("source instructions or pending decision lost: %+v", s)
	}
	if len(s.Verification) != 1 || *s.Verification[0].ExitCode != 1 || s.Verification[0].Error != newerFailure.Error || len(s.Failures) != 1 || !strings.HasSuffix(s.Failures[0].Output.Tail, "missing symbol") {
		t.Fatalf("latest failed test evidence lost: %+v", s)
	}
	if s.Jobs[0].Status != Unknown || s.Jobs[0].OutputFile != job.OutputFile || !reflect.DeepEqual(s.Artifacts, []Artifact{artifact}) {
		t.Fatalf("restored job/artifact identity lost: %+v", s)
	}
	// An unrelated success does not clear failures. The caller must name the
	// exact observed successful rerun; verification still retains its failure.
	s, err = Merge(s, Delta{ResolvedFailures: []string{"other-command"}})
	if err != nil || len(s.Failures) != 1 {
		t.Fatalf("unrelated resolution: %+v %v", s.Failures, err)
	}
	s, err = Merge(s, Delta{ResolvedFailures: []string{failure.Fingerprint}})
	if err != nil || len(s.Failures) != 0 || *s.Verification[0].ExitCode != 1 {
		t.Fatalf("exact resolution changed verification: %+v %v", s, err)
	}
}

func TestMergeOwnsInputsAndRejectsChangedSources(t *testing.T) {
	task := Text{Source: "task", Content: "keep all constraints"}
	evidence := testEvidence(1, "failed")
	s, err := Merge(State{}, Delta{ActiveTask: &task, Verification: []verification.Evidence{evidence}})
	if err != nil {
		t.Fatal(err)
	}
	task.Content = "mutated"
	*evidence.ExitCode = 0
	if s.ActiveTask.Content != "keep all constraints" || *s.Verification[0].ExitCode != 1 {
		t.Fatal("incoming pointer was retained")
	}
	before, _ := Encode(s)
	if _, err := Merge(s, Delta{Constraints: []Text{{Source: "task", Content: "different"}}}); err == nil {
		t.Fatal("changed source accepted")
	}
	after, _ := Encode(s)
	if string(before) != string(after) {
		t.Fatal("failed merge changed previous state")
	}
	out, err := Merge(s, Delta{})
	if err != nil {
		t.Fatal(err)
	}
	out.ActiveTask.Content = "changed output"
	*out.Verification[0].ExitCode = 0
	if s.ActiveTask.Content != "keep all constraints" || *s.Verification[0].ExitCode != 1 {
		t.Fatal("output aliases previous state")
	}
}

func TestJobIncarnationsAndPendingResults(t *testing.T) {
	args := sha256.Sum256([]byte(`{"path":"source"}`))
	call := PendingCall{ID: "invocation-a", Tool: "read", ArgumentsSHA256: hex.EncodeToString(args[:])}
	old := Job{ID: "same-display-id", Started: time.Unix(20, 0).UTC(), Command: "old-command", Status: Running}
	s, err := Merge(State{}, Delta{Pending: []PendingCall{call}, Jobs: []Job{old}})
	if err != nil {
		t.Fatal(err)
	}
	changed := call
	changed.Tool = "write"
	if _, err := Merge(s, Delta{Pending: []PendingCall{changed}}); err == nil {
		t.Fatal("pending call identity was silently rewritten")
	}
	current := Job{ID: old.ID, Started: time.Unix(30, 0).UTC(), Command: "new-command", Status: Running}
	s, err = Merge(s, Delta{Jobs: []Job{current}, RefreshJobs: true, ResolvedCalls: []string{call.ID}})
	if err != nil || len(s.Jobs) != 2 || s.Jobs[0].Status != Unknown || s.Jobs[1].Status != Running || len(s.Pending) != 0 {
		t.Fatalf("incarnations merged or unresolved call retained: %+v %v", s, err)
	}
	code := 2
	current.Status, current.ExitCode, current.Error, current.Delivered = Done, &code, "failed", true
	s, err = Merge(s, Delta{Jobs: []Job{current}, RefreshJobs: true})
	if err != nil || len(s.Jobs) != 2 || s.Jobs[1].Status != Done || !s.Jobs[1].Delivered {
		t.Fatalf("finished result lost: %+v %v", s, err)
	}
}

func TestExcerptKeepsUTF8HeadTailAndDigest(t *testing.T) {
	for _, input := range []string{"", "short", strings.Repeat("中😀", 40) + "尾端錯誤"} {
		e := observe(t, input, 32)
		if !utf8.ValidString(e.Head) || !utf8.ValidString(e.Tail) || len(e.Head)+len(e.Tail) > 32 || e.Bytes != len(input) || !strings.HasPrefix(input, e.Head) || !strings.HasSuffix(input, e.Tail) {
			t.Fatalf("invalid excerpt: %+v", e)
		}
		sum := sha256.Sum256([]byte(input))
		if e.SHA256 != hex.EncodeToString(sum[:]) {
			t.Fatal("full digest lost")
		}
		if _, err := Merge(State{}, Delta{Failures: []Failure{{Fingerprint: "command", Source: "result", Tool: "bash", Output: e}}}); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := Observe(string([]byte{0xff}), 32); err == nil {
		t.Fatal("invalid UTF-8 accepted")
	}
}

func TestCheckpointRejectsInvalidOrOversizedState(t *testing.T) {
	task := Text{Source: "task", Content: "original"}
	s, err := Merge(State{}, Delta{ActiveTask: &task})
	if err != nil {
		t.Fatal(err)
	}
	for name, mutate := range map[string]func(*State){
		"version":          func(s *State) { s.Version++ },
		"active source":    func(s *State) { s.ActiveTask.Source = "missing" },
		"duplicate source": func(s *State) { s.Decisions = append(s.Decisions, *s.ActiveTask) },
		"oversized text":   func(s *State) { s.Decisions = []Text{{Source: "large", Content: strings.Repeat("x", MaxTextBytes+1)}} },
		"invalid text":     func(s *State) { s.Decisions = []Text{{Source: "bad", Content: string([]byte{0xff})}} },
		"job claims result": func(s *State) {
			code := 0
			s.Jobs = []Job{{ID: "job", Started: time.Unix(1, 0), Command: "cmd", Status: Running, ExitCode: &code}}
		},
		"verification lacks result": func(s *State) {
			e := testEvidence(0, "")
			e.ExitCode = nil
			s.Verification = []verification.Evidence{e}
		},
		"corrupt excerpt": func(s *State) {
			e := observe(t, "error", 32)
			e.Head = "other"
			s.Failures = []Failure{{Fingerprint: "f", Source: "s", Tool: "bash", Output: e}}
		},
	} {
		t.Run(name, func(t *testing.T) {
			copy := roundTrip(t, s)
			mutate(&copy)
			if _, err := Encode(copy); err == nil {
				t.Fatal("invalid state accepted")
			}
		})
	}
	// JSON escaping counts against the actual wire bound, too.
	var escaped []Text
	for i := 0; i < 5; i++ {
		escaped = append(escaped, Text{Source: string(rune('a' + i)), Content: strings.Repeat("<", 20000)})
	}
	if _, err := Merge(s, Delta{Decisions: escaped}); err == nil {
		t.Fatal("encoded-size overflow silently accepted")
	}
	many := make([]PendingCall, MaxEntries+1)
	for i := range many {
		many[i] = PendingCall{ID: strings.Repeat("x", i+1), Tool: "read", ArgumentsSHA256: strings.Repeat("a", 64)}
	}
	if _, err := Merge(s, Delta{Pending: many}); err == nil {
		t.Fatal("entry overflow accepted")
	}
	if s.ActiveTask.Content != "original" {
		t.Fatal("overflow changed original state")
	}
}

func TestDecodeRejectsUnsupportedAndMalformedRecords(t *testing.T) {
	for _, input := range []string{`null`, `{}`, `{"version":2}`, `{"version":1,"new_field":1}`, `{"version":1,"version":1}`, `{"version":1,"Version":1}`, `{"version":1,"constraints":[{"source":"s","content":"keep","content":"discard"}]}`, `{"version":1} {"version":1}`, strings.Repeat(" ", MaxBytes+1)} {
		if _, err := Decode([]byte(input)); err == nil {
			t.Fatalf("accepted malformed/unknown checkpoint: %.100s", input)
		}
	}
	if _, err := Decode([]byte("{\"version\":1,\"constraints\":[{\"source\":\"s\",\"content\":\"\xff\"}]}")); err == nil {
		t.Fatal("invalid source bytes silently replaced on decode")
	}
	s, err := Merge(State{}, Delta{})
	if err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Decode(b); err != nil {
		t.Fatal(err)
	}
}

func TestDeltaValidatesEveryEntryBeforeReplacement(t *testing.T) {
	for name, d := range map[string]Delta{
		"superseded oversized evidence": {Verification: []verification.Evidence{testEvidence(1, strings.Repeat("x", MaxTextBytes+1)), testEvidence(0, "")}},
		"invalid resolution":            {ResolvedCalls: []string{string([]byte{0xff})}},
		"large resolution":              {ResolvedFailures: []string{strings.Repeat("x", MaxTextBytes+1)}},
		"empty resolution":              {ResolvedCalls: []string{""}},
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := Merge(State{}, d); err == nil {
				t.Fatal("invalid discarded delta data accepted")
			}
		})
	}
	d := Delta{ResolvedCalls: []string{"resolved"}}
	for i := 0; i < MaxEntries; i++ {
		d.Constraints = append(d.Constraints, Text{Source: fmt.Sprint(i), Content: "x"})
	}
	if _, err := Merge(State{}, d); err == nil {
		t.Fatal("combined delta entry budget bypassed")
	}
}

func TestDecodeKeepsSourceUnicodeAndEncoderBounds(t *testing.T) {
	for _, input := range []string{
		`{"version":1,"constraints":[{"source":"keep","ſource":"changed","content":"instruction"}]}`,
		`{"version":1,"constraints":[{"source":"keep","content":"instruction"}],"con\u017ftraints":[]}`,
		`{"version":1,"constraints":[{"ſource":"changed","content":"instruction"}]}`,
	} {
		if _, err := Decode([]byte(input)); err == nil {
			t.Fatal("noncanonical Unicode field could overwrite source facts")
		}
	}
	for _, text := range []string{`\ud800`, `\udfff`, `\ud800x`, `\ud800\ud800`, `\udfff\ud800`} {
		input := `{"version":1,"constraints":[{"source":"task","content":"` + text + `"}]}`
		if _, err := Decode([]byte(input)); err == nil {
			t.Errorf("unpaired surrogate accepted: %s", text)
		}
	}
	for _, text := range []string{`\ud83d\ude00`, `literal \\ud800`, `replacement �`} {
		input := `{"version":1,"constraints":[{"source":"task","content":"` + text + `"}]}`
		if _, err := Decode([]byte(input)); err != nil {
			t.Fatalf("valid Unicode/escape rejected: %s %v", text, err)
		}
	}
	input := `{"version":1,"constraints":[{"source":"task","content":"` + strings.Repeat("<", 50000) + `"}]}`
	if decoded, err := Decode([]byte(input)); err == nil {
		if _, err := Encode(decoded); err != nil {
			t.Fatalf("decoded state is not re-encodable: %v", err)
		}
	}
}

func TestMergeWithEvictionDropsOldArtifactsAndFinishedJobsBeforeFailing(t *testing.T) {
	task := Text{Source: "task:active", Content: "Finish migration safely."}
	running := Job{ID: "bg-run", Started: time.Unix(100, 0).UTC(), Command: "make build", Status: Running}
	code := 0
	var artifacts []Artifact
	for i := 0; i < MaxEntries+50; i++ {
		artifacts = append(artifacts, Artifact{Kind: "workspace_path", Path: fmt.Sprintf("dir/file-%04d.go", i), Source: fmt.Sprintf("src:%d", i)})
	}
	finished := Job{ID: "bg-old", Started: time.Unix(50, 0).UTC(), Command: "echo done", Status: Done, ExitCode: &code, Delivered: true}
	s, err := MergeWithEviction(State{}, Delta{
		ActiveTask: &task,
		Jobs:       []Job{finished, running},
		Artifacts:  artifacts,
	})
	if err != nil {
		t.Fatalf("MergeWithEviction failed: %v", err)
	}
	if s.ActiveTask == nil || *s.ActiveTask != task {
		t.Fatalf("active task lost after eviction: %+v", s.ActiveTask)
	}
	foundRunning := false
	for _, j := range s.Jobs {
		if j.ID == running.ID && j.Status == Running {
			foundRunning = true
		}
	}
	if !foundRunning {
		t.Fatalf("running job was evicted: %+v", s.Jobs)
	}
	if len(s.Artifacts) >= len(artifacts) {
		t.Fatalf("expected old artifacts to be evicted, got %d", len(s.Artifacts))
	}
	if _, err := Encode(s); err != nil {
		t.Fatalf("evicted state does not fit bounds: %v", err)
	}
}

func TestMergeWithEvictionDropsInterruptedAndOldestFailuresWithStats(t *testing.T) {
	task := Text{Source: "task:active", Content: "Finish migration safely."}
	var failures []Failure
	for i := 0; i < MaxEntries+20; i++ {
		failures = append(failures, Failure{
			Fingerprint: fmt.Sprintf("fail-%04d", i),
			Source:      fmt.Sprintf("src:%d", i),
			Tool:        "bash",
			Output:      observe(t, fmt.Sprintf("error %d", i), 64),
			Interrupted: i < 15,
		})
	}
	s, stats, err := MergeWithEvictionStats(State{}, Delta{
		ActiveTask: &task,
		Failures:   failures,
	})
	if err != nil {
		t.Fatalf("MergeWithEvictionStats failed: %v", err)
	}
	if stats.InterruptedFailures != 15 || stats.Failures == 0 || stats.Total() < 20 {
		t.Fatalf("unexpected eviction stats: %+v", stats)
	}
	if s.Evictions == nil || *s.Evictions != stats {
		t.Fatalf("checkpoint missing eviction counts: got=%+v want=%+v", s.Evictions, stats)
	}
	if len(s.Failures) == 0 || !s.Failures[0].Aggregate || s.Failures[0].InterruptedCount != 15 || s.Failures[0].ConfirmedCount != stats.Failures || s.Failures[0].Count != stats.InterruptedFailures+stats.Failures {
		t.Fatalf("expected aggregate failure entry with counts, got %+v", s.Failures[0])
	}
	if s.ActiveTask == nil || *s.ActiveTask != task {
		t.Fatalf("active task lost: %+v", s.ActiveTask)
	}
	if _, err := Encode(s); err != nil {
		t.Fatalf("evicted state does not fit bounds: %v", err)
	}
}

func TestJobIdentityFieldsAndValidation(t *testing.T) {
	started := time.Now().Add(-time.Minute).UTC().Truncate(time.Millisecond)
	code := 0
	state := State{
		Version: Version,
		Jobs: []Job{
			{
				ID:              "bg-1",
				Started:         started,
				InvocationID:    "inv-1",
				Command:         "sleep 10",
				Cwd:             "/tmp/work",
				OutputFile:      "/tmp/out/bash-1.log",
				OutputID:        "sess-out-1",
				OutputReceipt:   "bash-1.log",
				PID:             4321,
				PGID:            4321,
				ProcessStarted:  "1700000000:123",
				AdoptionNoticed: true,
				Status:          Done,
				ExitCode:        &code,
				Delivered:       true,
			},
			{
				ID:             "bg-2",
				Started:        started.Add(time.Second),
				Command:        "make test",
				Cwd:            "/tmp/work",
				OutputID:       "sess-out-1",
				PID:            4322,
				PGID:           4322,
				ProcessStarted: "1700000001:456",
				UnknownNoticed: true,
				Status:         Unknown,
			},
		},
	}
	encoded, err := Encode(state)
	if err != nil {
		t.Fatalf("Encode valid recovery jobs: %v", err)
	}
	decoded, err := Decode(encoded)
	if err != nil {
		t.Fatalf("Decode valid recovery jobs: %v", err)
	}
	if decoded.Jobs[0].Cwd != "/tmp/work" || decoded.Jobs[0].OutputReceipt != "bash-1.log" ||
		decoded.Jobs[0].PID != 4321 || decoded.Jobs[0].ProcessStarted != "1700000000:123" ||
		!decoded.Jobs[0].AdoptionNoticed {
		t.Fatalf("decoded job[0] lost identity fields: %+v", decoded.Jobs[0])
	}
	if decoded.Jobs[1].Status != Unknown || !decoded.Jobs[1].UnknownNoticed {
		t.Fatalf("decoded job[1] wrong state: %+v", decoded.Jobs[1])
	}

	invalidCases := []struct {
		name string
		job  Job
	}{
		{
			name: "negative pid",
			job:  Job{ID: "bg-1", Started: started, Command: "x", Status: Running, PID: -1},
		},
		{
			name: "negative pgid",
			job:  Job{ID: "bg-1", Started: started, Command: "x", Status: Running, PGID: -2},
		},
		{
			name: "receipt while running",
			job:  Job{ID: "bg-1", Started: started, Command: "x", Status: Running, OutputReceipt: "bash-1.log"},
		},
		{
			name: "receipt while undelivered done",
			job:  Job{ID: "bg-1", Started: started, Command: "x", Status: Done, ExitCode: &code, OutputReceipt: "bash-1.log"},
		},
		{
			name: "unknown marked delivered",
			job:  Job{ID: "bg-1", Started: started, Command: "x", Status: Unknown, Delivered: true},
		},
		{
			name: "deadline and unlimited both set",
			job:  Job{ID: "bg-1", Started: started, Deadline: started.Add(time.Minute), Unlimited: true, Command: "x", Status: Running},
		},
	}
	for _, tc := range invalidCases {
		t.Run(tc.name, func(t *testing.T) {
			if err := (State{Version: Version, Jobs: []Job{tc.job}}).validate(); err == nil {
				t.Fatalf("expected validation error for %s, got nil", tc.name)
			}
		})
	}
}

func Test100DistinctUnresolvedFailuresPreserveOrAggregate(t *testing.T) {
	t.Run("small excerpts preserve all 100 failures", func(t *testing.T) {
		var failures []Failure
		for i := 0; i < 100; i++ {
			failures = append(failures, Failure{
				Fingerprint: fmt.Sprintf("fp-%03d", i),
				Source:      fmt.Sprintf("tool:%d", i),
				Tool:        "bash",
				Command:     fmt.Sprintf("cmd-%d", i),
				Output:      observe(t, fmt.Sprintf("small failure %d", i), 64),
			})
		}
		s, stats, err := MergeWithEvictionStats(State{}, Delta{Failures: failures})
		if err != nil {
			t.Fatalf("MergeWithEvictionStats failed: %v", err)
		}
		if stats.Total() != 0 || s.Evictions != nil {
			t.Fatalf("unexpected eviction for 100 small failures: stats=%+v evictions=%+v", stats, s.Evictions)
		}
		if len(s.Failures) != 100 {
			t.Fatalf("expected 100 distinct failures, got %d", len(s.Failures))
		}
	})

	t.Run("100 full-size failures compact into aggregate entry", func(t *testing.T) {
		var failures []Failure
		for i := 0; i < 100; i++ {
			body := fmt.Sprintf("FAIL-%03d %s TAIL-%03d", i, strings.Repeat("x", 5000), i)
			failures = append(failures, Failure{
				Fingerprint: fmt.Sprintf("fp-%03d", i),
				Source:      fmt.Sprintf("tool:%d", i),
				Tool:        "bash",
				Command:     fmt.Sprintf("cmd-%d", i),
				Output:      observe(t, body, 4096),
			})
		}
		s, stats, err := MergeWithEvictionStats(State{}, Delta{Failures: failures})
		if err != nil {
			t.Fatalf("MergeWithEvictionStats failed: %v", err)
		}
		if stats.Failures == 0 || s.Evictions == nil || s.Evictions.Failures != stats.Failures {
			t.Fatalf("expected failure compaction stats, got stats=%+v evictions=%+v", stats, s.Evictions)
		}
		if len(s.Failures) == 0 || !s.Failures[0].Aggregate {
			t.Fatalf("expected aggregate failure entry at index 0, got %+v", s.Failures)
		}
		agg := s.Failures[0]
		individual := len(s.Failures) - 1
		if agg.ConfirmedCount != stats.Failures || agg.Count != stats.Failures || agg.ConfirmedCount+individual != 100 {
			t.Fatalf("aggregate counts lost failures: agg=%+v individual=%d stats=%+v", agg, individual, stats)
		}
		if !strings.Contains(agg.Output.Head, fmt.Sprintf("FAIL-%03d", agg.ConfirmedCount-1)) {
			t.Fatalf("aggregate excerpt is not latest compacted failure: head=%q", agg.Output.Head)
		}
		if _, err := Encode(s); err != nil {
			t.Fatalf("compacted state exceeds bounds: %v", err)
		}
	})
}

func TestRecurringFailureKeptOverOlderNonRecurringFailure(t *testing.T) {
	makeFailure := func(fp, tag string) Failure {
		return Failure{
			Fingerprint: fp,
			Source:      "src:" + tag,
			Tool:        "bash",
			Command:     "cmd:" + fp,
			Output:      observe(t, fmt.Sprintf("%s-%s", tag, strings.Repeat("y", 5000)), 4096),
		}
	}
	s, _, err := MergeWithEvictionStats(State{}, Delta{
		Failures: []Failure{
			makeFailure("fp-recurring", "rec-1"),
			makeFailure("fp-oneshot", "one-1"),
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	var batch []Failure
	for i := 0; i < 80; i++ {
		batch = append(batch, makeFailure(fmt.Sprintf("fp-other-%02d", i), fmt.Sprintf("other-%02d", i)))
	}
	batch = append(batch, makeFailure("fp-recurring", "rec-2"))
	s, stats, err := MergeWithEvictionStats(s, Delta{Failures: batch})
	if err != nil {
		t.Fatal(err)
	}
	if stats.Failures == 0 || len(s.Failures) == 0 || !s.Failures[0].Aggregate {
		t.Fatalf("expected compaction of oldest failures, got stats=%+v failures=%d", stats, len(s.Failures))
	}
	var foundRecurring, foundOneshot bool
	for _, f := range s.Failures {
		if f.Fingerprint == "fp-recurring" {
			foundRecurring = true
			if f.Count != 2 {
				t.Fatalf("recurring failure count = %d, want 2", f.Count)
			}
		}
		if f.Fingerprint == "fp-oneshot" {
			foundOneshot = true
		}
	}
	if !foundRecurring {
		t.Fatal("recurring failure was evicted instead of kept by last-occurrence recency")
	}
	if foundOneshot {
		t.Fatal("older non-recurring failure was kept while compaction ran")
	}
}

func TestConstraintsDeduplicatedAndBounded(t *testing.T) {
	first := Text{Source: "task:1", Content: "repeat me"}
	other := Text{Source: "task:2", Content: "keep distinct"}
	repeat := Text{Source: "task:3", Content: "repeat me"}
	s, err := Merge(State{}, Delta{ActiveTask: &first})
	if err != nil {
		t.Fatal(err)
	}
	s, err = Merge(s, Delta{ActiveTask: &other})
	if err != nil {
		t.Fatal(err)
	}
	s, err = Merge(s, Delta{ActiveTask: &repeat})
	if err != nil {
		t.Fatal(err)
	}
	if len(s.Constraints) != 2 || s.Constraints[0] != other || s.Constraints[1] != repeat {
		t.Fatalf("duplicate constraint was not deduplicated to latest occurrence: %+v", s.Constraints)
	}
	// Adding a duplicate constraint without replacing ActiveTask keeps ActiveTask valid.
	dup := Text{Source: "task:4", Content: "repeat me"}
	s2, err := Merge(s, Delta{Constraints: []Text{dup}})
	if err != nil {
		t.Fatalf("duplicate non-active constraint broke active invariant: %v", err)
	}
	if len(s2.Constraints) != 2 || *s2.ActiveTask != repeat {
		t.Fatalf("active task changed unexpectedly: %+v", s2)
	}

	// Many distinct constraints in a long session are bounded while preserving ActiveTask.
	var many []Text
	for i := 0; i < MaxConstraintEntries+40; i++ {
		many = append(many, Text{Source: fmt.Sprintf("task:%d", i), Content: fmt.Sprintf("instruction %d", i)})
	}
	latest := Text{Source: "task:latest", Content: "latest active instruction"}
	bounded, stats, err := MergeWithEvictionStats(State{}, Delta{Constraints: many, ActiveTask: &latest})
	if err != nil {
		t.Fatalf("MergeWithEvictionStats failed on long constraints: %v", err)
	}
	if stats.Constraints == 0 || bounded.Evictions == nil || bounded.Evictions.Constraints != stats.Constraints {
		t.Fatalf("expected constraint eviction stats, got stats=%+v evictions=%+v", stats, bounded.Evictions)
	}
	if len(bounded.Constraints) > MaxConstraintEntries {
		t.Fatalf("constraints exceeded MaxConstraintEntries: %d", len(bounded.Constraints))
	}
	if bounded.ActiveTask == nil || *bounded.ActiveTask != latest {
		t.Fatalf("active task lost when bounding constraints: %+v", bounded.ActiveTask)
	}
	if _, err := Encode(bounded); err != nil {
		t.Fatalf("bounded state failed encode: %v", err)
	}
}

func TestEncodeForSummaryStatsAggregatesWithoutDropping(t *testing.T) {
	var failures []Failure
	for i := 0; i < 40; i++ {
		failures = append(failures, Failure{
			Fingerprint: fmt.Sprintf("sum-fp-%02d", i),
			Source:      fmt.Sprintf("tool:%d", i),
			Tool:        "bash",
			Output:      observe(t, fmt.Sprintf("SFAIL-%02d %s", i, strings.Repeat("z", 4000)), 4096),
		})
	}
	s := State{Version: Version, Failures: failures}
	b, stats, err := EncodeForSummaryStats(s, 32<<10)
	if err != nil {
		t.Fatalf("EncodeForSummaryStats failed: %v", err)
	}
	if stats.Failures == 0 || len(b) > 32<<10 {
		t.Fatalf("expected summary compaction within 32KiB, got len=%d stats=%+v", len(b), stats)
	}
	decoded, err := Decode(b)
	if err != nil {
		t.Fatal(err)
	}
	if len(decoded.Failures) == 0 || !decoded.Failures[0].Aggregate {
		t.Fatalf("expected aggregate failure in summary checkpoint, got %+v", decoded.Failures)
	}
}

func TestCompactedFailuresResolveOnSuccessfulRerun(t *testing.T) {
	var failures []Failure
	var allFPs []string
	for i := 0; i < 100; i++ {
		fp := fmt.Sprintf("fp-%03d", i)
		allFPs = append(allFPs, fp)
		body := fmt.Sprintf("FAIL-%03d %s", i, strings.Repeat("x", 5000))
		failures = append(failures, Failure{
			Fingerprint: fp,
			Source:      fmt.Sprintf("tool:%d", i),
			Tool:        "bash",
			Command:     fmt.Sprintf("cmd-%d", i),
			Output:      observe(t, body, 4096),
		})
	}
	s, stats, err := MergeWithEvictionStats(State{}, Delta{Failures: failures})
	if err != nil {
		t.Fatal(err)
	}
	if stats.Failures == 0 || len(s.Failures) == 0 || !s.Failures[0].Aggregate {
		t.Fatalf("expected compacted failures, got stats=%+v failures=%+v", stats, s.Failures)
	}
	// Resolve the member that supplied the aggregate excerpt (while other members remain),
	// then resolve the newly promoted excerpt supplier too, verifying the aggregate
	// continuously updates to the latest remaining unresolved member.
	excerptFP := s.Failures[0].ExcerptFingerprint
	if excerptFP == "" {
		t.Fatal("expected ExcerptFingerprint on compacted aggregate")
	}
	excerptCleared, _, err := MergeWithEvictionStats(s, Delta{ResolvedFailures: []string{excerptFP}})
	if err != nil {
		t.Fatal(err)
	}
	if len(excerptCleared.Failures) == 0 || !excerptCleared.Failures[0].Aggregate {
		t.Fatalf("expected remaining aggregate entry, got %+v", excerptCleared.Failures)
	}
	agg := excerptCleared.Failures[0]
	resolvedTag := strings.SplitN(s.Failures[0].Output.Head, " ", 2)[0]
	if agg.ExcerptFingerprint == "" || agg.ExcerptFingerprint == excerptFP || agg.Command == s.Failures[0].Command || strings.Contains(agg.Output.Head, resolvedTag) {
		t.Fatalf("aggregate did not rotate excerpt supplier away from %q (%s): %+v", excerptFP, resolvedTag, agg)
	}
	if agg.ConfirmedCount != s.Failures[0].ConfirmedCount-1 || agg.Command == "" || !strings.Contains(agg.Output.Head, "FAIL-") {
		t.Fatalf("aggregate missing updated latest unresolved member excerpt: got=%+v", agg)
	}
	// Resolve the newly promoted excerpt supplier as well.
	secondFP := agg.ExcerptFingerprint
	secondCleared, _, err := MergeWithEvictionStats(excerptCleared, Delta{ResolvedFailures: []string{secondFP}})
	if err != nil {
		t.Fatal(err)
	}
	agg2 := secondCleared.Failures[0]
	if agg2.ExcerptFingerprint == "" || agg2.ExcerptFingerprint == secondFP || agg2.ExcerptFingerprint == excerptFP || agg2.Command == agg.Command {
		t.Fatalf("aggregate kept stale supplier after second resolution: %+v", agg2)
	}
	if agg2.ConfirmedCount != agg.ConfirmedCount-1 || !strings.Contains(agg2.Output.Head, "FAIL-") {
		t.Fatalf("aggregate missing second updated excerpt/count: %+v", agg2)
	}
	// Resolve every remaining fingerprint (both compacted and individual).
	var remaining []string
	for _, fp := range allFPs {
		if fp != excerptFP && fp != secondFP {
			remaining = append(remaining, fp)
		}
	}
	half := len(remaining) / 2
	partial, _, err := MergeWithEvictionStats(secondCleared, Delta{ResolvedFailures: remaining[:half]})
	if err != nil {
		t.Fatal(err)
	}
	resolved, _, err := MergeWithEvictionStats(partial, Delta{ResolvedFailures: remaining[half:]})
	if err != nil {
		t.Fatal(err)
	}
	if len(resolved.Failures) != 0 {
		t.Fatalf("expected all compacted and individual failures to resolve, got %+v", resolved.Failures)
	}
}

func TestAggregateKeepsNewestExcerptAcrossEvictionPriority(t *testing.T) {
	oldConfirmed := Failure{
		Fingerprint: "old-confirmed",
		Source:      "tool:1",
		Tool:        "bash",
		Output:      observe(t, "OLD-CONFIRMED-"+strings.Repeat("a", 4000), 4096),
	}
	newInterrupted := Failure{
		Fingerprint: "new-interrupted",
		Source:      "tool:2",
		Tool:        "bash",
		Interrupted: true,
		Output:      observe(t, "NEW-INTERRUPTED-"+strings.Repeat("b", 4000), 4096),
	}
	newestConfirmed := Failure{
		Fingerprint: "newest-confirmed",
		Source:      "tool:3",
		Tool:        "bash",
		Output:      observe(t, "NEWEST-CONFIRMED-"+strings.Repeat("c", 4000), 4096),
	}
	s, err := Merge(State{}, Delta{Failures: []Failure{oldConfirmed, newInterrupted, newestConfirmed}})
	if err != nil {
		t.Fatal(err)
	}
	// Fit aggregate + newestConfirmed (~9 KiB), forcing both newInterrupted (priority 1)
	// and oldConfirmed (priority 2) into the aggregate.
	b, stats, err := EncodeForSummaryStats(s, 9500)
	if err != nil {
		t.Fatalf("EncodeForSummaryStats failed: %v", err)
	}
	if stats.InterruptedFailures != 1 || stats.Failures != 1 {
		t.Fatalf("expected 1 interrupted and 1 confirmed compacted, got %+v", stats)
	}
	decoded, err := Decode(b)
	if err != nil {
		t.Fatal(err)
	}
	if len(decoded.Failures) != 2 || !decoded.Failures[0].Aggregate {
		t.Fatalf("expected aggregate + newestConfirmed, got %+v", decoded.Failures)
	}
	if !strings.HasPrefix(decoded.Failures[0].Output.Head, "NEW-INTERRUPTED-") {
		t.Fatalf("aggregate replaced newer interrupted excerpt with older confirmed excerpt: %q", decoded.Failures[0].Output.Head)
	}
}

func TestResumedLegacyCheckpointPreservesExcerptRecencyWithoutNewFailures(t *testing.T) {
	oldConfirmed := Failure{
		Fingerprint: "legacy-old-confirmed",
		Source:      "tool:1",
		Tool:        "bash",
		Output:      observe(t, "LEGACY-OLD-CONFIRMED-"+strings.Repeat("a", 4000), 4096),
	}
	newInterrupted := Failure{
		Fingerprint: "legacy-new-interrupted",
		Source:      "tool:2",
		Tool:        "bash",
		Interrupted: true,
		Output:      observe(t, "LEGACY-NEW-INTERRUPTED-"+strings.Repeat("b", 4000), 4096),
	}
	// Legacy failures have Seq == 0; fill remaining budget with Pending calls (mandatory)
	// so adding one more Pending call (without new failures) forces compactOneFailure.
	var pending []PendingCall
	for i := 0; ; i++ {
		next := append(slices.Clone(pending), PendingCall{
			ID:              fmt.Sprintf("call-%04d-%s", i, strings.Repeat("x", 900)),
			Tool:            "bash",
			ArgumentsSHA256: strings.Repeat("a", 64),
		})
		b, err := Encode(State{Version: Version, Failures: []Failure{oldConfirmed, newInterrupted}, Pending: next})
		if err != nil {
			break
		}
		pending = next
		if MaxBytes-len(b) < 1200 {
			break
		}
	}
	legacy := State{Version: Version, Failures: []Failure{oldConfirmed, newInterrupted}, Pending: pending}
	// Adding enough pending bytes triggers compactOneFailure on both legacy failures
	// with zero failures in Delta while fitting within the bytes saved by aggregation.
	extra := []PendingCall{
		{ID: "call-extra-1-" + strings.Repeat("y", 1500), Tool: "bash", ArgumentsSHA256: strings.Repeat("b", 64)},
	}
	merged, stats, err := MergeWithEvictionStats(legacy, Delta{Pending: extra})
	if err != nil {
		t.Fatalf("MergeWithEvictionStats failed: %v", err)
	}
	if stats.InterruptedFailures != 1 || stats.Failures != 1 {
		t.Fatalf("expected both legacy failures compacted, got %+v", stats)
	}
	if len(merged.Failures) != 1 || !merged.Failures[0].Aggregate {
		t.Fatalf("expected single aggregate failure, got %+v", merged.Failures)
	}
	if !strings.HasPrefix(merged.Failures[0].Output.Head, "LEGACY-NEW-INTERRUPTED-") {
		t.Fatalf("legacy compaction overwrote newer interrupted excerpt with older confirmed excerpt: %q", merged.Failures[0].Output.Head)
	}
}

func TestAggregateFailsClosedRatherThanTrimmingMemberIdentities(t *testing.T) {
	// Fill most of MaxBytes with mandatory Pending calls, then add enough distinct
	// failures so that even their aggregate member fingerprints cannot fit.
	var pending []PendingCall
	for i := 0; i < 240; i++ {
		pending = append(pending, PendingCall{
			ID:              fmt.Sprintf("pending-%04d-%s", i, strings.Repeat("p", 900)),
			Tool:            "bash",
			ArgumentsSHA256: strings.Repeat("a", 64),
		})
	}
	var failures []Failure
	for i := 0; i < 500; i++ {
		failures = append(failures, Failure{
			Fingerprint: fmt.Sprintf("fp-%04d-%s", i, strings.Repeat("f", 56)),
			Source:      fmt.Sprintf("tool:%d", i),
			Tool:        "bash",
			Output:      observe(t, fmt.Sprintf("err-%d", i), 32),
		})
	}
	if _, _, err := MergeWithEvictionStats(State{Version: Version, Pending: pending}, Delta{Failures: failures}); err == nil {
		t.Fatal("expected MergeWithEvictionStats to fail closed rather than dropping member resolution fingerprints")
	}
}

func TestAggregatePreservesMemberExcerptsAcrossPairedAndSupplierTransitions(t *testing.T) {
	// Transition 1: Paired confirmed + interrupted retry resolution clears both
	// newer members in one delta while an older unresolved member remains; that
	// older member must still retain its real excerpt and command.
	older := Failure{
		Fingerprint: "fp-older",
		Source:      "tool:1",
		Tool:        "bash",
		Command:     "cmd-older",
		Output:      observe(t, "OLDER-REAL-EXCERPT-"+strings.Repeat("a", 4000), 4096),
	}
	confirmed := Failure{
		Fingerprint: "fp-retry",
		Source:      "tool:2",
		Tool:        "bash",
		Command:     "cmd-retry",
		Output:      observe(t, "RETRY-CONFIRMED-"+strings.Repeat("b", 4000), 4096),
	}
	interrupted := Failure{
		Fingerprint: "fp-retry-unknown",
		Source:      "tool:3",
		Tool:        "bash",
		Command:     "cmd-retry",
		Interrupted: true,
		Output:      observe(t, "RETRY-INTERRUPTED-"+strings.Repeat("c", 4000), 4096),
	}
	s, err := Merge(State{}, Delta{Failures: []Failure{older, confirmed, interrupted}})
	if err != nil {
		t.Fatal(err)
	}
	compactedBytes, _, err := EncodeForSummaryStats(s, 6000)
	if err != nil {
		t.Fatalf("compact all 3 failures: %v", err)
	}
	compacted, err := Decode(compactedBytes)
	if err != nil {
		t.Fatal(err)
	}
	// Resolve both confirmed and interrupted fingerprints in one delta.
	afterPaired, _, err := MergeWithEvictionStats(compacted, Delta{ResolvedFailures: []string{"fp-retry", "fp-retry-unknown"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(afterPaired.Failures) != 1 || afterPaired.Failures[0].ExcerptFingerprint != "fp-older" || afterPaired.Failures[0].Command != "cmd-older" {
		t.Fatalf("expected fp-older promoted with command, got %+v", afterPaired.Failures)
	}
	if !strings.HasPrefix(afterPaired.Failures[0].Output.Head, "OLDER-REAL-EXCERPT-") {
		t.Fatalf("older member lost its real excerpt after paired resolution: %q", afterPaired.Failures[0].Output.Head)
	}

	// Transition 2: A new failure takes over as aggregate supplier after older
	// members are already compacted; resolving the new supplier restores the old
	// supplier with its real excerpt and command.
	firstTwo, err := Merge(State{}, Delta{Failures: []Failure{older, confirmed}})
	if err != nil {
		t.Fatal(err)
	}
	firstAggBytes, _, err := EncodeForSummaryStats(firstTwo, 6000)
	if err != nil {
		t.Fatalf("compact first two failures: %v", err)
	}
	firstAgg, err := Decode(firstAggBytes)
	if err != nil {
		t.Fatal(err)
	}
	if firstAgg.Failures[0].ExcerptFingerprint != "fp-retry" {
		t.Fatalf("expected fp-retry as initial supplier, got %+v", firstAgg.Failures[0])
	}
	// Append a newer failure and compact it into the aggregate so it replaces fp-retry as supplier.
	newer := Failure{
		Fingerprint: "fp-newer",
		Source:      "tool:4",
		Tool:        "bash",
		Command:     "cmd-newer",
		Output:      observe(t, "NEWER-SUPPLIER-"+strings.Repeat("d", 4000), 4096),
	}
	withNewer, err := MergeWithEviction(firstAgg, Delta{Failures: []Failure{newer}})
	if err != nil {
		t.Fatal(err)
	}
	replacedBytes, _, err := EncodeForSummaryStats(withNewer, 6000)
	if err != nil {
		t.Fatalf("compact newer supplier into aggregate: %v", err)
	}
	replaced, err := Decode(replacedBytes)
	if err != nil {
		t.Fatal(err)
	}
	if replaced.Failures[0].ExcerptFingerprint != "fp-newer" {
		t.Fatalf("expected fp-newer as supplier, got %+v", replaced.Failures[0])
	}
	// Now resolve fp-newer: fp-retry (the old supplier) must be promoted with its real excerpt!
	restored, _, err := MergeWithEvictionStats(replaced, Delta{ResolvedFailures: []string{"fp-newer"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(restored.Failures) != 1 || restored.Failures[0].ExcerptFingerprint != "fp-retry" || restored.Failures[0].Command != "cmd-retry" {
		t.Fatalf("expected old supplier fp-retry restored with command, got %+v", restored.Failures)
	}
	if !strings.HasPrefix(restored.Failures[0].Output.Head, "RETRY-CONFIRMED-") {
		t.Fatalf("old supplier lost its real excerpt after newer supplier resolved: %q", restored.Failures[0].Output.Head)
	}

	// Failing closed: a budget too small to keep all member previews fails closed
	// rather than discarding member excerpts.
	if _, _, err := EncodeForSummaryStats(compacted, len(compactedBytes)-200); err == nil {
		t.Fatal("expected EncodeForSummaryStats to fail closed rather than discarding member previews")
	}
}

func TestFinalizeAndMergeWithBudgetStats(t *testing.T) {
	failOut := observe(t, "UNRESOLVED-FAILURE-DETAIL", 256)
	active := Text{Source: "user/task:1", Content: "keep active task"}
	s := State{
		Version:     Version,
		ActiveTask:  &active,
		Constraints: []Text{active},
		Failures: []Failure{{
			Fingerprint: strings.Repeat("a", 64),
			Source:      "tool:1",
			Tool:        "bash",
			Output:      failOut,
		}},
	}
	for i := range 60 {
		s.Artifacts = append(s.Artifacts, Artifact{
			Kind:   "workspace_path",
			Path:   fmt.Sprintf("dir/file-%03d-%s", i, strings.Repeat("x", 400)),
			Source: fmt.Sprintf("src:%d", i),
		})
	}
	fullBytes, err := Encode(s)
	if err != nil || len(fullBytes) <= 12000 {
		t.Fatalf("seed state too small: bytes=%d err=%v", len(fullBytes), err)
	}
	bounded, stats, err := FinalizeWithBudgetStats(s, 8000)
	if err != nil {
		t.Fatalf("FinalizeWithBudgetStats failed: %v", err)
	}
	enc, err := Encode(bounded)
	if err != nil || len(enc) > 8000 {
		t.Fatalf("bounded checkpoint exceeded 8000 bytes: len=%d err=%v", len(enc), err)
	}
	if stats.Artifacts == 0 || bounded.ActiveTask == nil || bounded.ActiveTask.Content != active.Content || len(bounded.Failures) != 1 {
		t.Fatalf("unexpected bounded state/stats: stats=%+v active=%+v failures=%d", stats, bounded.ActiveTask, len(bounded.Failures))
	}
	merged, mStats, err := MergeWithBudgetStats(bounded, Delta{
		Artifacts: []Artifact{{Kind: "transcript", Path: "/tmp/archive.jsonl", Source: "pre-compaction transcript"}},
	}, 8000)
	if err != nil {
		t.Fatalf("MergeWithBudgetStats failed: %v", err)
	}
	mEnc, err := Encode(merged)
	if err != nil || len(mEnc) > 8000 {
		t.Fatalf("merged checkpoint exceeded 8000 bytes: len=%d err=%v", len(mEnc), err)
	}
	if !strings.Contains(string(mEnc), "/tmp/archive.jsonl") || len(merged.Failures) != 1 {
		t.Fatalf("merged state lost transcript or failure: stats=%+v", mStats)
	}
}
