package checkpoint

import (
	"fmt"
	"strings"
	"testing"
	"time"
)

func BenchmarkMergeUnboundedFold500(b *testing.B) {
	deltas := make([]Delta, 500)
	for i := range deltas {
		ex, err := Observe(fmt.Sprintf("error output line %d: %s", i, strings.Repeat("x", 120)), 256)
		if err != nil {
			b.Fatal(err)
		}
		deltas[i] = Delta{
			Decisions: []Text{{Source: fmt.Sprintf("dec:%04d", i), Content: fmt.Sprintf("decision %d content", i)}},
			Artifacts: []Artifact{{Kind: "workspace_path", Path: fmt.Sprintf("pkg/file_%04d.go", i), Source: fmt.Sprintf("art:%04d", i)}},
			Failures: []Failure{{
				Fingerprint: fmt.Sprintf("fp:%04d", i%50),
				Source:      fmt.Sprintf("fail:%04d", i),
				Tool:        "bash",
				Command:     fmt.Sprintf("go test ./pkg/%d", i%10),
				Output:      ex,
			}},
		}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		var st State
		var err error
		for _, d := range deltas {
			st, err = MergeUnbounded(st, d)
			if err != nil {
				b.Fatal(err)
			}
		}
		if len(st.Artifacts) != 500 {
			b.Fatalf("artifacts = %d", len(st.Artifacts))
		}
	}
}

func BenchmarkMergeUnboundedBatch500(b *testing.B) {
	deltas := make([]Delta, 500)
	for i := range deltas {
		ex, err := Observe(fmt.Sprintf("error output line %d: %s", i, strings.Repeat("x", 120)), 256)
		if err != nil {
			b.Fatal(err)
		}
		deltas[i] = Delta{
			Decisions: []Text{{Source: fmt.Sprintf("dec:%04d", i), Content: fmt.Sprintf("decision %d content", i)}},
			Artifacts: []Artifact{{Kind: "workspace_path", Path: fmt.Sprintf("pkg/file_%04d.go", i), Source: fmt.Sprintf("art:%04d", i)}},
			Failures: []Failure{{
				Fingerprint: fmt.Sprintf("fp:%04d", i%50),
				Source:      fmt.Sprintf("fail:%04d", i),
				Tool:        "bash",
				Command:     fmt.Sprintf("go test ./pkg/%d", i%10),
				Output:      ex,
			}},
		}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		st, err := MergeUnboundedBatch(State{}, deltas)
		if err != nil {
			b.Fatal(err)
		}
		if len(st.Artifacts) != 500 {
			b.Fatalf("artifacts = %d", len(st.Artifacts))
		}
	}
}

func BenchmarkEncodeWithEviction500(b *testing.B) {
	var base State
	base.Version = Version
	for i := range 500 {
		base.Artifacts = append(base.Artifacts, Artifact{
			Kind:   "workspace_path",
			Path:   fmt.Sprintf("internal/pkg/sub/file_%04d_%s.go", i, strings.Repeat("a", 120)),
			Source: fmt.Sprintf("src:%04d", i),
		})
	}
	for i := range 200 {
		base.Decisions = append(base.Decisions, Text{
			Source:  fmt.Sprintf("dec:%04d", i),
			Content: fmt.Sprintf("decision %04d: %s", i, strings.Repeat("d", 300)),
		})
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		out, stats, err := EncodeForSummaryStats(base, 32<<10)
		if err != nil || len(out) > 32<<10 || stats.Artifacts == 0 {
			b.Fatalf("EncodeForSummaryStats: len=%d stats=%+v err=%v", len(out), stats, err)
		}
	}
}

func BenchmarkMergeSingleDelta(b *testing.B) {
	active := Text{Source: "task:active", Content: "keep public API stable and pass all tests"}
	baseTime := time.Date(2026, 12, 12, 8, 0, 0, 0, time.UTC)
	base := State{
		Version:     Version,
		ActiveTask:  &active,
		Constraints: []Text{active},
	}
	for i := range 20 {
		base.Constraints = append(base.Constraints, Text{
			Source:  fmt.Sprintf("con:%03d", i),
			Content: fmt.Sprintf("constraint %03d: %s", i, strings.Repeat("c", 80)),
		})
	}
	for i := range 30 {
		base.Decisions = append(base.Decisions, Text{
			Source:  fmt.Sprintf("dec:%03d", i),
			Content: fmt.Sprintf("decision %03d: %s", i, strings.Repeat("d", 120)),
		})
	}
	for i := range 10 {
		ex, err := Observe(fmt.Sprintf("failure %03d: %s", i, strings.Repeat("e", 512)), 512)
		if err != nil {
			b.Fatal(err)
		}
		base.Failures = append(base.Failures, Failure{
			Fingerprint: fmt.Sprintf("fp:%03d", i),
			Source:      fmt.Sprintf("fsrc:%03d", i),
			Tool:        "bash",
			Command:     fmt.Sprintf("go test ./pkg/%d", i),
			Output:      ex,
		})
	}
	for i := range 20 {
		code := 0
		base.Jobs = append(base.Jobs, Job{
			ID:        fmt.Sprintf("job-%03d", i),
			Started:   baseTime.Add(time.Duration(i) * time.Second),
			Command:   fmt.Sprintf("make target-%d", i),
			Status:    Done,
			ExitCode:  &code,
			Delivered: true,
		})
	}
	for i := range 50 {
		base.Artifacts = append(base.Artifacts, Artifact{
			Kind:   "workspace_path",
			Path:   fmt.Sprintf("internal/pkg/file_%03d.go", i),
			Source: fmt.Sprintf("art:%03d", i),
		})
	}
	exNew, err := Observe("new failure output: "+strings.Repeat("x", 256), 512)
	if err != nil {
		b.Fatal(err)
	}
	delta := Delta{
		Decisions: []Text{{Source: "dec:new", Content: "chosen incremental approach"}},
		Artifacts: []Artifact{{Kind: "workspace_path", Path: "internal/pkg/new.go", Source: "art:new"}},
		Failures: []Failure{{
			Fingerprint: "fp:new",
			Source:      "fsrc:new",
			Tool:        "bash",
			Command:     "go test ./internal/checkpoint",
			Output:      exNew,
		}},
		Jobs: []Job{{
			ID:      "job-new",
			Started: baseTime.Add(time.Minute),
			Command: "go test ./...",
			Status:  Running,
		}},
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		out, err := Merge(base, delta)
		if err != nil || len(out.Decisions) != 31 {
			b.Fatalf("Merge: len=%d err=%v", len(out.Decisions), err)
		}
	}
}

func BenchmarkTier5FailureCompaction100(b *testing.B) {
	base := State{Version: Version}
	for i := range 100 {
		body := fmt.Sprintf("FAIL-%03d %s TAIL-%03d", i, strings.Repeat("x", 4500), i)
		ex, err := Observe(body, 4096)
		if err != nil {
			b.Fatal(err)
		}
		base.Failures = append(base.Failures, Failure{
			Fingerprint: fmt.Sprintf("fp-%03d", i),
			Source:      fmt.Sprintf("tool:%d", i),
			Tool:        "bash",
			Command:     fmt.Sprintf("go test ./pkg/%03d", i),
			Output:      ex,
			Interrupted: i < 20,
		})
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		out, stats, err := EncodeForSummaryStats(base, 64<<10)
		if err != nil || len(out) > 64<<10 || stats.InterruptedFailures != 20 || stats.Failures == 0 {
			b.Fatalf("EncodeForSummaryStats: len=%d stats=%+v err=%v", len(out), stats, err)
		}
	}
}

func BenchmarkDecodeCanonical(b *testing.B) {
	active := Text{Source: "task:active", Content: "implement canonical decode benchmark <ok> & 中😀"}
	baseTime := time.Date(2026, 12, 12, 8, 0, 0, 0, time.UTC)
	st := State{
		Version:     Version,
		ActiveTask:  &active,
		Constraints: []Text{active},
	}
	for i := range 40 {
		st.Decisions = append(st.Decisions, Text{
			Source:  fmt.Sprintf("dec:%03d", i),
			Content: fmt.Sprintf("decision %03d: keep <canonical> & utf8 中文 %s", i, strings.Repeat("d", 250)),
		})
	}
	for i := range 12 {
		ex, err := Observe(fmt.Sprintf("err %03d: %s", i, strings.Repeat("f", 1500)), 1024)
		if err != nil {
			b.Fatal(err)
		}
		st.Failures = append(st.Failures, Failure{
			Fingerprint: fmt.Sprintf("fp:%03d", i),
			Source:      fmt.Sprintf("fsrc:%03d", i),
			Tool:        "bash",
			Command:     fmt.Sprintf("go test ./pkg/%d", i),
			Output:      ex,
		})
	}
	for i := range 30 {
		code := 0
		st.Jobs = append(st.Jobs, Job{
			ID:        fmt.Sprintf("job-%03d", i),
			Started:   baseTime.Add(time.Duration(i) * time.Second),
			Command:   fmt.Sprintf("cmd-%03d", i),
			Status:    Done,
			ExitCode:  &code,
			Delivered: true,
		})
	}
	for i := range 80 {
		st.Artifacts = append(st.Artifacts, Artifact{
			Kind:   "workspace_path",
			Path:   fmt.Sprintf("internal/pkg/file_%03d.go", i),
			Source: fmt.Sprintf("art:%03d", i),
		})
	}
	encoded, err := Encode(st)
	if err != nil {
		b.Fatal(err)
	}
	b.SetBytes(int64(len(encoded)))
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		dec, err := Decode(encoded)
		if err != nil || len(dec.Artifacts) != 80 {
			b.Fatalf("Decode: len=%d err=%v", len(dec.Artifacts), err)
		}
	}
}
