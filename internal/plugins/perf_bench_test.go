package plugins

import (
	"context"
	"strings"
	"testing"
)

func BenchmarkCapObservationShort(b *testing.B) {
	s := strings.Repeat("hello world ", 100) // 1200 bytes << MaxObservationRunes
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		_ = capObservation(s)
	}
}

func BenchmarkCapObservationLong(b *testing.B) {
	s := strings.Repeat("hello 世界! ", 8000) // ~96 KiB, > MaxObservationRunes
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		_ = capObservation(s)
	}
}

func BenchmarkRunToolCallHooksNoHooks(b *testing.B) {
	reg, errs := Load(b.TempDir(), nil)
	if len(errs) != 0 {
		b.Fatal(errs)
	}
	argsJSON := `{"path":"src/main.go","content":"` + strings.Repeat("line of code\\n", 200) + `"}`
	ctx := context.Background()
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		_, _ = reg.RunToolCallHooks(ctx, "write", argsJSON)
	}
}

func BenchmarkHookArgsJSONValid(b *testing.B) {
	argsJSON := `{"path":"src/main.go","content":"` + strings.Repeat("line of code\\n", 200) + `"}`
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		_ = hookArgsJSON(argsJSON)
	}
}
