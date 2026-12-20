package rpc

import (
	"encoding/json"
	"io"
	"strings"
	"testing"
)

func BenchmarkWriteStreamingDelta(b *testing.B) {
	s := &Server{
		out:          io.Discard,
		output:       newProtocolOutput(io.Discard, nil),
		connectionID: "conn-bench",
	}
	ev := Event{Type: "text_delta", Text: "token chunk for streaming benchmark "}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		s.writeEvent(ev)
	}
	b.StopTimer()
	_ = s.output.finish()
}

func BenchmarkParseToolArgsLargeWrite(b *testing.B) {
	payload, err := json.Marshal(map[string]any{
		"path":    "internal/example/large_generated.go",
		"content": strings.Repeat("func exampleLine(x int) int { return x*2 + 1 }\n", 1500),
	})
	if err != nil {
		b.Fatal(err)
	}
	argsJSON := string(payload)
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		res := parseToolArgs(argsJSON)
		if res == nil {
			b.Fatal("unexpected nil")
		}
	}
}

func BenchmarkRequestIDFits(b *testing.B) {
	id := "req-01928374-abcd-4ef0-9123-456789abcdef"
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if !requestIDFits(id) {
			b.Fatal("expected request id to fit")
		}
	}
}

func BenchmarkTruncateRunes(b *testing.B) {
	longASCII := strings.Repeat("Implement the streaming pipeline with backpressure. ", 200)
	longUTF8 := strings.Repeat("实现带背压的流式协议管线与一致性校验。", 200)
	b.Run("ascii", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			_ = truncateRunes(longASCII, 200)
		}
	})
	b.Run("utf8", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			_ = truncateRunes(longUTF8, 200)
		}
	})
}
