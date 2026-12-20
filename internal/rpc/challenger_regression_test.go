package rpc

import (
	"bytes"
	"strings"
	"testing"
)

// TestRegressionEncodeDeltaLineByteExactParity verifies that encodeDeltaLine
// matches encoding/json (encodeLine) byte-for-byte across all ASCII control
// characters (including \b 0x08 and \f 0x0c), HTML-escaped characters (<>&"),
// line/paragraph separators (U+2028/U+2029), multibyte UTF-8, and invalid UTF-8.
func TestRegressionEncodeDeltaLineByteExactParity(t *testing.T) {
	var allASCII strings.Builder
	for b := 0; b < 128; b++ {
		allASCII.WriteByte(byte(b))
	}
	samples := []string{
		"",
		"plain ascii",
		allASCII.String(),
		"\b\f\n\r\t\"\\<>&",
		"line\u2028sep\u2029para",
		"emoji 🚀 中文",
		string([]byte{0x80, 0xff, 0xc0, 0xaf, 'a', 0xed, 0xa0, 0x80, 'b'}),
	}
	for _, s := range samples {
		ev := Event{
			Sequence:     42,
			ConnectionID: "conn-<1>&\"\\",
			TurnID:       "turn-1",
			RequestID:    "req-1",
			StepID:       "step-1",
			Type:         "text_delta",
			Session:      "sess-1",
			Text:         s,
		}
		got := encodeDeltaLine(&ev, 42)
		want, err := encodeLine(ev)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("encodeDeltaLine diverged from encodeLine for %q:\ngot:  %q\nwant: %q", s, got, want)
		}
	}
}
