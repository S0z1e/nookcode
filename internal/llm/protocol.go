package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// ProtocolError rejects a corrupted reply before onDone can publish a message
// that the agent could persist or execute. Retrying is safe before onDone.
type ProtocolError struct{ API, Detail string }

func (e *ProtocolError) Error() string { return e.API + " protocol error: " + e.Detail }

func protocolError(api, format string, args ...any) error {
	return &ProtocolError{API: api, Detail: fmt.Sprintf(format, args...)}
}

func isTruncatedFinishReason(reason string) bool {
	switch reason {
	case "length", "max_tokens", "incomplete", "content_filter":
		return true
	default:
		return false
	}
}

func decodeStreamJSONBytes(ctx context.Context, api string, data []byte, dst any) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return protocolError(api, "SSE data must be a JSON object")
	}
	if err := json.Unmarshal(trimmed, dst); err != nil {
		var usageErr *usageDecodeError
		if errors.As(err, &usageErr) {
			traceUsage(ctx, Usage{Invalid: true}, false, false)
		}
		return protocolError(api, "invalid SSE JSON: %v", err)
	}
	return nil
}

func sameJSON(a, b string) bool {
	// Terminal incomplete replies can repeat an identical truncated fragment.
	// Full JSON-object validity is checked only once the outcome is known.
	if a == b {
		return true
	}
	var x, y any
	dx, dy := json.NewDecoder(strings.NewReader(a)), json.NewDecoder(strings.NewReader(b))
	dx.UseNumber()
	dy.UseNumber()
	if dx.Decode(&x) != nil || dy.Decode(&y) != nil || !json.Valid([]byte(a)) || !json.Valid([]byte(b)) {
		return false
	}
	return reflect.DeepEqual(x, y)
}

func completeStream(api string, msg Message, usage Usage, done func(Message, Usage)) error {
	if isTruncatedFinishReason(msg.FinishReason) {
		// Preserve text and finish metadata, never an unfinished action.
		msg.ToolCalls = nil
		var blocks []AnthropicContentBlock
		for _, b := range msg.AnthropicContent {
			if b.Type != "tool_use" {
				blocks = append(blocks, b)
			}
		}
		msg.AnthropicContent = blocks
	} else {
		seen := map[string]bool{}
		for _, tc := range msg.ToolCalls {
			if strings.TrimSpace(tc.ID) == "" || strings.TrimSpace(tc.Function.Name) == "" {
				return protocolError(api, "tool call is missing its id or name")
			}
			if seen[tc.ID] {
				return protocolError(api, "duplicate tool call id %q", tc.ID)
			}
			seen[tc.ID] = true
			if tc.Type != "" && tc.Type != "function" {
				return protocolError(api, "unsupported tool call type %q", tc.Type)
			}
			var object map[string]json.RawMessage
			if err := json.Unmarshal([]byte(tc.Function.Arguments), &object); err != nil || object == nil {
				return protocolError(api, "tool call %q arguments must be a complete JSON object", tc.ID)
			}
		}
	}
	if done != nil {
		done(msg, usage)
	}
	return nil
}

const (
	maxSSEEventBytes  = 4 << 20
	sseScanBufSize    = 64 * 1024
	sseEventSlabSize  = 32 * 1024
	sseEventChanDepth = 64
)

var (
	sseBufPool = sync.Pool{
		New: func() any {
			b := make([]byte, sseScanBufSize)
			return &b
		},
	}
	utf8BOM        = []byte("\ufeff")
	sseDataField   = []byte("data")
	sseColonBytes  = []byte{':'}
	sseSpacePrefix = []byte{' '}
	sseNewlineByte = []byte{'\n'}
)

// Unlike ScanLines, SSE accepts CR, LF and CRLF, even across reads.
func splitSSELines() bufio.SplitFunc {
	skipLF := false
	return func(data []byte, atEOF bool) (int, []byte, error) {
		offset := 0
		if len(data) == 0 {
			return 0, nil, nil
		}
		if skipLF {
			skipLF = false
			if data[0] == '\n' {
				offset = 1
				data = data[1:]
			}
		}
		if i := bytes.IndexAny(data, "\r\n"); i >= 0 {
			skipLF = data[i] == '\r'
			return offset + i + 1, data[:i], nil
		}
		if atEOF {
			if len(data) > 0 {
				return offset + len(data), data, nil
			}
		}
		return offset, nil, nil
	}
}

// SSE data fields form one event at a blank line, with embedded newlines.
// EOF does not dispatch pending data (WHATWG event-stream interpretation).
// https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation
//
// sseScanner pumps framed SSE event payloads over a buffered channel using a
// pooled 64 KiB scanner buffer and a single reused idle timer so bursts of
// thousands of deltas avoid per-line timer allocations and channel ping-pong.
type sseScanner struct {
	events   chan []byte
	errs     chan error
	stop     chan struct{}
	once     sync.Once
	idle     time.Duration
	model    string
	api      string
	timer    *time.Timer
	lastData atomic.Int64
}

func newSSEScanner(body io.Reader, idle time.Duration, model, api string) *sseScanner {
	s := &sseScanner{
		events: make(chan []byte, sseEventChanDepth),
		errs:   make(chan error, 1),
		stop:   make(chan struct{}),
		idle:   idle,
		model:  model,
		api:    api,
	}
	go s.pump(body)
	return s
}

func (s *sseScanner) pump(body io.Reader) {
	bufPtr := sseBufPool.Get().(*[]byte)
	defer sseBufPool.Put(bufPtr)
	defer close(s.events)

	sc := bufio.NewScanner(body)
	sc.Buffer(*bufPtr, maxSSEEventBytes)
	sc.Split(splitSSELines())

	var dataBuf []byte
	var slab []byte
	hasData := false
	first := true

	copyEvent := func(src []byte) []byte {
		n := len(src)
		if n == 0 {
			return []byte{}
		}
		if n > 4096 {
			out := make([]byte, n)
			copy(out, src)
			return out
		}
		if len(slab) < n {
			slab = make([]byte, sseEventSlabSize)
		}
		out := slab[:n:n]
		copy(out, src)
		slab = slab[n:]
		return out
	}

	for sc.Scan() {
		line := sc.Bytes()
		if first {
			line = bytes.TrimPrefix(line, utf8BOM)
			first = false
		}
		if len(line) == 0 {
			if hasData {
				ev := copyEvent(bytes.TrimSuffix(dataBuf, sseNewlineByte))
				dataBuf = dataBuf[:0]
				hasData = false
				select {
				case s.events <- ev:
				case <-s.stop:
					return
				}
			}
			continue
		}
		field, value, _ := bytes.Cut(line, sseColonBytes)
		if !bytes.Equal(field, sseDataField) {
			// Heartbeat comments and non-data fields do not reset the idle deadline.
			continue
		}
		if s.idle > 0 && len(s.events) == 0 {
			s.lastData.Store(time.Now().UnixNano())
		}
		value = bytes.TrimPrefix(value, sseSpacePrefix)
		if len(dataBuf)+len(value)+1 > maxSSEEventBytes {
			s.errs <- protocolError(s.api, "SSE event exceeds %d-byte limit", maxSSEEventBytes)
			return
		}
		dataBuf = append(dataBuf, value...)
		dataBuf = append(dataBuf, '\n')
		hasData = true
	}
	if err := sc.Err(); err != nil {
		if errors.Is(err, bufio.ErrTooLong) {
			s.errs <- protocolError(s.api, "SSE line exceeds size limit")
			return
		}
		s.errs <- err
		return
	}
	if hasData {
		s.errs <- protocolError(s.api, "stream ended inside an SSE event")
		return
	}
	s.errs <- nil
}

// close stops the pump goroutine and releases the reused idle timer.
// Safe to call more than once.
func (s *sseScanner) close() {
	s.once.Do(func() {
		close(s.stop)
		if s.timer != nil {
			s.timer.Stop()
		}
	})
}

func (s *sseScanner) terminalErr() error {
	select {
	case err := <-s.errs:
		return err
	default:
		return nil
	}
}

// nextBytes returns the next SSE event payload as an immutable byte slice.
func (s *sseScanner) nextBytes() ([]byte, bool, error) {
	if s.idle <= 0 {
		ev, open := <-s.events
		if !open {
			return nil, false, s.terminalErr()
		}
		return ev, true, nil
	}
	// Fast path: an event is already buffered, so skip timer Reset/Stop.
	select {
	case ev, open := <-s.events:
		if !open {
			return nil, false, s.terminalErr()
		}
		return ev, true, nil
	default:
	}
	if s.timer == nil {
		s.timer = time.NewTimer(s.idle)
	} else {
		s.timer.Reset(s.idle)
	}
	for {
		select {
		case ev, open := <-s.events:
			s.timer.Stop()
			if !open {
				return nil, false, s.terminalErr()
			}
			return ev, true, nil
		case <-s.timer.C:
			if last := s.lastData.Load(); last != 0 {
				if elapsed := time.Since(time.Unix(0, last)); elapsed < s.idle {
					s.timer.Reset(s.idle - elapsed)
					continue
				}
			}
			return nil, false, fmt.Errorf("%w: no stream data for %s from model %q", ErrIdleTimeout, s.idle, s.model)
		}
	}
}

// next returns the next SSE event payload as a string.
func (s *sseScanner) next() (string, bool, error) {
	b, ok, err := s.nextBytes()
	if !ok {
		return "", false, err
	}
	return string(b), true, nil
}

var (
	sseDoneMarker = []byte("[DONE]")
	errStopSSE    = errors.New("stop sse")
)

func (c *Client) scanSSE(body io.Reader, mode string, onEvent func(data []byte) error) (bool, error) {
	lines := newSSEScanner(body, c.idleTimeout(), c.Model, mode)
	defer lines.close()
	for {
		data, ok, scanErr := lines.nextBytes()
		if !ok {
			return false, scanErr
		}
		data = bytes.TrimSpace(data)
		if bytes.Equal(data, sseDoneMarker) {
			return true, nil
		}
		if err := streamProviderError(mode, data); err != nil {
			return false, err
		}
		if err := onEvent(data); err != nil {
			if errors.Is(err, errStopSSE) {
				return false, nil
			}
			return false, err
		}
	}
}

// decodeTypedEvent decodes a typed SSE event in a single pass into dst.
// When a direct unmarshal hits a *json.UnmarshalTypeError, it falls back to
// reading only {"type":...} so unknown provider extension events that reuse a
// known field name with a different JSON type are ignored cleanly.
func decodeTypedEvent(ctx context.Context, mode string, data []byte, allowed map[string]bool, dst any, evType *string) (bool, error) {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return false, protocolError(mode, "SSE data must be a JSON object")
	}
	if err := json.Unmarshal(trimmed, dst); err != nil {
		var typeErr *json.UnmarshalTypeError
		if errors.As(err, &typeErr) {
			var envelope struct {
				Type string `json:"type"`
			}
			if json.Unmarshal(trimmed, &envelope) == nil && envelope.Type != "" && !allowed[envelope.Type] {
				return false, nil
			}
		}
		var usageErr *usageDecodeError
		if errors.As(err, &usageErr) {
			traceUsage(ctx, Usage{Invalid: true}, false, false)
		}
		return false, protocolError(mode, "invalid SSE JSON: %v", err)
	}
	if *evType == "" {
		return false, protocolError(mode, "missing event type")
	}
	if !allowed[*evType] {
		return false, nil
	}
	return true, nil
}
