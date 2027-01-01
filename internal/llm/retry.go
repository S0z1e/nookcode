package llm

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	"nook/internal/textutil"
)

// APIError is a non-2xx response from the LLM provider. It carries
// the status code (for the retry decision) and the Retry-After
// header (for the backoff), while its Error string is identical to
// the plain error doPostHeaders used to return, so logs and existing
// error strings do not change.
type APIError struct {
	StatusCode int
	Status     string // e.g. "403 Forbidden"
	Body       string // response body, trimmed, capped by the caller
	RetryAfter time.Duration
}

// maxAPIErrorBodyBytes bounds how much of a non-2xx response body is kept
// for classification. It used to be 4KiB, which let a quota needle placed
// after a long preamble escape the quota gate and burn the retry budget;
// 64KiB still bounds memory while covering realistic provider payloads.
// Error() truncates for display so logs do not carry the whole body.
const maxAPIErrorBodyBytes = 64 << 10

func (e *APIError) Error() string {
	body := e.Body
	if len(body) > 4<<10 {
		body = textutil.Prefix(body, 4<<10) + "…(truncated)"
	}
	return fmt.Sprintf("LLM API %s: %s", e.Status, body)
}

// RetryableTransportError retains a supervisor transport's retry decision
// when its concrete network error cannot cross the investigation pipe.
type RetryableTransportError string

func (e RetryableTransportError) Error() string { return string(e) }

// DNSNotFoundTransportError retains a supervisor transport's DNS not-found
// classification when its concrete net.DNSError cannot cross the investigation
// pipe. agent.streamStep gives it the same bounded retry budget as a direct
// net.DNSError.
type DNSNotFoundTransportError string

func (e DNSNotFoundTransportError) Error() string { return string(e) }

// ConnectionRefusedTransportError retains a supervisor transport's
// connection-refused classification across the investigation pipe, so the
// worker applies the same one-retry budget as a direct refused dial.
type ConnectionRefusedTransportError string

func (e ConnectionRefusedTransportError) Error() string { return string(e) }

// IsDNSNotFound reports whether err is a name-resolution failure for a host
// that does not exist (NXDOMAIN / "no such host"). It is retried with a small
// bounded budget rather than failing fast: on macOS a brief offline period
// (Wi-Fi switch, VPN reconnect, wake from sleep) surfaces as
// net.DNSError{IsNotFound: true} too.
func IsDNSNotFound(err error) bool {
	if err == nil {
		return false
	}
	var dnsErr *net.DNSError
	if errors.As(err, &dnsErr) && dnsErr.IsNotFound {
		return true
	}
	var transport DNSNotFoundTransportError
	return errors.As(err, &transport)
}

// IsDNSFailure reports any name-resolution failure, not only NXDOMAIN.
// Temporary resolver failures (SERVFAIL, resolver timeout) can recover, so
// they stay retryable, but agent.streamStep bounds them with the same small
// budget as not-found instead of the full attempt budget: a broken resolver
// configuration will not fix itself inside one step.
func IsDNSFailure(err error) bool {
	if err == nil {
		return false
	}
	var dnsErr *net.DNSError
	if errors.As(err, &dnsErr) {
		return true
	}
	var transport DNSNotFoundTransportError
	return errors.As(err, &transport)
}

// isPermanentTransportError identifies transport failures that retrying
// cannot fix: TLS certificate/hostname verification, a peer that does not
// speak TLS, TLS alerts, and malformed/unsupported URLs. These used to fall
// into the blanket url.Error/net.Error retryable bucket and burn the whole
// attempt budget on a dead key equivalent. Classification is by typed
// error only, never message text, except the stdlib's untyped
// "unsupported protocol scheme" url.Error.
func isPermanentTransportError(err error) bool {
	var hostErr x509.HostnameError
	var authErr x509.UnknownAuthorityError
	var invalidErr x509.CertificateInvalidError
	var constraintErr x509.ConstraintViolationError
	var insecureErr x509.InsecureAlgorithmError
	var rootsErr x509.SystemRootsError
	var unhandledErr x509.UnhandledCriticalExtension
	var verifyErr *tls.CertificateVerificationError
	var recordErr tls.RecordHeaderError
	var alertErr tls.AlertError
	var escapeErr url.EscapeError
	var invalidHostErr url.InvalidHostError
	if errors.As(err, &hostErr) || errors.As(err, &authErr) ||
		errors.As(err, &invalidErr) || errors.As(err, &constraintErr) ||
		errors.As(err, &insecureErr) || errors.As(err, &rootsErr) ||
		errors.As(err, &unhandledErr) || errors.As(err, &verifyErr) ||
		errors.As(err, &recordErr) || errors.As(err, &alertErr) ||
		errors.As(err, &escapeErr) || errors.As(err, &invalidHostErr) {
		return true
	}
	var urlErr *url.Error
	if errors.As(err, &urlErr) && urlErr.Err != nil &&
		strings.HasPrefix(urlErr.Err.Error(), "unsupported protocol scheme") {
		return true
	}
	return false
}

// maxRetryAfterHint clamps provider retry hints before they are converted
// to a Duration, so an absurd header value cannot overflow into a negative
// or tiny delay. The effective sleep is capped much lower (60s) by the
// caller's backoff; this only keeps the parsed hint sane.
const maxRetryAfterHint = 10 * time.Minute

// parseRetryAfter reads a Retry-After header as either delta-seconds or an
// RFC 7231 HTTP-date. Past dates and unparsable values return zero duration.
func parseRetryAfter(h string) time.Duration {
	h = strings.TrimSpace(h)
	if h == "" {
		return 0
	}
	if n, err := strconv.ParseInt(h, 10, 64); err == nil {
		if n < 0 {
			return 0
		}
		if n > int64(maxRetryAfterHint/time.Second) {
			return maxRetryAfterHint
		}
		return time.Duration(n) * time.Second
	} else if errors.Is(err, strconv.ErrRange) && !strings.HasPrefix(h, "-") {
		// A positive integer too large for int64 is still a huge hint,
		// not an unparsable one: clamp it like any other absurd value.
		return maxRetryAfterHint
	}
	if t, err := http.ParseTime(h); err == nil {
		d := time.Until(t)
		if d < 0 {
			return 0
		}
		return min(d, maxRetryAfterHint)
	}
	return 0
}

func parseRetryAfterMS(h string) time.Duration {
	h = strings.TrimSpace(h)
	if h == "" {
		return 0
	}
	n, err := strconv.ParseInt(h, 10, 64)
	if err != nil {
		if errors.Is(err, strconv.ErrRange) && !strings.HasPrefix(h, "-") {
			return maxRetryAfterHint
		}
		return 0
	}
	if n <= 0 {
		return 0
	}
	if n > int64(maxRetryAfterHint/time.Millisecond) {
		return maxRetryAfterHint
	}
	return time.Duration(n) * time.Millisecond
}

// retryAfterHeaders combines Retry-After (seconds or HTTP date) with
// retry-after-ms, taking the larger positive hint.
func retryAfterHeaders(h http.Header) time.Duration {
	d := parseRetryAfter(h.Get("Retry-After"))
	if ms := parseRetryAfterMS(h.Get("retry-after-ms")); ms > d {
		d = ms
	}
	return d
}

// isQuotaExhausted identifies hard quota/billing exhaustion (as opposed to a
// transient per-minute rate limit), which retrying cannot fix. Matching is
// restricted to typed provider errors with a status that hard quota is
// actually reported with: substring-matching any error text killed
// transient 429s whose body mentioned a per-window "usage limit" (often
// sent with Retry-After), and gateway 5xx bodies quoting upstream quota
// wording. "usage limit" is deliberately not a needle for the same reason.
// In-stream errors usually carry no status_code (StatusCode 0) — e.g. type
// rate_limit_error with code insufficient_quota — so a status-less
// StreamError still matches; an explicit 5xx status does not. Keeping this
// in the quota gate covers every needle, instead of duplicating quota codes
// in StreamError.retryable.
var quotaNeedles = []string{
	"insufficient_quota", "insufficient-quota", "insufficient quota",
	"billing_hard_limit_reached", "credit balance",
	"insufficient balance",
	"额度已用完", "额度不足", "余额不足",
}

// providerErrorFields is the structured part of a provider error payload:
// {"error": {"code": ..., "type": ..., "message": ...}} (OpenAI/Anthropic),
// {"error": {"status": ..., "message": ...}} (Gemini), or the same fields at
// top level. Code may be numeric in some payloads; it is kept as text.
type providerErrorFields struct {
	Code, Type, Message string
}

func parseProviderErrorFields(body string) (providerErrorFields, bool) {
	var raw struct {
		Error   json.RawMessage `json:"error"`
		Code    json.RawMessage `json:"code"`
		Type    string          `json:"type"`
		Status  string          `json:"status"`
		Message string          `json:"message"`
	}
	if json.Unmarshal([]byte(body), &raw) != nil {
		return providerErrorFields{}, false
	}
	fields := providerErrorFields{Type: raw.Type, Message: raw.Message}
	if fields.Type == "" {
		fields.Type = raw.Status
	}
	fields.Code = rawCodeText(raw.Code)
	if len(raw.Error) > 0 {
		var inner struct {
			Code    json.RawMessage `json:"code"`
			Type    string          `json:"type"`
			Status  string          `json:"status"`
			Message string          `json:"message"`
		}
		if json.Unmarshal(raw.Error, &inner) == nil {
			if c := rawCodeText(inner.Code); c != "" {
				fields.Code = c
			}
			if inner.Type != "" {
				fields.Type = inner.Type
			} else if inner.Status != "" && fields.Type == "" {
				fields.Type = inner.Status
			}
			if inner.Message != "" {
				fields.Message = inner.Message
			}
		} else {
			var msg string
			if json.Unmarshal(raw.Error, &msg) == nil && fields.Message == "" {
				fields.Message = msg
			}
		}
	}
	if fields.Code == "" && fields.Type == "" && fields.Message == "" {
		return providerErrorFields{}, false
	}
	return fields, true
}

func rawCodeText(raw json.RawMessage) string {
	if len(raw) == 0 || string(raw) == "null" {
		return ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	return string(raw)
}

// quotaFieldMatch reports whether a structured code/type value itself names
// hard quota exhaustion.
func quotaFieldMatch(value string) bool {
	value = normalizeQuotaText(strings.TrimSpace(value))
	for _, needle := range quotaNeedles {
		if value == needle {
			return true
		}
	}
	return false
}

// containsQuotaNeedle is the substring fallback for unstructured text. An
// occurrence immediately negated ("not insufficient_quota, just slow
// down") does not count; a later unnegated occurrence still does.
func containsQuotaNeedle(text string) bool {
	text = normalizeQuotaText(text)
	for _, needle := range quotaNeedles {
		for start := 0; ; {
			i := strings.Index(text[start:], needle)
			if i < 0 {
				break
			}
			i += start
			if !negatedAt(text, i) {
				return true
			}
			start = i + len(needle)
		}
	}
	return false
}

func negatedAt(text string, i int) bool {
	window := text[max(0, i-24):i]
	for _, neg := range []string{"not ", "n't ", "no ", "never ", "isnt ", "isn't ", "不是", "并非", "並非"} {
		if strings.Contains(window, neg) {
			return true
		}
	}
	return false
}

func isQuotaExhausted(err error) bool {
	if err == nil {
		return false
	}
	var status int
	var fields providerErrorFields
	var structured bool
	var rawText string
	var api *APIError
	var stream *StreamError
	switch {
	case errors.As(err, &api):
		status, rawText = api.StatusCode, api.Body
		fields, structured = parseProviderErrorFields(api.Body)
	case errors.As(err, &stream):
		status = stream.StatusCode
		fields = providerErrorFields{Code: stream.Code, Type: stream.Type, Message: stream.Message}
		structured = fields.Code != "" || fields.Type != ""
		rawText = stream.Message
	default:
		return false
	}
	switch status {
	case 400, 402, 403, 429:
	case 0:
		if stream == nil {
			return false
		}
	default:
		return false
	}
	if structured {
		if quotaFieldMatch(fields.Code) || quotaFieldMatch(fields.Type) {
			return true
		}
		// A structured non-quota code is authoritative: a transient
		// rate_limit_exceeded whose message merely quotes or negates
		// quota wording must not be killed. With no code, the message
		// is all there is (e.g. type rate_limit_error + "Credit
		// balance is too low"), so fall through to the needle scan.
		if strings.TrimSpace(fields.Code) != "" {
			return false
		}
		return containsQuotaNeedle(fields.Message)
	}
	return containsQuotaNeedle(rawText)
}

// isAuthFailure identifies a dead key / permission rejection on a 403.
// Ordinary 403s stay retryable (gateway/WAF waves recover, and a
// Retry-After hint means the provider itself asked for a retry), but a
// structured authentication/permission code or explicit auth wording will
// not heal inside a backoff window. 401 is already never retryable.
func isAuthFailure(api *APIError) bool {
	if api.StatusCode != 403 || api.RetryAfter > 0 {
		return false
	}
	fields, structured := parseProviderErrorFields(api.Body)
	if structured {
		for _, v := range []string{fields.Code, fields.Type} {
			switch normalizeQuotaText(strings.TrimSpace(v)) {
			case "invalid_api_key", "invalid-api-key", "authentication_error",
				"permission_error", "unauthorized", "unauthenticated",
				"permission_denied", "access_denied", "forbidden":
				return true
			}
		}
		if strings.TrimSpace(fields.Code) != "" {
			return false
		}
	}
	text := normalizeQuotaText(api.Body)
	for _, needle := range []string{
		"invalid api key", "incorrect api key", "invalid_api_key",
		"authentication failed", "authentication_error", "unauthorized",
		"permission denied", "access denied", "permission_error",
	} {
		if strings.Contains(text, needle) {
			return true
		}
	}
	return false
}

// normalizeQuotaText lower-cases provider error text and decodes JSON
// \uXXXX escapes before needle matching. Some providers' JSON encoders
// escape underscores or all non-ASCII text (e.g. "insufficient\u005fquota"
// or "\u4f59\u989d\u4e0d\u8db3"); matching the raw body would miss those
// hard-quota errors and burn the whole retry budget. Invalid escapes are
// left as-is.
func normalizeQuotaText(text string) string {
	text = strings.ToLower(text)
	if !strings.Contains(text, `\u`) {
		return text
	}
	var b strings.Builder
	b.Grow(len(text))
	for i := 0; i < len(text); {
		if text[i] == '\\' && i+6 <= len(text) && text[i+1] == 'u' {
			if n, err := strconv.ParseUint(text[i+2:i+6], 16, 32); err == nil {
				r := rune(n)
				i += 6
				// Combine a UTF-16 surrogate pair when present.
				if n >= 0xd800 && n <= 0xdbff && i+6 <= len(text) && text[i] == '\\' && text[i+1] == 'u' {
					if lo, err := strconv.ParseUint(text[i+2:i+6], 16, 32); err == nil && lo >= 0xdc00 && lo <= 0xdfff {
						r = 0x10000 + (rune(n)-0xd800)<<10 + (rune(lo) - 0xdc00)
						i += 6
					}
				}
				b.WriteRune(r)
				continue
			}
		}
		b.WriteByte(text[i])
		i++
	}
	return b.String()
}

// IsRetryable reports whether a failed LLM call is worth retrying:
// a transient provider failure, not a bad request or a dead key.
// Context errors are never retryable: a cancelled turn must end,
// not loop. Whether a retryable error is actually retried is the
// caller's decision: agent.streamStep replays a cut-off stream
// only after emitting a step_discard event (so renderers drop the
// partial output first), and never replays a completed message.
func IsRetryable(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	// Quota exhaustion does not recover within a backoff window. A refused
	// TCP port usually does not either (e.g. local proxy not started), but a
	// provider restart or proxy auto-start race recovers in seconds, so
	// refusal is retryable and agent.streamStep caps it at one retry.
	// Refusal is classified from transport errors only: a gateway 502/503
	// response body that mentions "connection refused" is still a transient
	// API error. DNS "no such host" is retryable (see IsDNSNotFound);
	// agent.streamStep caps its attempts too.
	if isQuotaExhausted(err) {
		return false
	}
	if IsConnectionRefused(err) {
		return true
	}
	var runaway *RunawayToolInputError
	var reasoning *ReasoningLoopError
	if errors.As(err, &runaway) || errors.As(err, &reasoning) {
		return false
	}
	var dnsNotFound DNSNotFoundTransportError
	if errors.As(err, &dnsNotFound) {
		return true
	}
	var transport RetryableTransportError
	if errors.As(err, &transport) {
		return true
	}
	// An idle stream is a cut-off, not a cancellation: the model
	// stopped sending data, and replaying the call may succeed (a
	// silent gateway stall is transient, like the 403 waves). The
	// total timeout (context.DeadlineExceeded above) stays
	// non-retryable.
	if errors.Is(err, ErrIdleTimeout) {
		return true
	}
	var protocol *ProtocolError
	if errors.As(err, &protocol) {
		return true
	}
	var stream *StreamError
	if errors.As(err, &stream) {
		return stream.retryable()
	}
	var api *APIError
	if errors.As(err, &api) {
		if isAuthFailure(api) {
			return false
		}
		switch api.StatusCode {
		case 403, 408, 429, 500, 502, 503, 504, 529:
			return true
		}
		return false
	}
	if isPermanentTransportError(err) {
		return false
	}
	var urlErr *url.Error
	if errors.As(err, &urlErr) {
		return true
	}
	var netErr net.Error
	if errors.As(err, &netErr) {
		return true
	}
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return true
	}
	if strings.HasPrefix(err.Error(), "stream ended without") {
		return true
	}
	return false
}

// RetryAfter returns the Retry-After delay carried by an APIError,
// or 0 when the error carries none.
func RetryAfter(err error) time.Duration {
	var api *APIError
	if errors.As(err, &api) {
		return api.RetryAfter
	}
	return 0
}

// IsContextLengthExceeded reports whether the provider rejected the request
// because the prompt exceeded the model's context window. Callers can treat
// this as a reactive trigger for emergency compaction before retrying.
func IsContextLengthExceeded(err error) bool {
	if err == nil {
		return false
	}
	var text string
	var api *APIError
	if errors.As(err, &api) {
		if api.StatusCode != 400 && api.StatusCode != 413 {
			return false
		}
		text = strings.ToLower(api.Body)
	} else {
		var stream *StreamError
		if !errors.As(err, &stream) {
			return false
		}
		text = strings.ToLower(stream.Code + " " + stream.Message)
	}
	for _, needle := range []string{
		"context_length_exceeded",
		"maximum context length",
		"prompt is too long",
		"input is too long",
		"too many tokens",
		"exceeds the maximum number of tokens",
		"request_too_large",
		"context window",
	} {
		if strings.Contains(text, needle) {
			return true
		}
	}
	return false
}
