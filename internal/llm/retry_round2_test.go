package llm

import (
	"fmt"
	"net"
	"net/http"
	"net/url"
	"syscall"
	"testing"
	"time"
)

func TestRetryableSkipsQuotaButRetriesRefusedOnce(t *testing.T) {
	notRetryable := []error{
		&APIError{StatusCode: 429, Status: "429 Too Many Requests", Body: `{"error":{"code":"insufficient_quota","message":"exceeded"}}`},
		&APIError{StatusCode: 429, Status: "429", Body: "Credit balance is too low"},
		&APIError{StatusCode: 429, Status: "429", Body: "额度已用完"},
		&APIError{StatusCode: 400, Status: "400", Body: "insufficient_quota"},
		&StreamError{API: "chat", Code: "insufficient_quota", Message: "exceeded", StatusCode: 429},
		// In-stream errors usually carry no status_code; type
		// rate_limit_error alone would look retryable, so the quota gate
		// must still catch the code.
		&StreamError{API: "chat", Type: "rate_limit_error", Code: "insufficient_quota", Message: "exceeded"},
		&StreamError{API: "chat", Type: "rate_limit_error", Message: "Credit balance is too low"},
		// JSON unicode escapes must not bypass the quota gate: some
		// providers escape underscores or all non-ASCII text.
		&APIError{StatusCode: 429, Status: "429", Body: `{"error":{"code":"insufficient\u005fquota","message":"exceeded"}}`},
		&APIError{StatusCode: 429, Status: "429", Body: `{"error":{"message":"\u4f59\u989d\u4e0d\u8db3"}}`},
		&StreamError{API: "chat", Type: "rate_limit_error", Code: `insufficient\u005fquota`, Message: "exceeded"},
		// Variant hard-quota codes.
		&APIError{StatusCode: 429, Status: "429", Body: `{"error":{"code":"insufficient-quota"}}`},
		&APIError{StatusCode: 403, Status: "403", Body: `{"error":{"code":"billing_hard_limit_reached"}}`},
	}
	for i, err := range notRetryable {
		if IsRetryable(err) {
			t.Errorf("case %d should not be retryable: %v", i, err)
		}
	}

	retryable := []error{
		&APIError{StatusCode: 429, Status: "429", Body: "slow down"},
		// Per-window usage caps are transient and often carry Retry-After;
		// they must not be mistaken for hard quota exhaustion.
		&APIError{StatusCode: 429, Status: "429", Body: "You have reached your usage limit", RetryAfter: 30 * time.Second},
		// Quota wording on a gateway 5xx is not hard quota either.
		&APIError{StatusCode: 503, Status: "503", Body: "upstream said insufficient_quota"},
		&StreamError{API: "chat", Type: "server_error", Code: "insufficient_quota", Message: "upstream", StatusCode: 503},
		// Refused dials are retryable; agent.streamStep caps them at one retry.
		fmt.Errorf("dial tcp: %w", syscall.ECONNREFUSED),
		&url.Error{Op: "Post", URL: "http://127.0.0.1:1/v1", Err: syscall.ECONNREFUSED},
		ConnectionRefusedTransportError("dial tcp: connection refused"),
		&APIError{StatusCode: 429, Status: "429", Body: "quota exceeded"}, // Gemini RESOURCE_EXHAUSTED per-minute quota
		&APIError{StatusCode: 503, Status: "503", Body: "service unavailable"},
		// macOS reports a brief offline period as "no such host" with
		// IsNotFound, so DNS not-found stays retryable; streamStep bounds it.
		&url.Error{Op: "dial", URL: "http://nonexistent.invalid", Err: &net.DNSError{Err: "no such host", IsNotFound: true}},
		DNSNotFoundTransportError("lookup nonexistent.invalid: no such host"),
		RetryableTransportError("dial tcp: i/o timeout"),
	}
	for i, err := range retryable {
		if !IsRetryable(err) {
			t.Errorf("transient case %d should stay retryable: %v", i, err)
		}
	}
}

func TestIsDNSNotFound(t *testing.T) {
	notFound := []error{
		&net.DNSError{Err: "no such host", Name: "nonexistent.invalid", IsNotFound: true},
		&url.Error{Op: "Post", URL: "https://nonexistent.invalid/v1", Err: &net.DNSError{Err: "no such host", IsNotFound: true}},
		fmt.Errorf("wrap: %w", DNSNotFoundTransportError("lookup nonexistent.invalid: no such host")),
	}
	for i, err := range notFound {
		if !IsDNSNotFound(err) {
			t.Errorf("case %d should be DNS not-found: %v", i, err)
		}
	}
	other := []error{
		nil,
		&net.DNSError{Err: "i/o timeout", IsTimeout: true},
		&APIError{StatusCode: 503, Status: "503", Body: "no such host"},
		RetryableTransportError("dial tcp: connection refused"),
		fmt.Errorf("plain error"),
	}
	for i, err := range other {
		if IsDNSNotFound(err) {
			t.Errorf("case %d should not be DNS not-found: %v", i, err)
		}
	}
}

func TestRetryAfterHeadersAndMaxBackoff(t *testing.T) {
	h := http.Header{}
	h.Set("Retry-After", "3")
	h.Set("retry-after-ms", "4500")
	if got := retryAfterHeaders(h); got != 4500*time.Millisecond {
		t.Fatalf("retryAfterHeaders max = %v, want 4.5s", got)
	}
	h2 := http.Header{}
	h2.Set("retry-after-ms", "2500")
	if got := retryAfterHeaders(h2); got != 2500*time.Millisecond {
		t.Fatalf("retry-after-ms alone = %v, want 2.5s", got)
	}
	// Absurd hints clamp instead of overflowing Duration.
	if got := parseRetryAfterMS("999999999999999999"); got != maxRetryAfterHint {
		t.Fatalf("parseRetryAfterMS overflow = %v, want clamp %v", got, maxRetryAfterHint)
	}
	if got := parseRetryAfter("999999999999999999"); got != maxRetryAfterHint {
		t.Fatalf("parseRetryAfter overflow = %v, want clamp %v", got, maxRetryAfterHint)
	}
	// Beyond int64 entirely: ParseInt reports ErrRange, still clamp.
	if got := parseRetryAfterMS("99999999999999999999999"); got != maxRetryAfterHint {
		t.Fatalf("parseRetryAfterMS int64 overflow = %v, want clamp %v", got, maxRetryAfterHint)
	}
	if got := parseRetryAfter("99999999999999999999999"); got != maxRetryAfterHint {
		t.Fatalf("parseRetryAfter int64 overflow = %v, want clamp %v", got, maxRetryAfterHint)
	}
	if got := parseRetryAfter("-99999999999999999999999"); got != 0 {
		t.Fatalf("parseRetryAfter negative overflow = %v, want 0", got)
	}
	if got := parseRetryAfterMS("-99999999999999999999999"); got != 0 {
		t.Fatalf("parseRetryAfterMS negative overflow = %v, want 0", got)
	}
}
