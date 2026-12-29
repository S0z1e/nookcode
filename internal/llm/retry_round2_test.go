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

func TestRetryableSkipsQuotaAndConnectionRefused(t *testing.T) {
	notRetryable := []error{
		&APIError{StatusCode: 429, Status: "429 Too Many Requests", Body: `{"error":{"code":"insufficient_quota","message":"exceeded"}}`},
		&APIError{StatusCode: 429, Status: "429", Body: "Credit balance is too low"},
		&APIError{StatusCode: 429, Status: "429", Body: "You have reached your usage limit"},
		&APIError{StatusCode: 429, Status: "429", Body: "额度已用完"},
		&APIError{StatusCode: 400, Status: "400", Body: "insufficient_quota"},
		fmt.Errorf("dial tcp: %w", syscall.ECONNREFUSED),
		&url.Error{Op: "Post", URL: "http://127.0.0.1:1/v1", Err: syscall.ECONNREFUSED},
	}
	for i, err := range notRetryable {
		if IsRetryable(err) {
			t.Errorf("case %d should not be retryable: %v", i, err)
		}
	}

	retryable := []error{
		&APIError{StatusCode: 429, Status: "429", Body: "slow down"},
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
}
