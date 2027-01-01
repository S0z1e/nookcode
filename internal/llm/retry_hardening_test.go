package llm

import (
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

func TestPermanentTransportErrorsNotRetryable(t *testing.T) {
	wrap := func(err error) error {
		return &url.Error{Op: "Post", URL: "https://api.example.invalid/v1", Err: err}
	}
	cases := []error{
		wrap(x509.HostnameError{Host: "api.example.invalid"}),
		wrap(x509.UnknownAuthorityError{}),
		wrap(x509.CertificateInvalidError{Reason: x509.Expired}),
		wrap(&tls.CertificateVerificationError{Err: x509.UnknownAuthorityError{}}),
		wrap(tls.RecordHeaderError{Msg: "first record does not look like a TLS handshake"}),
		wrap(tls.AlertError(40)),
		&url.Error{Op: "Post", URL: "ftp://example.invalid/v1", Err: errors.New("unsupported protocol scheme \"ftp\"")},
		wrap(url.InvalidHostError("bad host")),
		fmt.Errorf("dial: %w", x509.HostnameError{Host: "x"}),
	}
	for i, err := range cases {
		if IsRetryable(err) {
			t.Errorf("case %d should not be retryable: %v", i, err)
		}
	}
	// Ordinary transport failures stay retryable.
	if !IsRetryable(wrap(errors.New("connection reset by peer"))) {
		t.Error("connection reset should stay retryable")
	}
}

func TestDNSFailureClassification(t *testing.T) {
	temporary := &url.Error{Op: "Post", URL: "https://api.example.invalid/v1",
		Err: &net.DNSError{Err: "server misbehaving", IsTemporary: true}}
	if !IsDNSFailure(temporary) || IsDNSNotFound(temporary) {
		t.Fatalf("temporary DNS: failure=%v notFound=%v", IsDNSFailure(temporary), IsDNSNotFound(temporary))
	}
	if !IsRetryable(temporary) {
		t.Error("temporary DNS failure should stay retryable (bounded by step budget)")
	}
	if IsDNSFailure(errors.New("boom")) || IsDNSFailure(nil) {
		t.Error("non-DNS errors must not classify as DNS failure")
	}
}

func TestAuth403FailsFastOrdinary403Retries(t *testing.T) {
	notRetryable := []*APIError{
		{StatusCode: 403, Status: "403", Body: `{"error":{"code":"invalid_api_key","message":"bad key"}}`},
		{StatusCode: 403, Status: "403", Body: `{"error":{"type":"authentication_error","message":"invalid x-api-key"}}`},
		{StatusCode: 403, Status: "403", Body: `{"error":{"status":"PERMISSION_DENIED","message":"denied"}}`},
		{StatusCode: 403, Status: "403", Body: "Invalid API key provided"},
		{StatusCode: 403, Status: "403", Body: "RBAC: access denied"},
		{StatusCode: 401, Status: "401", Body: "anything"},
	}
	for i, err := range notRetryable {
		if IsRetryable(err) {
			t.Errorf("auth case %d should not be retryable: %v", i, err)
		}
	}
	retryable := []*APIError{
		{StatusCode: 403, Status: "403", Body: "RBAC"},
		{StatusCode: 403, Status: "403", Body: "temporarily blocked by gateway"},
		// Provider explicitly asked for a retry: honour it even with
		// auth-shaped wording.
		{StatusCode: 403, Status: "403", Body: "access denied, slow down", RetryAfter: 5 * time.Second},
		// Structured non-auth code is authoritative over message wording.
		{StatusCode: 403, Status: "403", Body: `{"error":{"code":"rate_limit_exceeded","message":"not an unauthorized request"}}`},
	}
	for i, err := range retryable {
		if !IsRetryable(err) {
			t.Errorf("transient 403 case %d should stay retryable: %v", i, err)
		}
	}
}

func TestQuotaStructuredCodeBeatsNegatedMessage(t *testing.T) {
	retryable := []error{
		&APIError{StatusCode: 429, Status: "429", Body: `{"error":{"code":"rate_limit_exceeded","message":"not insufficient_quota, just slow down"}}`},
		&APIError{StatusCode: 429, Status: "429", Body: "not insufficient_quota, just slow down"},
		&StreamError{API: "chat", Type: "overloaded_error", Code: "overloaded", Message: "upstream said insufficient balance", StatusCode: 429},
		&StreamError{API: "chat", Type: "rate_limit_error", Code: "rate_limit_exceeded", Message: "insufficient_quota is not the issue"},
	}
	for i, err := range retryable {
		if IsRetryable(err) == false {
			t.Errorf("negated/quoted quota case %d should stay retryable: %v", i, err)
		}
	}
	notRetryable := []error{
		&APIError{StatusCode: 429, Status: "429", Body: `{"error":{"code":"insufficient_quota","message":"not a rate limit"}}`},
		&APIError{StatusCode: 429, Status: "429", Body: "insufficient_quota: not recoverable"},
		// Negated first occurrence, real second occurrence.
		&APIError{StatusCode: 429, Status: "429", Body: "not insufficient_quota yesterday; now insufficient_quota for real"},
		&StreamError{API: "chat", Type: "rate_limit_error", Message: "Credit balance is too low"},
	}
	for i, err := range notRetryable {
		if IsRetryable(err) {
			t.Errorf("hard quota case %d should not be retryable: %v", i, err)
		}
	}
}

func TestErrorBodyCapCoversLateQuotaNeedle(t *testing.T) {
	body := strings.Repeat("x", 8<<10) + ` {"error":{"code":"insufficient_quota"}}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusTooManyRequests)
		fmt.Fprint(w, body)
	}))
	defer srv.Close()
	client := &Client{BaseURL: srv.URL, APIKey: "fake", Model: "test"}
	_, _, err := client.Chat(t.Context(), []Message{{Role: "user", Content: "hi"}}, nil, nil)
	if err == nil {
		t.Fatal("expected API error")
	}
	if IsRetryable(err) {
		t.Fatalf("quota needle past 4KiB should still fail fast: %v", err)
	}
	if len(err.Error()) > 5<<10 {
		t.Fatalf("error string should truncate body for display, got %d bytes", len(err.Error()))
	}
}

func TestAPIErrorTruncationKeepsUTF8Boundary(t *testing.T) {
	// 3-byte rune straddling the 4KiB display cap: 4095 ASCII bytes
	// then U+4F59 (3 bytes), so a raw body[:4<<10] would split it.
	body := strings.Repeat("x", (4<<10)-1) + "余" + strings.Repeat("y", 100)
	err := &APIError{StatusCode: 500, Status: "500 Internal Server Error", Body: body}
	msg := err.Error()
	if !utf8.ValidString(msg) {
		t.Fatalf("error string is not valid UTF-8: %q", msg[len(msg)-40:])
	}
	if !strings.HasSuffix(msg, "…(truncated)") {
		t.Fatalf("error string should end with truncation marker: %q", msg[len(msg)-40:])
	}
	if strings.Contains(msg, "余") {
		t.Fatal("rune straddling the cap should be dropped whole, not split")
	}
}
