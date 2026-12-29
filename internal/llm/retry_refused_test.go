package llm

import (
	"errors"
	"testing"
)

func TestAPITransientErrorBodyMentioningConnectionRefusedIsRetryable(t *testing.T) {
	for _, status := range []int{502, 503} {
		err := &APIError{
			StatusCode: status,
			Status:     "Bad Gateway",
			Body:       `upstream connect error or disconnect/reset before headers. reset reason: Connection refused`,
		}
		if isConnectionRefused(err) {
			t.Fatalf("status %d: API body must not be classified as connection refused", status)
		}
		if !IsRetryable(err) {
			t.Fatalf("status %d: transient API error with refusal text in body must stay retryable", status)
		}
	}
	quota := &APIError{StatusCode: 429, Status: "Too Many Requests", Body: "insufficient_quota: Connection refused"}
	if IsRetryable(quota) {
		t.Fatal("quota-exhausted API body must stay non-retryable")
	}
	if isConnectionRefused(quota) {
		t.Fatal("quota API body must not be classified as connection refused")
	}
}

func TestConnectionRefusedRequiresTransportError(t *testing.T) {
	if isConnectionRefused(errors.New("dial tcp: connection refused")) {
		t.Fatal("plain error text must not be classified as connection refused")
	}
	if IsRetryable(errors.New("dial tcp: connection refused")) {
		t.Fatal("plain error text must not trigger the refusal branch")
	}
}
