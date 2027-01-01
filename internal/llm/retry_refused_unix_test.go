//go:build !windows

package llm

import (
	"fmt"
	"net"
	"os"
	"syscall"
	"testing"
)

func TestConnectionRefusedUnixTransportErrorIsRetryable(t *testing.T) {
	err := &net.OpError{
		Op:  "dial",
		Net: "tcp",
		Err: &os.SyscallError{Syscall: "connect", Err: syscall.ECONNREFUSED},
	}
	if !IsConnectionRefused(err) {
		t.Fatal("ECONNREFUSED transport error was not classified as refused")
	}
	if !IsRetryable(err) {
		t.Fatal("ECONNREFUSED transport error must be retryable (one retry, capped by caller)")
	}
	wrapped := fmt.Errorf("request failed: %w", err)
	if !IsRetryable(wrapped) || !IsConnectionRefused(wrapped) {
		t.Fatal("wrapped ECONNREFUSED transport error must stay classified and retryable")
	}
	if !IsRetryable(fmt.Errorf("gateway refused upstream: %w",
		&APIError{StatusCode: 503, Status: "Service Unavailable", Body: "Connection refused"})) {
		t.Fatal("wrapped 503 API error must remain retryable")
	}
}
