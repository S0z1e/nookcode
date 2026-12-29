//go:build !windows

package llm

import (
	"fmt"
	"net"
	"os"
	"syscall"
	"testing"
)

func TestConnectionRefusedUnixTransportErrorIsNotRetryable(t *testing.T) {
	err := &net.OpError{
		Op:  "dial",
		Net: "tcp",
		Err: &os.SyscallError{Syscall: "connect", Err: syscall.ECONNREFUSED},
	}
	if !isConnectionRefused(err) {
		t.Fatal("ECONNREFUSED transport error was not classified as refused")
	}
	if IsRetryable(err) {
		t.Fatal("ECONNREFUSED transport error must not be retryable")
	}
	wrapped := fmt.Errorf("request failed: %w", err)
	if IsRetryable(wrapped) {
		t.Fatal("wrapped ECONNREFUSED transport error must not be retryable")
	}
	if !IsRetryable(fmt.Errorf("gateway refused upstream: %w",
		&APIError{StatusCode: 503, Status: "Service Unavailable", Body: "Connection refused"})) {
		t.Fatal("wrapped 503 API error must remain retryable")
	}
}
