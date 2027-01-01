//go:build windows

package llm

import (
	"errors"
	"net"
	"os"
	"syscall"
	"testing"
)

func TestConnectionRefusedWindowsWSAECONNREFUSEDIsRetryable(t *testing.T) {
	for _, err := range []error{
		syscall.Errno(10061),
		syscall.ECONNREFUSED,
		&net.OpError{Op: "dial", Net: "tcp", Err: &os.SyscallError{Syscall: "connect", Err: syscall.Errno(10061)}},
		&net.OpError{Op: "dial", Net: "tcp", Err: errors.New("wsarecv: An existing connection was forcibly closed; actively refused it")},
	} {
		if !IsConnectionRefused(err) {
			t.Fatalf("Windows refusal error not classified: %v", err)
		}
		if !IsRetryable(err) {
			t.Fatalf("Windows refusal error must be retryable (one retry, capped by caller): %v", err)
		}
	}
	api := &APIError{StatusCode: 503, Status: "Service Unavailable", Body: "upstream Connection refused"}
	if !IsRetryable(api) {
		t.Fatal("503 API body mentioning refusal must remain retryable on Windows")
	}
}
