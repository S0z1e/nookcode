package llm

import (
	"errors"
	"net"
	"os"
)

// isConnectionRefused reports whether err is a transport-layer TCP refusal.
// Response errors such as APIError are never classified by body text.
func isConnectionRefused(err error) bool {
	if err == nil {
		return false
	}
	var api *APIError
	if errors.As(err, &api) {
		return false
	}
	if isPlatformRefused(err) {
		return true
	}
	var opErr *net.OpError
	if errors.As(err, &opErr) {
		if isPlatformRefused(opErr.Err) || isRefusedMessage(opErr.Error()) {
			return true
		}
	}
	var sysErr *os.SyscallError
	if errors.As(err, &sysErr) {
		if isPlatformRefused(sysErr.Err) || isRefusedMessage(sysErr.Error()) {
			return true
		}
	}
	return false
}
