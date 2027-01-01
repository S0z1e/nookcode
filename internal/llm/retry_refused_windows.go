//go:build windows

package llm

import (
	"errors"
	"strings"
	"syscall"
)

// WSAECONNREFUSED is the Winsock errno returned for a refused TCP connect.
const wsaECONNREFUSED syscall.Errno = 10061

func isPlatformRefused(err error) bool {
	return errors.Is(err, wsaECONNREFUSED) || errors.Is(err, syscall.ECONNREFUSED)
}

func isRefusedMessage(text string) bool {
	text = strings.ToLower(text)
	return strings.Contains(text, "actively refused it") ||
		strings.Contains(text, "connection refused")
}
