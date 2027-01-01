//go:build !windows

package llm

import (
	"errors"
	"syscall"
)

func isPlatformRefused(err error) bool {
	return errors.Is(err, syscall.ECONNREFUSED)
}

// Unix dial failures carry ECONNREFUSED; do not classify other transport
// errors by message text.
func isRefusedMessage(string) bool { return false }
