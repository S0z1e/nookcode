//go:build !windows

package filelock

import (
	"errors"
	"os"
	"syscall"
)

// Lock acquires an exclusive advisory lock on f, blocking until available.
// Separate open file descriptions (including within the same process)
// serialize against each other; process exit automatically releases the lock.
func Lock(f *os.File) (func(), error) {
	for {
		err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX)
		if errors.Is(err, syscall.EINTR) {
			continue
		}
		if err != nil {
			return nil, err
		}
		return func() { _ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN) }, nil
	}
}

// TryLock attempts to acquire an exclusive advisory lock on f without blocking,
// returning ErrBusy if the lock is already held.
func TryLock(f *os.File) error {
	for {
		err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if errors.Is(err, syscall.EINTR) {
			continue
		}
		if errors.Is(err, syscall.EWOULDBLOCK) || errors.Is(err, syscall.EAGAIN) {
			return ErrBusy
		}
		return err
	}
}
