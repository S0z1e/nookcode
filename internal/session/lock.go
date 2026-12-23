package session

import (
	"errors"
	"os"

	"nook/internal/filelock"
)

// All transcript appends and recovery share an OS lock. Separate descriptors
// (including descriptors in the same process) must serialize before scanning
// or writing; a process crash automatically releases the lock.
func lockTranscript(f *os.File) (func(), error) {
	return filelock.Lock(f)
}

func tryLockWriter(f *os.File) error {
	err := filelock.TryLock(f)
	if errors.Is(err, filelock.ErrBusy) {
		return ErrSessionBusy
	}
	return err
}
