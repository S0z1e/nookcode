//go:build windows

package filelock

import (
	"errors"
	"os"
	"syscall"
	"unsafe"
)

const (
	lockfileFailImmediately = 1
	lockfileExclusiveLock   = 2
	errorLockViolation      = syscall.Errno(33)

	// Reserve a byte well beyond normal file data so Windows' mandatory byte
	// locks do not block ordinary readers. LockFileEx permits ranges beyond EOF
	// without extending the file. The handle needs GENERIC_READ (O_RDWR).
	lockOffsetHigh = 0x40000000
)

var (
	kernel32DLL  = syscall.NewLazyDLL("kernel32.dll")
	procLockFile = kernel32DLL.NewProc("LockFileEx")
	procUnlock   = kernel32DLL.NewProc("UnlockFileEx")
)

// Lock acquires an exclusive advisory lock on f, blocking until available.
// Separate handles (including within the same process) serialize against each
// other; process exit automatically releases the lock.
func Lock(f *os.File) (func(), error) {
	overlapped := syscall.Overlapped{OffsetHigh: lockOffsetHigh}
	ok, _, err := procLockFile.Call(f.Fd(), lockfileExclusiveLock, 0, 1, 0, uintptr(unsafe.Pointer(&overlapped)))
	if ok == 0 {
		return nil, err
	}
	return func() { _, _, _ = procUnlock.Call(f.Fd(), 0, 1, 0, uintptr(unsafe.Pointer(&overlapped))) }, nil
}

// TryLock attempts to acquire an exclusive advisory lock on f without blocking,
// returning ErrBusy if the lock is already held.
func TryLock(f *os.File) error {
	overlapped := syscall.Overlapped{OffsetHigh: lockOffsetHigh}
	ok, _, err := procLockFile.Call(f.Fd(), lockfileExclusiveLock|lockfileFailImmediately, 0, 1, 0, uintptr(unsafe.Pointer(&overlapped)))
	if ok == 0 {
		if errors.Is(err, errorLockViolation) {
			return ErrBusy
		}
		return err
	}
	return nil
}
