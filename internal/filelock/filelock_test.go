package filelock_test

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"nook/internal/filelock"
)

func TestLockAndTryLock(t *testing.T) {
	path := filepath.Join(t.TempDir(), "test.lock")
	f1, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		t.Fatal(err)
	}
	defer f1.Close()

	f2, err := os.OpenFile(path, os.O_RDWR, 0600)
	if err != nil {
		t.Fatal(err)
	}
	defer f2.Close()

	unlock1, err := filelock.Lock(f1)
	if err != nil {
		t.Fatalf("Lock(f1): %v", err)
	}

	if err := filelock.TryLock(f2); !errors.Is(err, filelock.ErrBusy) {
		unlock1()
		t.Fatalf("TryLock(f2) while f1 locked = %v, want ErrBusy", err)
	}

	acquired := make(chan func(), 1)
	errCh := make(chan error, 1)
	go func() {
		unlock2, err := filelock.Lock(f2)
		if err != nil {
			errCh <- err
			return
		}
		acquired <- unlock2
	}()

	select {
	case err := <-errCh:
		unlock1()
		t.Fatalf("Lock(f2) failed: %v", err)
	case unlock2 := <-acquired:
		unlock2()
		unlock1()
		t.Fatal("Lock(f2) acquired while f1 still held lock")
	case <-time.After(50 * time.Millisecond):
	}

	unlock1()

	select {
	case err := <-errCh:
		t.Fatalf("Lock(f2) failed after unlock1: %v", err)
	case unlock2 := <-acquired:
		unlock2()
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for Lock(f2) after unlock1")
	}

	if err := filelock.TryLock(f1); err != nil {
		t.Fatalf("TryLock(f1) after unlock2: %v", err)
	}
}

func TestLockSerializesAcrossProcesses(t *testing.T) {
	path := filepath.Join(t.TempDir(), "cross.lock")
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	unlock, err := filelock.Lock(f)
	if err != nil {
		t.Fatalf("Lock: %v", err)
	}

	runHelper := func() int {
		cmd := exec.Command(os.Args[0], "-test.run=^TestFilelockHelper$")
		cmd.Env = append(os.Environ(),
			"NOOK_FILELOCK_HELPER=1",
			"NOOK_FILELOCK_PATH="+path,
		)
		err := cmd.Run()
		if err == nil {
			return 0
		}
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			return exitErr.ExitCode()
		}
		t.Fatalf("helper failed unexpectedly: %v", err)
		return -1
	}

	if code := runHelper(); code != 2 {
		unlock()
		t.Fatalf("helper exit code while locked = %d, want 2 (busy)", code)
	}

	unlock()

	if code := runHelper(); code != 0 {
		t.Fatalf("helper exit code after unlock = %d, want 0 (acquired)", code)
	}
}

func TestFilelockHelper(t *testing.T) {
	if os.Getenv("NOOK_FILELOCK_HELPER") != "1" {
		return
	}
	path := os.Getenv("NOOK_FILELOCK_PATH")
	f, err := os.OpenFile(path, os.O_RDWR, 0600)
	if err != nil {
		os.Exit(3)
	}
	defer f.Close()
	err = filelock.TryLock(f)
	if errors.Is(err, filelock.ErrBusy) {
		os.Exit(2)
	}
	if err != nil {
		os.Exit(4)
	}
	os.Exit(0)
}
