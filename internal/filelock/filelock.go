// Package filelock provides cross-process advisory exclusive file locking.
package filelock

import "errors"

// ErrBusy reports a lock already held by another open file description or process.
var ErrBusy = errors.New("file is locked")
