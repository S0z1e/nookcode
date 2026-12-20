package tools

import (
	"fmt"
	"os"

	"nook/internal/fileguard"
)

type WriteArgs struct {
	Path    string `json:"path"`
	Content string `json:"content"`
	// Overwrite replaces an existing file instead of failing.
	// Default false: writing to an existing file is an error, and
	// the model should use edit. Set it only to replace a whole
	// file; a small change belongs in edit.
	Overwrite bool `json:"overwrite,omitempty"`
}

func (e *Executor) Write(a WriteArgs) (string, error) { return e.write(a, nil) }

func (e *Executor) write(a WriteArgs, target *fileguard.Target) (string, error) {
	e.editMu.Lock()
	defer e.editMu.Unlock()
	if target == nil {
		var err error
		target, err = fileguard.Prepare(e.Root, a.Path)
		if err != nil {
			return "", err
		}
		defer target.Close()
	}
	if err := target.Check(); err != nil {
		return "", err
	}
	if target.Info != nil && !a.Overwrite {
		return "", fmt.Errorf("file exists, use edit instead: %s", a.Path)
	}
	data := []byte(a.Content)
	if a.Overwrite && target.Info != nil {
		if err := e.writeExisting(target, a.Path, data, true); err != nil {
			return "", err
		}
		return "overwrote " + a.Path, nil
	}
	err := e.commitFileMutation(target, a.Path, data, true, func() error {
		if err := target.CreateParents(); err != nil {
			return err
		}
		f, err := target.Parent.OpenFile(target.Name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
		if err != nil {
			return err
		}
		_, werr := f.WriteString(a.Content)
		cerr := f.Close()
		if werr != nil {
			_ = target.Parent.Remove(target.Name)
			return werr
		}
		if cerr != nil {
			_ = target.Parent.Remove(target.Name)
			return cerr
		}
		return nil
	})
	if err != nil {
		return "", err
	}
	return "wrote " + a.Path, nil
}

// writeExisting atomically replaces an existing file while preserving its mode.
// keepSnapshot requires the caller to have validated the original bytes against
// a known version and preserved line numbers.
func (e *Executor) writeExisting(target *fileguard.Target, path string, data []byte, keepSnapshot bool) error {
	return e.commitFileMutation(target, path, data, keepSnapshot, func() error {
		return atomicWriteTarget(target, data)
	})
}
