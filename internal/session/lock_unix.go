//go:build !windows

package session

import (
	"fmt"
	"os"
	"syscall"
)

func checkTranscriptLinks(f *os.File) error {
	info, err := f.Stat()
	if err != nil {
		return err
	}
	if st, ok := info.Sys().(*syscall.Stat_t); !ok || st.Nlink != 1 {
		return fmt.Errorf("session transcript must have exactly one hard link")
	}
	return nil
}

const metadataReadFlags = syscall.O_NONBLOCK
