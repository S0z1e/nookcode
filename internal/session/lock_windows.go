package session

import (
	"fmt"
	"os"
	"syscall"
)

func checkTranscriptLinks(f *os.File) error {
	var info syscall.ByHandleFileInformation
	if err := syscall.GetFileInformationByHandle(syscall.Handle(f.Fd()), &info); err != nil {
		return err
	}
	if info.NumberOfLinks != 1 {
		return fmt.Errorf("session transcript must have exactly one hard link")
	}
	return nil
}

const metadataReadFlags = 0
