package tools

import (
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"nook/internal/llm"
)

const (
	// MaxVideoBytes caps one attached video at 50 MiB. Video travels over
	// RPC by file path (never inside a JSON frame) and is persisted as a
	// blob; this cap keeps one inline base64 provider body bounded.
	MaxVideoBytes = 50 << 20
	// MaxVideosPerMessage caps queued videos on one user message.
	MaxVideosPerMessage = 4
)

var videoMediaTypes = map[string]string{
	".mp4":  "video/mp4",
	".m4v":  "video/mp4",
	".mov":  "video/quicktime",
	".webm": "video/webm",
}

// VideoMediaTypeForPath returns the media type for a supported video
// extension (mp4, m4v, mov, webm), or false for anything else.
func VideoMediaTypeForPath(path string) (string, bool) {
	mt, ok := videoMediaTypes[strings.ToLower(filepath.Ext(path))]
	return mt, ok
}

// LoadVideo reads a video file for an explicit user attachment (-video,
// /video, RPC attach_video). There is no workspace jail here: the user named
// the file themselves, so an absolute path is used as-is and a relative path
// resolves against the workspace root. The file must have a supported video
// extension, a matching container header and be under MaxVideoBytes, and the
// selected model must declare video input (Executor.VideoInput).
func (e *Executor) LoadVideo(path string) (llm.Video, error) {
	if !e.VideoInput {
		return llm.Video{}, fmt.Errorf("video input is not enabled for this model: add \"video\" to the model's input in the config file")
	}
	mt, ok := VideoMediaTypeForPath(path)
	if !ok {
		return llm.Video{}, fmt.Errorf("not a supported video file (mp4, mov, m4v, webm): %s", path)
	}
	disk := path
	if !filepath.IsAbs(disk) {
		disk = filepath.Join(e.Root, filepath.Clean(path))
	} else {
		disk = filepath.Clean(disk)
	}
	f, err := os.Open(disk)
	if err != nil {
		return llm.Video{}, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return llm.Video{}, err
	}
	if info.IsDir() {
		return llm.Video{}, fmt.Errorf("not a file: %s", path)
	}
	if info.Size() > MaxVideoBytes {
		return llm.Video{}, fmt.Errorf("video %s is %d bytes, over the %d-byte cap", path, info.Size(), MaxVideoBytes)
	}
	data, err := io.ReadAll(io.LimitReader(f, MaxVideoBytes+1))
	if err != nil {
		return llm.Video{}, err
	}
	if len(data) > MaxVideoBytes {
		return llm.Video{}, fmt.Errorf("video exceeds size cap")
	}
	if !validVideoContainerHeader(path, data) {
		return llm.Video{}, fmt.Errorf("not a valid video file (%s container header invalid): %s", strings.ToLower(filepath.Ext(path)), path)
	}
	sum := sha256.Sum256(data)
	return llm.Video{
		Digest:    hex.EncodeToString(sum[:]),
		Path:      path,
		MediaType: mt,
		Data:      base64.StdEncoding.EncodeToString(data),
		Bytes:     len(data),
	}, nil
}

func validVideoContainerHeader(path string, data []byte) bool {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".webm":
		return len(data) >= 4 && data[0] == 0x1A && data[1] == 0x45 && data[2] == 0xDF && data[3] == 0xA3
	case ".mp4", ".m4v":
		return len(data) >= 12 && string(data[4:8]) == "ftyp"
	case ".mov":
		if len(data) < 12 {
			return false
		}
		switch string(data[4:8]) {
		case "ftyp", "moov", "mdat", "wide", "free", "skip", "pnot":
			return true
		}
	}
	return false
}
