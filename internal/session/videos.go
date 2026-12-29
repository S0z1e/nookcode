package session

import (
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"

	"nook/internal/llm"
)

const maxVideoBlobBytes = 50 << 20

// videoBlobDir keeps video blobs separate from image blobs so image size
// validation and image artifact pruning never mix with video bytes.
func videoBlobDir() string {
	return filepath.Join(filepath.Dir(Dir()), "blobs", "video-sha256")
}

func readVideoBlob(root *os.Root, digest string) ([]byte, error) {
	if !validImageDigest(digest) {
		return nil, fmt.Errorf("invalid video digest")
	}
	before, err := root.Lstat(digest)
	if err != nil {
		return nil, err
	}
	if !before.Mode().IsRegular() {
		return nil, fmt.Errorf("video blob is not a regular file")
	}
	f, err := root.OpenFile(digest, os.O_RDONLY|imageBlobReadFlags, 0)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() > maxVideoBlobBytes {
		return nil, fmt.Errorf("invalid video blob size or type")
	}
	data, err := io.ReadAll(io.LimitReader(f, maxVideoBlobBytes+1))
	if err != nil {
		return nil, err
	}
	if len(data) > maxVideoBlobBytes {
		return nil, fmt.Errorf("video blob exceeds size cap")
	}
	sum := sha256.Sum256(data)
	if hex.EncodeToString(sum[:]) != digest {
		return nil, fmt.Errorf("video blob checksum mismatch")
	}
	return data, nil
}

func videoReference(v llm.Video) (llm.Video, []byte, error) {
	if v.Data == "" {
		return v, nil, nil
	}
	if len(v.Data) > base64.StdEncoding.EncodedLen(maxVideoBlobBytes) {
		return v, nil, fmt.Errorf("video exceeds size cap")
	}
	data, err := base64.StdEncoding.DecodeString(v.Data)
	if err != nil || len(data) > maxVideoBlobBytes {
		return v, nil, fmt.Errorf("invalid or oversized video data")
	}
	sum := sha256.Sum256(data)
	digest := hex.EncodeToString(sum[:])
	if v.Digest != "" && v.Digest != digest {
		return v, nil, fmt.Errorf("video bytes do not match their digest")
	}
	v.Digest = digest
	v.Bytes = len(data)
	v.Unavailable = ""
	return v, data, nil
}

func persistVideo(v llm.Video) (llm.Video, error) {
	v, data, err := videoReference(v)
	if err != nil || v.Data == "" {
		return v, err
	}
	digest := v.Digest
	dir := videoBlobDir()
	base := filepath.Dir(Dir())
	for _, parent := range []string{base, filepath.Dir(dir), dir} {
		if err := os.Mkdir(parent, 0700); err != nil && !os.IsExist(err) {
			return v, err
		}
		if err := syncRecoveryDirectory(filepath.Dir(parent)); err != nil {
			return v, err
		}
	}
	if err := os.Chmod(dir, 0700); err != nil {
		return v, err
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return v, err
	}
	defer root.Close()
	if _, err := readVideoBlob(root, digest); err == nil {
		if err := root.Chmod(digest, 0600); err != nil {
			return v, err
		}
	} else if !os.IsNotExist(err) {
		return v, err
	} else {
		var nonce [16]byte
		if _, err := rand.Read(nonce[:]); err != nil {
			return v, err
		}
		name := ".video-" + hex.EncodeToString(nonce[:])
		f, err := root.OpenFile(name, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
		if err != nil {
			return v, err
		}
		defer root.Remove(name)
		_, writeErr := f.Write(data)
		if writeErr == nil {
			writeErr = f.Sync()
		}
		closeErr := f.Close()
		if writeErr != nil {
			return v, writeErr
		}
		if closeErr != nil {
			return v, closeErr
		}
		if err := root.Rename(name, digest); err != nil {
			return v, err
		}
	}
	if err := syncRecoveryDirectory(dir); err != nil {
		return v, err
	}
	v.Digest = digest
	v.Bytes = len(data)
	v.Unavailable = ""
	return v, nil
}

func persistVideos(m llm.Message) (llm.Message, error) {
	m.Videos = slices.Clone(m.Videos)
	for i, v := range m.Videos {
		var err error
		m.Videos[i], err = persistVideo(v)
		if err != nil {
			return m, fmt.Errorf("save video %q: %w", v.Path, err)
		}
	}
	return m, nil
}

func persistMessageVideos(msgs []llm.Message) ([]llm.Message, error) {
	out := slices.Clone(msgs)
	for i, m := range out {
		var err error
		out[i], err = persistVideos(m)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

func persistMedia(m llm.Message) (llm.Message, error) {
	m, err := persistImages(m)
	if err != nil {
		return m, err
	}
	return persistVideos(m)
}

func persistMessageMedia(msgs []llm.Message) ([]llm.Message, error) {
	out, err := persistMessageImages(msgs)
	if err != nil {
		return nil, err
	}
	return persistMessageVideos(out)
}

// HydrateVideos restores saved video blobs only; origin paths are provenance,
// never a fallback for missing blobs.
func HydrateVideos(msgs []llm.Message) {
	for i := range msgs {
		for j := range msgs[i].Videos {
			v := &msgs[i].Videos[j]
			if v.Data != "" {
				continue
			}
			if v.Digest == "" {
				v.Unavailable = "legacy attachment has no saved blob"
				continue
			}
			root, err := os.OpenRoot(videoBlobDir())
			if err != nil {
				v.Unavailable = "saved video blob is missing or unreadable"
				continue
			}
			data, err := readVideoBlob(root, v.Digest)
			root.Close()
			if err != nil {
				v.Unavailable = "saved video blob is missing, unreadable or corrupt"
				continue
			}
			v.Data = base64.StdEncoding.EncodeToString(data)
			v.Bytes = len(data)
			v.Unavailable = ""
		}
	}
}
