package app

import (
	"nook/internal/llm"
)

const (
	// maxVideoCacheEntries bounds video cache cardinality like imageCache; a
	// byte budget keeps multi-megabyte videos from retaining unbounded memory.
	maxVideoCacheEntries = 16
	maxVideoCacheBytes   = 128 << 20 // total base64 string bytes retained (~96 MiB raw)
)

type videoCacheKey struct {
	path   string
	digest string
}

type cachedVideo struct {
	data  string
	bytes int
}

func (a *App) clearVideoCache() {
	if a == nil {
		return
	}
	a.videoCache = nil
	a.videoCacheBytes = 0
}

// hydrateVideosFromCache fills immutable video blobs from the session cache and
// reports whether any still need to be read from the blob store. Immutable
// blobs are keyed by content digest, so a content change is a different key.
func (a *App) hydrateVideosFromCache(msgs []llm.Message) (needsDisk bool) {
	for i := range msgs {
		for j := range msgs[i].Videos {
			v := &msgs[i].Videos[j]
			if v.Data != "" {
				if a != nil && v.Digest != "" {
					a.cacheVideo(v.Path, v.Digest, v.Data, v.Bytes)
				}
				continue
			}
			if a != nil && v.Digest != "" {
				if c, ok := a.videoCache[videoCacheKey{path: v.Path, digest: v.Digest}]; ok {
					v.Data = c.data
					v.Bytes = c.bytes
					v.Unavailable = ""
					continue
				}
			}
			needsDisk = true
		}
	}
	return needsDisk
}

func (a *App) cacheHydratedVideos(msgs []llm.Message) {
	if a == nil {
		return
	}
	for i := range msgs {
		for j := range msgs[i].Videos {
			v := &msgs[i].Videos[j]
			if v.Data != "" && v.Digest != "" {
				a.cacheVideo(v.Path, v.Digest, v.Data, v.Bytes)
			}
		}
	}
}

func (a *App) cacheVideo(path, digest, data string, size int) {
	if len(data) == 0 || len(data) > maxVideoCacheBytes {
		return
	}
	if a.videoCache == nil {
		a.videoCache = make(map[videoCacheKey]cachedVideo)
	}
	key := videoCacheKey{path: path, digest: digest}
	if _, exists := a.videoCache[key]; exists {
		return
	}
	if len(a.videoCache) >= maxVideoCacheEntries || a.videoCacheBytes+len(data) > maxVideoCacheBytes {
		clear(a.videoCache)
		a.videoCacheBytes = 0
	}
	a.videoCache[key] = cachedVideo{data: data, bytes: size}
	a.videoCacheBytes += len(data)
}
