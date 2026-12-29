package app

import (
	"fmt"
	"slices"

	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

const (
	maxFilesPerMessage   = 10
	maxImageCacheEntries = 256
)

type imageCacheKey struct {
	path   string
	digest string
}

type cachedImage struct {
	data  string
	bytes int
}

// AttachImage loads one image file and queues it for the next turn.
// At most MaxImagesPerMessage wait for a turn.
func (a *App) AttachImage(path string) (llm.Image, error) {
	if len(a.PendingImages) >= tools.MaxImagesPerMessage {
		return llm.Image{}, fmt.Errorf("at most %d images per message", tools.MaxImagesPerMessage)
	}
	img, err := a.Cfg.Exec.LoadImage(path)
	if err != nil {
		return llm.Image{}, err
	}
	a.PendingImages = append(a.PendingImages, img)
	return img, nil
}

// AttachVideo loads one video file and queues it for the next turn.
// At most MaxVideosPerMessage wait for a turn.
func (a *App) AttachVideo(path string) (llm.Video, error) {
	if len(a.PendingVideos) >= tools.MaxVideosPerMessage {
		return llm.Video{}, fmt.Errorf("at most %d videos per message", tools.MaxVideosPerMessage)
	}
	vid, err := a.Cfg.Exec.LoadVideo(path)
	if err != nil {
		return llm.Video{}, err
	}
	a.PendingVideos = append(a.PendingVideos, vid)
	return vid, nil
}

// AttachFile queues a snapshot of a text file for the next task.
func (a *App) AttachFile(path string) (llm.TextAttachment, error) {
	if len(a.PendingFiles) >= maxFilesPerMessage {
		return llm.TextAttachment{}, fmt.Errorf("at most %d text attachments per message", maxFilesPerMessage)
	}
	file, err := a.Cfg.Exec.LoadTextAttachment(path)
	if err != nil {
		return llm.TextAttachment{}, err
	}
	total := len(file.Content)
	for _, pending := range a.PendingFiles {
		total += len(pending.Content)
	}
	if total > tools.MaxTextAttachmentBytes {
		return llm.TextAttachment{}, fmt.Errorf("text attachments may total at most %d bytes per message", tools.MaxTextAttachmentBytes)
	}
	pending := slices.Concat(a.PendingFiles, []llm.TextAttachment{file})
	if err := a.checkAttachmentContext(llm.Message{Role: "user", Kind: "task", Images: a.PendingImages, Files: pending}); err != nil {
		return llm.TextAttachment{}, err
	}
	a.PendingFiles = pending
	return file, nil
}

func (a *App) checkAttachmentContext(task llm.Message) error {
	if len(task.Files) > 0 && !a.Cfg.FreshTurnFits(task, a.turnContext("")) {
		return fmt.Errorf("text attachments and task exceed the model's input budget; use smaller attachments or select a larger context window")
	}
	return nil
}

func (a *App) clearImageCache() {
	if a == nil {
		return
	}
	a.imageCache = nil
}

// hydrateImages restores immutable image blobs, reusing cached (Path, Digest)
// entries so unchanged images are never re-read from disk across turns.
func (a *App) hydrateImages(msgs []llm.Message) {
	if len(msgs) == 0 {
		return
	}
	needsDisk := false
	for i := range msgs {
		for j := range msgs[i].Images {
			img := &msgs[i].Images[j]
			if img.Data != "" {
				if a != nil && img.Digest != "" {
					a.cacheImage(img.Path, img.Digest, img.Data, img.Bytes)
				}
				continue
			}
			if a != nil && img.Digest != "" {
				if c, ok := a.imageCache[imageCacheKey{path: img.Path, digest: img.Digest}]; ok {
					img.Data = c.data
					img.Bytes = c.bytes
					img.Unavailable = ""
					continue
				}
			}
			needsDisk = true
		}
	}
	needsVideoDisk := false
	for i := range msgs {
		for j := range msgs[i].Videos {
			if msgs[i].Videos[j].Data == "" {
				needsVideoDisk = true
			}
		}
	}
	if !needsDisk && !needsVideoDisk {
		return
	}
	if needsDisk {
		session.HydrateImages(msgs)
	}
	if needsVideoDisk {
		session.HydrateVideos(msgs)
	}
	if !needsDisk || a == nil {
		return
	}
	if a == nil {
		return
	}
	for i := range msgs {
		for j := range msgs[i].Images {
			img := &msgs[i].Images[j]
			if img.Data != "" && img.Digest != "" {
				a.cacheImage(img.Path, img.Digest, img.Data, img.Bytes)
			}
		}
	}
}

func (a *App) cacheImage(path, digest, data string, size int) {
	if a.imageCache == nil {
		a.imageCache = make(map[imageCacheKey]cachedImage)
	}
	key := imageCacheKey{path: path, digest: digest}
	if _, exists := a.imageCache[key]; exists {
		return
	}
	if len(a.imageCache) >= maxImageCacheEntries {
		clear(a.imageCache)
	}
	a.imageCache[key] = cachedImage{data: data, bytes: size}
}

func (r *Runner) handleImage(arg string) {
	if arg == "" {
		if len(r.App.PendingImages) == 0 {
			r.Print("No images attached. Usage: /image <path> (png, jpg, gif, webp).")
			return
		}
		for _, img := range r.App.PendingImages {
			r.Print("Attached: %s", img.Describe())
		}
		return
	}
	img, err := r.App.AttachImage(arg)
	if err != nil {
		r.Print("[error] %v", err)
		return
	}
	r.Print("Attached %s — will be sent with your next message.", img.Describe())
}

func (r *Runner) handleVideo(arg string) {
	if arg == "" {
		if len(r.App.PendingVideos) == 0 {
			r.Print("No videos attached. Usage: /video <path> (mp4, mov, m4v, webm).")
			return
		}
		for _, vid := range r.App.PendingVideos {
			r.Print("Attached: %s", vid.Describe())
		}
		return
	}
	vid, err := r.App.AttachVideo(arg)
	if err != nil {
		r.Print("[error] %v", err)
		return
	}
	r.Print("Attached %s — will be sent with your next message.", vid.Describe())
}

func (r *Runner) handleAttach(arg string) {
	if arg == "" {
		if len(r.App.PendingFiles) == 0 {
			r.Print("No text files attached. Usage: /attach <path>.")
		}
		for _, file := range r.App.PendingFiles {
			r.Print("Attached: %q (%d bytes)", file.Path, len(file.Content))
		}
		return
	}
	file, err := r.App.AttachFile(arg)
	if err != nil {
		r.Print("[error] %v", err)
		return
	}
	r.Print("Attached %q (%d bytes) to your next message.", file.Path, len(file.Content))
}
