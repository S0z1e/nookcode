package app

import (
	"fmt"
	"path/filepath"
	"slices"
	"strings"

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
	hasFiles := len(task.Files) > 0
	hasDocs := len(task.Documents) > 0
	if (!hasFiles && !hasDocs) || a.Cfg == nil || a.Cfg.ContextLimit <= 0 {
		return nil
	}
	if hasDocs {
		// Fold document prompt text into Content on a copy (and clear Documents
		// on that copy) so document text is counted once in the wire body shape.
		estimate := task
		estimate.Documents = nil
		parts := make([]string, 0, len(task.Documents)+1)
		if estimate.Content != "" {
			parts = append(parts, estimate.Content)
		}
		for _, doc := range task.Documents {
			parts = append(parts, doc.PromptText())
		}
		estimate.Content = strings.Join(parts, "\n\n")
		task = estimate
	}
	if a.Cfg.FreshTurnFits(task, a.turnContext("")) {
		return nil
	}
	if hasDocs {
		return fmt.Errorf("documents exceed the model's input budget; attach fewer or smaller documents or select a larger context window")
	}
	return fmt.Errorf("text attachments and task exceed the model's input budget; use smaller attachments or select a larger context window")
}

type PendingDocumentInfo struct {
	Path           string
	Name           string
	MediaType      string
	Size           int64
	Extraction     string
	ExtractedBytes int
	Truncated      bool
}

// AttachDocument extracts text when possible and appends one pending document.
func (a *App) AttachDocument(path string) (llm.DocumentAttachment, error) {
	a.pendingMu.Lock()
	defer a.pendingMu.Unlock()
	if len(a.PendingDocuments) >= llm.MaxDocumentsPerMessage {
		return llm.DocumentAttachment{}, fmt.Errorf("at most %d documents per message", llm.MaxDocumentsPerMessage)
	}
	if a.Root != "" && !filepath.IsAbs(path) {
		path = filepath.Join(a.Root, path)
	}
	doc, err := llm.LoadDocument(path)
	if err != nil {
		return llm.DocumentAttachment{}, err
	}
	used := 0
	for _, pending := range a.PendingDocuments {
		used += len(pending.Text)
	}
	doc = llm.FitDocumentText(doc, llm.MaxMessageDocumentTextBytes-used)
	candidate := make([]llm.DocumentAttachment, 0, len(a.PendingDocuments)+1)
	candidate = append(candidate, a.PendingDocuments...)
	candidate = append(candidate, doc)
	if err := a.checkAttachmentContext(llm.Message{
		Role: "user", Kind: "task",
		Images: a.PendingImages, Files: a.PendingFiles,
		Documents: candidate,
	}); err != nil {
		return llm.DocumentAttachment{}, err
	}
	a.PendingDocuments = candidate
	return doc, nil
}

// PendingDocumentsInfo returns a snapshot without extracted document text.
func (a *App) PendingDocumentsInfo() []PendingDocumentInfo {
	a.pendingMu.Lock()
	defer a.pendingMu.Unlock()
	infos := make([]PendingDocumentInfo, 0, len(a.PendingDocuments))
	for _, doc := range a.PendingDocuments {
		infos = append(infos, PendingDocumentInfo{
			Path: doc.Path, Name: filepath.Base(doc.Path), MediaType: doc.MediaType,
			Size: doc.Size, Extraction: doc.Kind, ExtractedBytes: len(doc.Text), Truncated: doc.Truncated,
		})
	}
	return infos
}

// pendingDocumentsSnapshot returns a copy of the pending document queue under
// pendingMu so callers (e.g. runner.go) never read the slice header unguarded.
// pendingMu is a leaf lock: never acquire other App locks while holding it.
func (a *App) pendingDocumentsSnapshot() []llm.DocumentAttachment {
	a.pendingMu.Lock()
	defer a.pendingMu.Unlock()
	return slices.Clone(a.PendingDocuments)
}

// clearPendingDocuments clears the pending document queue under pendingMu.
func (a *App) clearPendingDocuments() {
	a.pendingMu.Lock()
	a.PendingDocuments = nil
	a.pendingMu.Unlock()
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
	if !needsDisk {
		return
	}
	session.HydrateImages(msgs)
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
