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

type pendingAttachmentSnapshot struct {
	images     []llm.Image
	files      []llm.TextAttachment
	documents  []llm.DocumentAttachment
	generation uint64
}

// snapshotPendingAttachments clones every pending queue under pendingMu.
// pendingMu is a leaf lock and is only held for these slice clones and for
// narrow commit/clear steps; file loading, extraction, and context checks
// all run against the snapshot after the lock is released.
func (a *App) snapshotPendingAttachments() pendingAttachmentSnapshot {
	a.pendingMu.Lock()
	defer a.pendingMu.Unlock()
	return pendingAttachmentSnapshot{
		images:     slices.Clone(a.PendingImages),
		files:      slices.Clone(a.PendingFiles),
		documents:  slices.Clone(a.PendingDocuments),
		generation: a.pendingGeneration,
	}
}

// commitPendingAttachments installs mutate's queue changes only if no attach
// or clear has committed since snapshot was taken. It reports whether the
// commit landed; callers retry against a fresh snapshot when it did not.
func (a *App) commitPendingAttachments(snapshot pendingAttachmentSnapshot, mutate func()) bool {
	a.pendingMu.Lock()
	defer a.pendingMu.Unlock()
	if a.pendingGeneration != snapshot.generation {
		return false
	}
	mutate()
	a.pendingGeneration++
	return true
}

// pendingGenerationCurrent reports whether snapshot still describes the
// pending queues, without mutating them.
func (a *App) pendingGenerationCurrent(snapshot pendingAttachmentSnapshot) bool {
	a.pendingMu.Lock()
	defer a.pendingMu.Unlock()
	return a.pendingGeneration == snapshot.generation
}

// AttachImage loads one image file and queues it for the next turn.
// At most MaxImagesPerMessage wait for a turn.
func (a *App) AttachImage(path string) (llm.Image, error) {
	if len(a.snapshotPendingAttachments().images) >= tools.MaxImagesPerMessage {
		return llm.Image{}, fmt.Errorf("at most %d images per message", tools.MaxImagesPerMessage)
	}
	img, err := a.Cfg.Exec.LoadImage(path)
	if err != nil {
		return llm.Image{}, err
	}
	for {
		snapshot := a.snapshotPendingAttachments()
		if len(snapshot.images) >= tools.MaxImagesPerMessage {
			if a.pendingGenerationCurrent(snapshot) {
				return llm.Image{}, fmt.Errorf("at most %d images per message", tools.MaxImagesPerMessage)
			}
			continue
		}
		candidate := append(snapshot.images, img)
		// The whole pending set must fit: documents queued earlier plus this
		// image must not wedge the next turn's budget check with no way out.
		checkErr := a.checkAttachmentContext(llm.Message{
			Role: "user", Kind: "task",
			Images: candidate, Files: snapshot.files, Documents: snapshot.documents,
		})
		if checkErr != nil {
			if a.pendingGenerationCurrent(snapshot) {
				return llm.Image{}, checkErr
			}
			continue
		}
		if a.commitPendingAttachments(snapshot, func() { a.PendingImages = candidate }) {
			return img, nil
		}
	}
}

// AttachFile queues a snapshot of a text file for the next task.
func (a *App) AttachFile(path string) (llm.TextAttachment, error) {
	if len(a.snapshotPendingAttachments().files) >= maxFilesPerMessage {
		return llm.TextAttachment{}, fmt.Errorf("at most %d text attachments per message", maxFilesPerMessage)
	}
	file, err := a.Cfg.Exec.LoadTextAttachment(path)
	if err != nil {
		return llm.TextAttachment{}, err
	}
	for {
		snapshot := a.snapshotPendingAttachments()
		if len(snapshot.files) >= maxFilesPerMessage {
			if a.pendingGenerationCurrent(snapshot) {
				return llm.TextAttachment{}, fmt.Errorf("at most %d text attachments per message", maxFilesPerMessage)
			}
			continue
		}
		total := len(file.Content)
		for _, pending := range snapshot.files {
			total += len(pending.Content)
		}
		if total > tools.MaxTextAttachmentBytes {
			if a.pendingGenerationCurrent(snapshot) {
				return llm.TextAttachment{}, fmt.Errorf("text attachments may total at most %d bytes per message", tools.MaxTextAttachmentBytes)
			}
			continue
		}
		pending := slices.Concat(snapshot.files, []llm.TextAttachment{file})
		checkErr := a.checkAttachmentContext(llm.Message{
			Role: "user", Kind: "task",
			Images: snapshot.images, Files: pending, Documents: snapshot.documents,
		})
		committed := false
		if checkErr == nil {
			committed = a.commitPendingAttachments(snapshot, func() { a.PendingFiles = pending })
		} else {
			// A stale snapshot must not turn into a spurious budget rejection:
			// only surface the error if the queues are still as snapshotted.
			if a.pendingGenerationCurrent(snapshot) {
				return llm.TextAttachment{}, checkErr
			}
		}
		if committed {
			return file, nil
		}
	}
}

func (a *App) checkAttachmentContext(task llm.Message) error {
	if a.Cfg == nil {
		return nil
	}
	outputLimit := 0
	if a.Cfg.Client != nil {
		outputLimit = a.Cfg.Client.OutputTokenLimit()
	}
	return a.checkAttachmentContextWithLimit(task, a.Cfg.ContextLimit, outputLimit)
}

// checkAttachmentContextWithLimit vets a candidate pending set against a
// context limit and output reservation, which may be a prospective
// model-switch target rather than the current window.
func (a *App) checkAttachmentContextWithLimit(task llm.Message, limit, outputLimit int) error {
	hasFiles := len(task.Files) > 0
	hasDocs := len(task.Documents) > 0
	if (!hasFiles && !hasDocs && len(task.Images) == 0) || a.Cfg == nil || limit <= 0 {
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
	if a.Cfg.FreshTurnFitsWithLimit(task, a.turnContext(""), limit, outputLimit) {
		return nil
	}
	if hasDocs {
		return fmt.Errorf("documents exceed the model's input budget; attach fewer or smaller documents or select a larger context window")
	}
	return fmt.Errorf("attachments and task exceed the model's input budget; use smaller attachments or select a larger context window")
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
// Extraction (disk I/O and up to 30s of pdftotext) and the context-budget
// check run outside pendingMu against a queue snapshot; the commit is a
// narrow generation-checked append, retried if another attach or a clear
// landed meanwhile. Pending order is therefore commit order, and duplicate
// documents remain allowed exactly as before.
func (a *App) AttachDocument(path string) (llm.DocumentAttachment, error) {
	if path == "" {
		return llm.DocumentAttachment{}, fmt.Errorf("attach_document path is required")
	}
	if len(a.snapshotPendingAttachments().documents) >= llm.MaxDocumentsPerMessage {
		return llm.DocumentAttachment{}, fmt.Errorf("at most %d documents per message", llm.MaxDocumentsPerMessage)
	}
	if a.Root != "" && !filepath.IsAbs(path) {
		path = filepath.Join(a.Root, path)
	}
	loaded, err := llm.LoadDocument(path)
	if err != nil {
		return llm.DocumentAttachment{}, err
	}
	for {
		snapshot := a.snapshotPendingAttachments()
		if len(snapshot.documents) >= llm.MaxDocumentsPerMessage {
			if a.pendingGenerationCurrent(snapshot) {
				return llm.DocumentAttachment{}, fmt.Errorf("at most %d documents per message", llm.MaxDocumentsPerMessage)
			}
			continue
		}
		used := 0
		for _, pending := range snapshot.documents {
			// The per-message budget covers rendered prompt text (header,
			// fence, marker), matching FitDocumentText's accounting.
			used += len(pending.PromptText())
		}
		doc := llm.FitDocumentText(loaded, llm.MaxMessageDocumentTextBytes-used)
		candidate := make([]llm.DocumentAttachment, 0, len(snapshot.documents)+1)
		candidate = append(candidate, snapshot.documents...)
		candidate = append(candidate, doc)
		checkErr := a.checkAttachmentContext(llm.Message{
			Role: "user", Kind: "task",
			Images: snapshot.images, Files: snapshot.files,
			Documents: candidate,
		})
		if checkErr != nil {
			if a.pendingGenerationCurrent(snapshot) {
				return llm.DocumentAttachment{}, checkErr
			}
			continue
		}
		if a.commitPendingAttachments(snapshot, func() { a.PendingDocuments = candidate }) {
			return doc, nil
		}
	}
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

// PendingImagesSnapshot returns a copy of the pending image queue.
func (a *App) PendingImagesSnapshot() []llm.Image {
	return a.snapshotPendingAttachments().images
}

// PendingFilesSnapshot returns a copy of the pending text-file queue.
func (a *App) PendingFilesSnapshot() []llm.TextAttachment {
	return a.snapshotPendingAttachments().files
}

// clearPendingDocuments clears the pending document queue under pendingMu.
func (a *App) clearPendingDocuments() {
	a.pendingMu.Lock()
	a.PendingDocuments = nil
	a.pendingGeneration++
	a.pendingMu.Unlock()
}

// ClearPendingAttachments drops every queued attachment and reports how many
// of each kind were cleared. It is the escape hatch when pending attachments
// no longer fit the model's budget: without it the only way out was clearing
// the whole session.
func (a *App) ClearPendingAttachments() (images, files, documents int) {
	a.pendingMu.Lock()
	defer a.pendingMu.Unlock()
	images, files, documents = len(a.PendingImages), len(a.PendingFiles), len(a.PendingDocuments)
	a.PendingImages = nil
	a.PendingFiles = nil
	a.PendingDocuments = nil
	a.pendingGeneration++
	return images, files, documents
}

// clearPendingAttachments clears every pending queue atomically under
// pendingMu and invalidates optimistic attach snapshots.
func (a *App) clearPendingAttachments() {
	a.pendingMu.Lock()
	a.PendingImages = nil
	a.PendingFiles = nil
	a.PendingDocuments = nil
	a.pendingGeneration++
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
		pending := r.App.PendingImagesSnapshot()
		if len(pending) == 0 {
			r.Print("No images attached. Usage: /image <path> (png, jpg, gif, webp).")
			return
		}
		for _, img := range pending {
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
		pending := r.App.PendingFilesSnapshot()
		if len(pending) == 0 {
			r.Print("No text files attached. Usage: /attach <path>.")
		}
		for _, file := range pending {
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
