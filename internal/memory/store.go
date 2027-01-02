// Package memory provides persistent cross-session memory scoped per workspace
// (and optionally global across workspaces) under ~/.nook/memory/.
package memory

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"nook/internal/filelock"
	"nook/internal/textutil"
)

const (
	ScopeProject = "project"
	ScopeGlobal  = "global"
	ScopeAll     = "all"

	maxKeyBytes     = 128
	maxContentBytes = 16 * 1024
	maxTags         = 32
	maxTagBytes     = 64
	// Generous relative to the per-entry caps above (a maxed entry is
	// ~18 KiB before JSON escaping), so legitimate stores with hundreds
	// of full-size entries still load, while a crafted or runaway file
	// cannot force unbounded reads on every prompt render.
	maxStoreFileBytes = 16 * 1024 * 1024
)

// Entry is one persisted memory record.
type Entry struct {
	Key       string    `json:"key"`
	Content   string    `json:"content"`
	Tags      []string  `json:"tags,omitempty"`
	Scope     string    `json:"scope"`
	CreatedAt time.Time `json:"created_at"`
	UpdatedAt time.Time `json:"updated_at"`
}

type diskFile struct {
	Entries map[string]Entry `json:"entries"`
}

// Store manages project-scoped and global-scoped persistent memories.
type Store struct {
	projectPath string
	globalPath  string

	mu sync.Mutex
}

// Open creates a Store backed by ~/.nook/memory/ for workspaceRoot.
func Open(workspaceRoot string) *Store {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		home = os.TempDir()
	}
	baseDir := filepath.Join(home, ".nook", "memory")
	return OpenAt(baseDir, workspaceRoot)
}

// OpenAt creates a Store under baseDir (useful for isolated tests).
func OpenAt(baseDir, workspaceRoot string) *Store {
	canonical := workspaceRoot
	if abs, err := filepath.Abs(workspaceRoot); err == nil {
		canonical = abs
	}
	if real, err := filepath.EvalSymlinks(canonical); err == nil {
		canonical = real
	}
	sum := sha256.Sum256([]byte(canonical))
	projectID := hex.EncodeToString(sum[:8])
	return &Store{
		projectPath: filepath.Join(baseDir, "projects", projectID, "memories.json"),
		globalPath:  filepath.Join(baseDir, "global", "memories.json"),
	}
}

func (s *Store) pathFor(scope string) (string, string, error) {
	switch strings.ToLower(strings.TrimSpace(scope)) {
	case "", ScopeProject:
		return s.projectPath, ScopeProject, nil
	case ScopeGlobal:
		return s.globalPath, ScopeGlobal, nil
	default:
		return "", "", fmt.Errorf("invalid memory scope %q (use %q or %q)", scope, ScopeProject, ScopeGlobal)
	}
}

// withFileLock serializes access to path across Store instances and processes
// using a dedicated sidecar lock file that is never unlinked or renamed.
// When create is false and the lock file does not exist yet, fn runs directly
// so read-only calls on empty stores do not create directories or lock files.
func withFileLock(path string, create bool, fn func() error) error {
	if create {
		if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
			return err
		}
	}
	flags := os.O_RDWR
	if create {
		flags |= os.O_CREATE
	}
	f, err := os.OpenFile(path+".lock", flags, 0600)
	if !create && errors.Is(err, os.ErrNotExist) {
		return fn()
	}
	if err != nil {
		return err
	}
	defer f.Close()
	if create {
		info, err := f.Stat()
		if err != nil {
			return err
		}
		if info.Mode().Perm() != 0600 {
			if err := f.Chmod(0600); err != nil {
				return err
			}
		}
	}
	unlock, err := filelock.Lock(f)
	if err != nil {
		return err
	}
	defer unlock()
	return fn()
}

func readDiskLocked(path string) (diskFile, error) {
	var df diskFile
	err := withFileLock(path, false, func() error {
		var readErr error
		df, readErr = readDisk(path)
		return readErr
	})
	if err != nil {
		return diskFile{}, err
	}
	return df, nil
}

func readDisk(path string) (diskFile, error) {
	f, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		return diskFile{Entries: map[string]Entry{}}, nil
	}
	if err != nil {
		return diskFile{}, err
	}
	defer f.Close()
	// Bound the read itself, not just a prior Stat, so a file growing
	// (or a special file reporting a small size) cannot force an
	// unbounded allocation.
	data, err := io.ReadAll(io.LimitReader(f, maxStoreFileBytes+1))
	if err != nil {
		return diskFile{}, err
	}
	if len(data) > maxStoreFileBytes {
		return diskFile{}, fmt.Errorf("memory store %s exceeds %d bytes", path, maxStoreFileBytes)
	}
	var df diskFile
	if err := json.Unmarshal(data, &df); err != nil {
		return diskFile{}, fmt.Errorf("corrupt memory store %s: %w", path, err)
	}
	if df.Entries == nil {
		df.Entries = map[string]Entry{}
	}
	return df, nil
}

func writeDisk(path string, df diskFile) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0700); err != nil {
		return err
	}
	data, err := json.MarshalIndent(df, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if len(data) > maxStoreFileBytes {
		return fmt.Errorf("memory store %s would exceed %d bytes", path, maxStoreFileBytes)
	}
	tmp, err := os.CreateTemp(dir, "memories-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	if err := os.Chmod(tmpName, 0600); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return nil
}

func normalizeKey(key string) (string, error) {
	k := strings.TrimSpace(key)
	if k == "" {
		return "", errors.New("memory key must not be empty")
	}
	if len(k) > maxKeyBytes {
		return "", fmt.Errorf("memory key exceeds %d bytes", maxKeyBytes)
	}
	return k, nil
}

func normalizeTags(tags []string) ([]string, error) {
	if len(tags) > maxTags {
		return nil, fmt.Errorf("memory tags exceed %d tags", maxTags)
	}
	if len(tags) == 0 {
		return nil, nil
	}
	seen := make(map[string]bool, len(tags))
	out := make([]string, 0, len(tags))
	for _, t := range tags {
		t = strings.TrimSpace(strings.ToLower(t))
		if len(t) > maxTagBytes {
			return nil, fmt.Errorf("memory tag exceeds %d bytes", maxTagBytes)
		}
		if t == "" || seen[t] {
			continue
		}
		seen[t] = true
		out = append(out, t)
	}
	sort.Strings(out)
	return out, nil
}

// Save creates or updates a memory entry in the given scope (default "project").
func (s *Store) Save(scope, key, content string, tags []string) (Entry, error) {
	k, err := normalizeKey(key)
	if err != nil {
		return Entry{}, err
	}
	content = strings.TrimSpace(content)
	if content == "" {
		return Entry{}, errors.New("memory content must not be empty")
	}
	if len(content) > maxContentBytes {
		return Entry{}, fmt.Errorf("memory content exceeds %d bytes", maxContentBytes)
	}
	normalizedTags, err := normalizeTags(tags)
	if err != nil {
		return Entry{}, err
	}
	path, normScope, err := s.pathFor(scope)
	if err != nil {
		return Entry{}, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	var entry Entry
	err = withFileLock(path, true, func() error {
		df, err := readDisk(path)
		if err != nil {
			return err
		}
		now := time.Now().UTC()
		created := now
		if prev, ok := df.Entries[k]; ok && !prev.CreatedAt.IsZero() {
			created = prev.CreatedAt
		}
		entry = Entry{
			Key:       k,
			Content:   content,
			Tags:      normalizedTags,
			Scope:     normScope,
			CreatedAt: created,
			UpdatedAt: now,
		}
		df.Entries[k] = entry
		return writeDisk(path, df)
	})
	if err != nil {
		return Entry{}, err
	}
	return entry, nil
}

// Get retrieves a memory entry by key. When scope is empty or "all", checks project first then global.
func (s *Store) Get(scope, key string) (Entry, bool, error) {
	k, err := normalizeKey(key)
	if err != nil {
		return Entry{}, false, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	sc := strings.ToLower(strings.TrimSpace(scope))
	if sc == "" || sc == ScopeAll {
		// One corrupt or oversized scope must not hide the healthy
		// scope (same isolation as PromptIndex); only when both fail
		// is the lookup an error. An explicit single-scope Get below
		// still reports its own scope's error.
		var errs []error
		loaded := false
		for _, pair := range []struct {
			path, name string
		}{{s.projectPath, ScopeProject}, {s.globalPath, ScopeGlobal}} {
			df, err := readDiskLocked(pair.path)
			if err != nil {
				errs = append(errs, err)
				continue
			}
			loaded = true
			if e, ok := df.Entries[k]; ok {
				e.Scope = pair.name
				return e, true, nil
			}
		}
		if !loaded {
			return Entry{}, false, errors.Join(errs...)
		}
		return Entry{}, false, nil
	}
	path, normScope, err := s.pathFor(sc)
	if err != nil {
		return Entry{}, false, err
	}
	df, err := readDiskLocked(path)
	if err != nil {
		return Entry{}, false, err
	}
	e, ok := df.Entries[k]
	if ok {
		e.Scope = normScope
	}
	return e, ok, nil
}

// Delete removes a memory entry by key from scope (default "project").
func (s *Store) Delete(scope, key string) (bool, error) {
	k, err := normalizeKey(key)
	if err != nil {
		return false, err
	}
	path, _, err := s.pathFor(scope)
	if err != nil {
		return false, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	if _, err := os.Stat(path); errors.Is(err, os.ErrNotExist) {
		return false, nil
	} else if err != nil {
		return false, err
	}

	var deleted bool
	err = withFileLock(path, true, func() error {
		df, err := readDisk(path)
		if err != nil {
			return err
		}
		if _, ok := df.Entries[k]; !ok {
			return nil
		}
		delete(df.Entries, k)
		if err := writeDisk(path, df); err != nil {
			return err
		}
		deleted = true
		return nil
	})
	if err != nil {
		return false, err
	}
	return deleted, nil
}

// List returns memories for scope ("project", "global", or ""/"all" for both), newest first.
func (s *Store) List(scope string) ([]Entry, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.listLocked(scope)
}

func (s *Store) listLocked(scope string) ([]Entry, error) {
	sc := strings.ToLower(strings.TrimSpace(scope))
	var targets []struct{ path, name string }
	switch sc {
	case "", ScopeAll:
		targets = []struct{ path, name string }{
			{s.projectPath, ScopeProject},
			{s.globalPath, ScopeGlobal},
		}
	case ScopeProject:
		targets = []struct{ path, name string }{{s.projectPath, ScopeProject}}
	case ScopeGlobal:
		targets = []struct{ path, name string }{{s.globalPath, ScopeGlobal}}
	default:
		return nil, fmt.Errorf("invalid memory scope %q (use %q, %q, or %q)", scope, ScopeProject, ScopeGlobal, ScopeAll)
	}
	var out []Entry
	var errs []error
	loaded := false
	for _, t := range targets {
		df, err := readDiskLocked(t.path)
		if err != nil {
			// Scope "all" isolates failures per scope, matching
			// PromptIndex; an explicit single scope errors below
			// because nothing loaded.
			errs = append(errs, err)
			continue
		}
		loaded = true
		for _, e := range df.Entries {
			e.Scope = t.name
			out = append(out, e)
		}
	}
	if !loaded {
		return nil, errors.Join(errs...)
	}
	sort.Slice(out, func(i, j int) bool {
		if !out[i].UpdatedAt.Equal(out[j].UpdatedAt) {
			return out[i].UpdatedAt.After(out[j].UpdatedAt)
		}
		if out[i].Scope != out[j].Scope {
			return out[i].Scope == ScopeProject
		}
		return out[i].Key < out[j].Key
	})
	return out, nil
}

// Search performs case-insensitive token search across keys, tags, and content.
func (s *Store) Search(scope, query string) ([]Entry, error) {
	tokens := strings.Fields(strings.ToLower(strings.TrimSpace(query)))
	if len(tokens) == 0 {
		return s.List(scope)
	}
	all, err := s.List(scope)
	if err != nil {
		return nil, err
	}
	var matches []Entry
	for _, e := range all {
		haystack := strings.ToLower(e.Key + " " + strings.Join(e.Tags, " ") + " " + e.Content)
		ok := true
		for _, tok := range tokens {
			if !strings.Contains(haystack, tok) {
				ok = false
				break
			}
		}
		if ok {
			matches = append(matches, e)
		}
	}
	return matches, nil
}

func oneLineSnippet(s string, maxChars int) string {
	// Bound the scan for crafted on-disk content. Legitimate content is
	// capped at maxContentBytes on Save, so in-cap snippets are unchanged.
	s = textutil.Prefix(s, maxContentBytes)
	s = strings.Join(strings.Fields(s), " ")
	if len(s) <= maxChars {
		return s
	}
	return textutil.Prefix(s, maxChars) + "..."
}

// Execute implements tools.MemoryRunner for the memory tool.
func (s *Store) Execute(action, scope, key, content, query string, tags []string) (string, error) {
	switch action {
	case "save":
		entry, err := s.Save(scope, key, content, tags)
		if err != nil {
			return "", err
		}
		return fmt.Sprintf("Saved memory %q (%s scope).", entry.Key, entry.Scope), nil

	case "get":
		entry, ok, err := s.Get(scope, key)
		if err != nil {
			return "", err
		}
		if !ok {
			return fmt.Sprintf("Memory %q not found.", key), nil
		}
		return formatEntryFull(entry), nil

	case "delete":
		deleted, err := s.Delete(scope, key)
		if err != nil {
			return "", err
		}
		if !deleted {
			return fmt.Sprintf("Memory %q not found.", key), nil
		}
		return fmt.Sprintf("Deleted memory %q.", key), nil

	case "list":
		entries, err := s.List(scope)
		if err != nil {
			return "", err
		}
		if len(entries) == 0 {
			return "No memories saved.", nil
		}
		return formatEntryList(entries), nil

	case "search":
		entries, err := s.Search(scope, query)
		if err != nil {
			return "", err
		}
		if len(entries) == 0 {
			return fmt.Sprintf("No memories matching %q.", query), nil
		}
		return formatEntryList(entries), nil

	default:
		return "", fmt.Errorf("unsupported memory action %q", action)
	}
}

// displayKey/displayTags collapse stored fields for tool-result
// rendering so a crafted key or tag cannot forge extra result lines
// (e.g. a fake "[system] ..." line). Content stays verbatim: the
// caller explicitly asked for it, and it follows the header lines.
func displayKey(key string) string {
	if k := collapseField(key); k != "" {
		return k
	}
	return "(unnamed)"
}

func displayTags(tags []string) []string {
	var out []string
	for _, tag := range tags {
		if t := collapseField(tag); t != "" {
			out = append(out, t)
		}
	}
	return out
}

func formatEntryFull(e Entry) string {
	var b strings.Builder
	fmt.Fprintf(&b, "[%s] %s", e.Scope, displayKey(e.Key))
	if tags := displayTags(e.Tags); len(tags) > 0 {
		fmt.Fprintf(&b, " (tags: %s)", strings.Join(tags, ", "))
	}
	fmt.Fprintf(&b, "\nUpdated: %s\n\n%s", e.UpdatedAt.Format(time.RFC3339), e.Content)
	return b.String()
}

func formatEntryList(entries []Entry) string {
	var b strings.Builder
	for _, e := range entries {
		tagStr := ""
		if tags := displayTags(e.Tags); len(tags) > 0 {
			tagStr = " [" + strings.Join(tags, ", ") + "]"
		}
		fmt.Fprintf(&b, "- (%s) %s%s: %s\n", e.Scope, displayKey(e.Key), tagStr, collapseField(oneLineSnippet(e.Content, 160)))
	}
	return strings.TrimSpace(b.String())
}
