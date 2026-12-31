package session

import (
	"bytes"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"

	"nook/internal/llm"
)

const SubtaskResultKind = "subtask_result"

// MaxSubtaskResultBytes bounds the UTF-8 answer delivered to the parent.
const MaxSubtaskResultBytes = 4096
const subtaskStartRole = "__subtask_started__"
const subtaskFinalRole = "__subtask_finalized__"
const thinkingRole = "__thinking__"
const maxThinkingRecordBytes = 256 * 1024
const maxSubtaskResumeBytes = 8 * 1024 * 1024
const subtaskDir = "subtasks"

// NewSubtask creates a foreground transcript in the parent's stable output
// family. The parent owns the writer lease and the lifetime of the attachment.
func (s *Store) NewSubtask() (*Store, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || s.file == nil {
		return nil, os.ErrClosed
	}
	unlock, err := lockManagement()
	if err != nil {
		return nil, err
	}
	defer unlock()
	family, path, err := s.openFamilyRootLocked(true)
	if err != nil {
		return nil, err
	}
	defer family.Close()
	dir, err := openSessionChildDirRoot(family, subtaskDir, true)
	if err != nil {
		return nil, err
	}
	defer dir.Close()
	if err := syncRootDirectory(family); err != nil {
		return nil, err
	}
	id := "subtask-" + rand.Text()
	name := id + ".jsonl"
	f, err := dir.OpenFile(name, os.O_CREATE|os.O_EXCL|os.O_RDWR, 0600)
	if err != nil {
		return nil, err
	}
	if err := errors.Join(json.NewEncoder(f).Encode(s.header), f.Sync(), syncRootDirectory(dir)); err != nil {
		return nil, errors.Join(err, f.Close(), dir.Remove(name))
	}
	return &Store{ID: id, Path: filepath.Join(path, subtaskDir, name), file: f, header: s.header}, nil
}

type SubtaskResult struct {
	InvocationID string `json:"invocation_id,omitempty"`
	Status       string `json:"status"`
	Transcript   string `json:"transcript"`
	Reason       string `json:"reason,omitempty"`
	Result       string `json:"result,omitempty"`
	Provider     string `json:"provider,omitempty"`
	Model        string `json:"model,omitempty"`
	Truncated    bool   `json:"truncated,omitempty"`
	// TeamHint is set by the parent at delivery in team mode when the board
	// needs the lead; it is not part of the child's finalized receipt.
	TeamHint string `json:"team_hint,omitempty"`
	// ReportFile holds the child's full answer when Result is truncated.
	ReportFile string `json:"report_file,omitempty"`
}

// OpenSubtaskWriter attaches the worker to the existing transcript. The
// supervisor holds the parent lease until the process is reaped.
func OpenSubtaskWriter(family, id string) (*Store, error) {
	if ValidateSessionID(family) != nil || ValidateSessionID(id) != nil || !strings.HasPrefix(id, "subtask-") {
		return nil, fmt.Errorf("invalid subtask identity")
	}
	root, err := os.OpenRoot(Dir())
	if err != nil {
		return nil, err
	}
	defer root.Close()
	owner, err := openSessionChildDirRoot(root, family, false)
	if err != nil {
		return nil, err
	}
	defer owner.Close()
	dir, err := openSessionChildDirRoot(owner, subtaskDir, false)
	if err != nil {
		return nil, err
	}
	defer dir.Close()
	name := id + ".jsonl"
	info, err := dir.Lstat(name)
	if err != nil || !info.Mode().IsRegular() {
		return nil, fmt.Errorf("missing or invalid subtask transcript")
	}
	f, err := dir.OpenFile(name, os.O_RDWR|metadataReadFlags, 0)
	if err != nil {
		return nil, err
	}
	opened, err := f.Stat()
	if err != nil || !os.SameFile(info, opened) || checkTranscriptLinks(f) != nil {
		f.Close()
		return nil, fmt.Errorf("subtask transcript changed while opening")
	}
	h, _, err := readHeader(f)
	if err != nil || h == nil || h.OutputID != family {
		f.Close()
		return nil, fmt.Errorf("invalid subtask transcript owner")
	}
	return &Store{ID: id, Path: filepath.Join(Dir(), family, subtaskDir, name), file: f, header: h}, nil
}

func (r SubtaskResult) Text() string {
	data, _ := json.Marshal(r) // only strings and a bool
	return string(data)
}

func (r SubtaskResult) validFinal(invocationID, transcript string) bool {
	return invocationID != "" && r.InvocationID == invocationID && r.Transcript == transcript &&
		(r.Status == "completed" || r.Status == "cancelled" || r.Status == "failed") &&
		utf8.ValidString(r.Result) && len(r.Result) <= MaxSubtaskResultBytes
}

// FinalizeSubtask syncs the exact post-hook receipt to the child transcript
// before the parent publishes it. Ordinary assistant records can be drafts.
func (s *Store) FinalizeSubtask(report SubtaskResult) error {
	if !report.validFinal(report.InvocationID, s.Path) {
		return errors.New("invalid terminal subtask result")
	}
	return s.Append(llm.Message{Role: subtaskFinalRole, InvocationID: report.InvocationID, Content: report.Text()})
}

// AppendThinking records a display-only reasoning trace in the transcript.
// Replay skips these records so they are never sent back to the model.
func (s *Store) AppendThinking(text string) error {
	if strings.TrimSpace(text) == "" {
		return nil
	}
	if len(text) > maxThinkingRecordBytes {
		cut := maxThinkingRecordBytes
		for cut > 0 && !utf8.RuneStart(text[cut]) {
			cut--
		}
		text = text[:cut]
	}
	return s.Append(llm.Message{Role: thinkingRole, Content: text})
}

func (s *Store) familyDirLocked() string {
	id := s.ID
	if s.header != nil && s.header.OutputID != "" {
		id = s.header.OutputID
	}
	return filepath.Join(Dir(), id)
}

func openSessionChildDirRoot(parent *os.Root, name string, create bool) (*os.Root, error) {
	if create {
		if err := parent.Mkdir(name, 0700); err != nil && !os.IsExist(err) {
			return nil, err
		}
	}
	info, err := parent.Lstat(name)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() || info.Mode()&os.ModeSymlink != 0 {
		return nil, fmt.Errorf("%s must be a directory without symlinks", name)
	}
	child, err := parent.OpenRoot(name)
	if err != nil {
		return nil, err
	}
	opened, err := child.Stat(".")
	if err != nil || !os.SameFile(info, opened) {
		child.Close()
		return nil, fmt.Errorf("%s directory changed while opening", name)
	}
	return child, nil
}

func (s *Store) openFamilyRootLocked(create bool) (*os.Root, string, error) {
	sessionsRoot, err := os.OpenRoot(Dir())
	if err != nil {
		return nil, "", err
	}
	defer sessionsRoot.Close()
	familyPath := s.familyDirLocked()
	familyName := filepath.Base(familyPath)
	if create {
		if err := sessionsRoot.Mkdir(familyName, 0700); err != nil && !os.IsExist(err) {
			return nil, "", err
		}
		if err := syncRecoveryDirectory(Dir()); err != nil {
			return nil, "", err
		}
	}
	familyRoot, err := openSessionChildDirRoot(sessionsRoot, familyName, false)
	if err != nil {
		return nil, "", err
	}
	return familyRoot, familyPath, nil
}

func checkRootRegularOrMissing(root *os.Root, name, label string) (os.FileInfo, error) {
	info, err := root.Lstat(name)
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
		return nil, fmt.Errorf("%s %s is not a regular file", label, name)
	}
	return info, nil
}

// LoadSubtaskHistory reads the conversation messages from an earlier subtask
// transcript belonging to this session's output family. It accepts either a
// bare subtask ID (subtask-...) or a transcript path under the family's
// subtasks directory. Internal control records (header, thinking, finalization)
// are omitted so callers can seed a follow-up subtask transcript safely.
func (s *Store) LoadSubtaskHistory(ref string) ([]llm.Message, error) {
	ref = strings.TrimSpace(ref)
	if ref == "" {
		return nil, errors.New("subtask resume reference is empty")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || s.file == nil {
		return nil, os.ErrClosed
	}
	base := ref
	if strings.ContainsRune(ref, filepath.Separator) || (filepath.Separator != '/' && strings.ContainsRune(ref, '/')) {
		base = filepath.Base(ref)
		dirPath := filepath.Join(s.familyDirLocked(), subtaskDir)
		if filepath.Clean(ref) != filepath.Join(dirPath, base) {
			return nil, errors.New("subtask resume path is outside this session's subtasks directory")
		}
	}
	name := base
	if filepath.Ext(name) == "" {
		name += ".jsonl"
	} else if filepath.Ext(name) != ".jsonl" {
		return nil, errors.New("invalid subtask resume reference")
	}
	id := strings.TrimSuffix(name, ".jsonl")
	if ValidateSessionID(id) != nil || !strings.HasPrefix(id, "subtask-") {
		return nil, errors.New("invalid subtask resume identity")
	}

	family, _, err := s.openFamilyRootLocked(false)
	if err != nil {
		return nil, fmt.Errorf("open subtask family: %w", err)
	}
	defer family.Close()
	dir, err := openSessionChildDirRoot(family, subtaskDir, false)
	if err != nil {
		return nil, fmt.Errorf("open subtasks directory: %w", err)
	}
	defer dir.Close()
	info, err := checkRootRegularOrMissing(dir, name, "subtask transcript")
	if err != nil {
		return nil, err
	}
	if info == nil {
		return nil, fmt.Errorf("subtask transcript %q not found", id)
	}
	f, err := dir.OpenFile(name, os.O_RDONLY|metadataReadFlags, 0)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	opened, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !os.SameFile(info, opened) {
		return nil, errors.New("subtask transcript changed while opening")
	}
	if err := checkTranscriptLinks(f); err != nil {
		return nil, err
	}

	expectedOutputID := s.ID
	if s.header != nil && s.header.OutputID != "" {
		expectedOutputID = s.header.OutputID
	}
	history, err := replayTranscript(f, expectedOutputID)
	if err != nil {
		return nil, fmt.Errorf("read subtask transcript %q: %w", id, err)
	}
	if encoded, err := json.Marshal(history); err != nil {
		return nil, fmt.Errorf("encode subtask transcript %q: %w", id, err)
	} else if len(encoded) > maxSubtaskResumeBytes {
		return nil, fmt.Errorf("subtask transcript %q exceeds the %d-byte resume limit", id, maxSubtaskResumeBytes)
	}
	return history, nil
}

// finalizedSubtask runs under the parent's output-family lease and management
// lock. Open only a direct child of the stable family, including after rename.
func (s *Store) finalizedSubtask(invocationID, transcript string) (*SubtaskResult, error) {
	name := filepath.Base(transcript)
	dirPath := filepath.Join(s.familyDirLocked(), subtaskDir)
	if invocationID == "" || transcript != filepath.Join(dirPath, name) || filepath.Ext(name) != ".jsonl" {
		return nil, nil
	}
	family, _, err := s.openFamilyRootLocked(false)
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer family.Close()
	dir, err := openSessionChildDirRoot(family, subtaskDir, false)
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer dir.Close()
	info, err := checkRootRegularOrMissing(dir, name, "subtask transcript")
	if err != nil || info == nil {
		return nil, err
	}
	f, err := dir.OpenFile(name, os.O_RDONLY|metadataReadFlags, 0)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	opened, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !os.SameFile(info, opened) {
		return nil, errors.New("subtask transcript changed while opening")
	}
	if err := checkTranscriptLinks(f); err != nil {
		return nil, err
	}
	// Finalization is the child's last newline-terminated record. Reading at
	// most one record from EOF avoids replaying the child's full observations.
	tail := make([]byte, min(opened.Size(), int64(maxRecordBytes)))
	if len(tail) == 0 {
		return nil, nil
	}
	if _, err := f.ReadAt(tail, opened.Size()-int64(len(tail))); err != nil {
		return nil, err
	}
	if tail[len(tail)-1] != '\n' {
		return nil, nil
	}
	line := bytes.TrimRight(tail, "\r\n\t ")
	delimiter := bytes.LastIndexByte(line, '\n')
	if delimiter < 0 {
		return nil, nil
	}
	var last llm.Message
	if json.Unmarshal(line[delimiter+1:], &last) != nil || last.Role != subtaskFinalRole || last.InvocationID != invocationID {
		return nil, nil
	}
	var report SubtaskResult
	if json.Unmarshal([]byte(last.Content), &report) != nil || !report.validFinal(invocationID, transcript) {
		return nil, nil
	}
	return &report, nil
}

func (s *Store) recoverSubtask(start llm.Message) error {
	report, err := s.finalizedSubtask(start.InvocationID, start.Content)
	if err != nil {
		return err
	}
	result := unsettledSubtask(start, true)
	if report != nil {
		result.Content = report.Text()
		result.ToolError = false
	}
	data, err := json.Marshal(result)
	if err != nil {
		return err
	}
	return s.writeRecord(result.Role, data)
}

// RecordSubtaskStart commits the reference before the child's first request.
func (s *Store) RecordSubtaskStart(inv llm.ToolInvocation, transcript string) error {
	return s.Append(llm.Message{
		Role: subtaskStartRole, ToolCallID: inv.ToolCallID, InvocationID: inv.ID, Content: transcript,
	})
}

func unsettledSubtask(start llm.Message, interrupted bool) llm.Message {
	state := "pending"
	if interrupted {
		state = "interrupted"
	}
	report := SubtaskResult{InvocationID: start.InvocationID, Status: state, Transcript: start.Content}
	return llm.Message{
		Role: "tool", Kind: SubtaskResultKind, ToolCallID: start.ToolCallID, InvocationID: start.InvocationID,
		Content: report.Text(), ToolError: interrupted,
		Observation: &llm.ToolObservation{Tool: "delegate", OutputFile: start.Content, Recovery: interrupted},
	}
}

// A child runs in the foreground of one assistant batch. Only an open call in
// the last batch can still accept a result when the writer lease is acquired.
type pendingSubtask struct {
	start      llm.Message // foreground
	background pendingBackgroundSubtasks
}

func (p *pendingSubtask) observe(_ []byte, m llm.Message) {
	p.background.observe(m)
	switch {
	case m.Role == subtaskStartRole:
		p.start = m
	case p.start.Role != "" && (m.Role == "assistant" || IsTurnStart(m) || m.Role == compactMarkerRole ||
		m.Role == clearMarkerRole || m.Role == "tool" && m.InvocationID == p.start.InvocationID):
		p.start = llm.Message{}
	}
}
