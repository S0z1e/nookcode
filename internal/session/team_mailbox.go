package session

import (
	"bufio"
	"bytes"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
)

const (
	teamMembersFile        = "members.json"
	teamMailboxDir         = "mailbox"
	maxTeamMessageBytes    = 8192
	maxTeamMailboxMessages = 200
	maxTeamMailboxBytes    = 256 * 1024
	// maxTeamMailboxFileBytes caps a mailbox file on disk. An append that
	// would pass it first rewrites the file down to its newest
	// maxTeamMailboxBytes, which is all a read returns anyway.
	maxTeamMailboxFileBytes = 1 << 20
)

const (
	TeamMemberRunning = "running"
	TeamMemberDone    = "done"
	TeamMemberStopped = "stopped"
)

// TeamMember tracks a named teammate participating in the session's team.
type TeamMember struct {
	Name         string `json:"name"`
	Profile      string `json:"profile,omitempty"`
	InvocationID string `json:"invocation_id,omitempty"`
	Transcript   string `json:"transcript,omitempty"`
	WorktreeID   string `json:"worktree_id,omitempty"`
	State        string `json:"state"`
	UpdatedAt    string `json:"updated_at"`
}

// TeamMessage is one direct mailbox message between named members (or "lead").
type TeamMessage struct {
	From      string `json:"from"`
	To        string `json:"to"`
	Body      string `json:"body"`
	Timestamp string `json:"timestamp"`
}

// ValidateTeamMemberName enforces a safe identifier usable as a mailbox filename.
func ValidateTeamMemberName(name string) error {
	name = strings.TrimSpace(name)
	if len(name) == 0 || len(name) > 32 {
		return fmt.Errorf("invalid team member name %q (length must be 1..32)", name)
	}
	for i := 0; i < len(name); i++ {
		c := name[i]
		ok := (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_'
		if !ok || (i == 0 && (c == '-' || c == '_')) {
			return fmt.Errorf("invalid team member name %q (use lowercase a-z, 0-9, -, _)", name)
		}
	}
	return nil
}

func (s *Store) withTeamMembers(mutate bool, fn func(members *[]TeamMember) error) error {
	return s.withOpenManagementLock(func() error {
		family, _, err := s.openFamilyRootLocked(mutate)
		if err != nil {
			if !mutate && os.IsNotExist(err) {
				var empty []TeamMember
				return fn(&empty)
			}
			return err
		}
		defer family.Close()
		dir, err := openSessionChildDirRoot(family, teamDirName, mutate)
		if err != nil {
			if !mutate && os.IsNotExist(err) {
				var empty []TeamMember
				return fn(&empty)
			}
			return err
		}
		defer dir.Close()

		var members []TeamMember
		info, statErr := checkRootRegularOrMissing(dir, teamMembersFile, "team members")
		if statErr != nil {
			return statErr
		}
		if info != nil {
			f, err := dir.OpenFile(teamMembersFile, os.O_RDONLY|metadataReadFlags, 0)
			if err != nil {
				return err
			}
			opened, err := f.Stat()
			if err != nil || !os.SameFile(info, opened) || checkTranscriptLinks(f) != nil {
				_ = f.Close()
				return fmt.Errorf("%s changed or has unsafe links", teamMembersFile)
			}
			data, readErr := io.ReadAll(io.LimitReader(f, maxTeamStateBytes+1))
			_ = f.Close()
			if readErr != nil {
				return readErr
			}
			if len(data) > maxTeamStateBytes {
				return fmt.Errorf("%s exceeds %d-byte limit", teamMembersFile, maxTeamStateBytes)
			}
			if len(strings.TrimSpace(string(data))) > 0 {
				if err := json.Unmarshal(data, &members); err != nil {
					return fmt.Errorf("parse %s: %w", teamMembersFile, err)
				}
			}
		}

		if err := fn(&members); err != nil {
			return err
		}
		if !mutate {
			return nil
		}
		data, err := json.MarshalIndent(members, "", "  ")
		if err != nil {
			return err
		}
		tmpName := teamMembersFile + ".tmp-" + rand.Text()
		tf, err := dir.OpenFile(tmpName, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
		if err != nil {
			return err
		}
		if _, err := tf.Write(append(data, '\n')); err != nil {
			_ = tf.Close()
			_ = dir.Remove(tmpName)
			return err
		}
		if err := errors.Join(tf.Sync(), tf.Close()); err != nil {
			_ = dir.Remove(tmpName)
			return err
		}
		if err := dir.Rename(tmpName, teamMembersFile); err != nil {
			_ = dir.Remove(tmpName)
			return err
		}
		return syncRootDirectory(dir)
	})
}

func (s *Store) UpsertTeamMember(m TeamMember) error {
	m.Name = strings.TrimSpace(m.Name)
	if err := ValidateTeamMemberName(m.Name); err != nil {
		return err
	}
	if m.State == "" {
		m.State = TeamMemberRunning
	}
	m.UpdatedAt = nowRFC3339()
	return s.withTeamMembers(true, func(members *[]TeamMember) error {
		for i := range *members {
			if (*members)[i].Name == m.Name {
				(*members)[i] = m
				return nil
			}
		}
		*members = append(*members, m)
		return nil
	})
}

// UpdateTeamMemberIf replaces the named member only while its record still
// belongs to invocationID, so a finished run cannot overwrite a newer run that
// reused the name. A missing record is created.
func (s *Store) UpdateTeamMemberIf(invocationID string, m TeamMember) error {
	m.Name = strings.TrimSpace(m.Name)
	if err := ValidateTeamMemberName(m.Name); err != nil {
		return err
	}
	if m.State == "" {
		m.State = TeamMemberRunning
	}
	m.UpdatedAt = nowRFC3339()
	return s.withTeamMembers(true, func(members *[]TeamMember) error {
		for i := range *members {
			if (*members)[i].Name != m.Name {
				continue
			}
			if (*members)[i].InvocationID != invocationID {
				return nil
			}
			(*members)[i] = m
			return nil
		}
		*members = append(*members, m)
		return nil
	})
}

func (s *Store) ListTeamMembers() ([]TeamMember, error) {
	var out []TeamMember
	err := s.withTeamMembers(false, func(members *[]TeamMember) error {
		out = slices.Clone(*members)
		return nil
	})
	return out, err
}

func (s *Store) GetTeamMember(name string) (TeamMember, bool, error) {
	name = strings.TrimSpace(name)
	if err := ValidateTeamMemberName(name); err != nil {
		return TeamMember{}, false, err
	}
	var found TeamMember
	var ok bool
	err := s.withTeamMembers(false, func(members *[]TeamMember) error {
		for _, m := range *members {
			if m.Name == name {
				found = m
				ok = true
				return nil
			}
		}
		return nil
	})
	return found, ok, err
}

func (s *Store) SendTeamMessage(from, to, body string) (TeamMessage, error) {
	from = strings.TrimSpace(from)
	if from == "" {
		from = "lead"
	}
	to = strings.TrimSpace(to)
	body = strings.TrimSpace(body)
	if err := ValidateTeamMemberName(from); err != nil {
		return TeamMessage{}, fmt.Errorf("sender: %w", err)
	}
	if err := ValidateTeamMemberName(to); err != nil {
		return TeamMessage{}, fmt.Errorf("recipient: %w", err)
	}
	if body == "" {
		return TeamMessage{}, errors.New("team message body cannot be empty")
	}
	if len(body) > maxTeamMessageBytes {
		return TeamMessage{}, fmt.Errorf("team message body exceeds %d-byte limit", maxTeamMessageBytes)
	}
	msg := TeamMessage{From: from, To: to, Body: body, Timestamp: nowRFC3339()}
	line, err := json.Marshal(msg)
	if err != nil {
		return TeamMessage{}, err
	}
	line = append(line, '\n')
	err = s.withOpenManagementLock(func() error {
		family, _, err := s.openFamilyRootLocked(true)
		if err != nil {
			return err
		}
		defer family.Close()
		teamDir, err := openSessionChildDirRoot(family, teamDirName, true)
		if err != nil {
			return err
		}
		defer teamDir.Close()
		mbDir, err := openSessionChildDirRoot(teamDir, teamMailboxDir, true)
		if err != nil {
			return err
		}
		defer mbDir.Close()
		fileName := to + ".jsonl"
		info, err := checkRootRegularOrMissing(mbDir, fileName, "team mailbox")
		if err != nil {
			return err
		}
		if info != nil && info.Size()+int64(len(line)) > maxTeamMailboxFileBytes {
			return compactTeamMailbox(mbDir, fileName, info, line)
		}
		f, err := mbDir.OpenFile(fileName, os.O_CREATE|os.O_APPEND|os.O_WRONLY|metadataReadFlags, 0600)
		if err != nil {
			return err
		}
		opened, err := f.Stat()
		if err != nil || (info != nil && !os.SameFile(info, opened)) || checkTranscriptLinks(f) != nil {
			_ = f.Close()
			return fmt.Errorf("mailbox %s changed or has unsafe links", fileName)
		}
		if _, err := f.Write(line); err != nil {
			return errors.Join(err, f.Close())
		}
		return errors.Join(f.Sync(), f.Close(), syncRootDirectory(mbDir))
	})
	return msg, err
}

// compactTeamMailbox atomically replaces a full mailbox with its newest whole
// lines, up to maxTeamMailboxBytes, followed by line.
func compactTeamMailbox(mbDir *os.Root, fileName string, info os.FileInfo, line []byte) error {
	f, err := mbDir.OpenFile(fileName, os.O_RDONLY|metadataReadFlags, 0)
	if err != nil {
		return err
	}
	opened, err := f.Stat()
	if err != nil || !os.SameFile(info, opened) || checkTranscriptLinks(f) != nil {
		_ = f.Close()
		return fmt.Errorf("mailbox %s changed or has unsafe links", fileName)
	}
	start := max(opened.Size()-maxTeamMailboxBytes, 0)
	tail := make([]byte, opened.Size()-start)
	_, err = f.ReadAt(tail, start)
	_ = f.Close()
	if err != nil && !errors.Is(err, io.EOF) {
		return err
	}
	if start > 0 {
		// Drop the partial line the window starts in.
		if i := bytes.IndexByte(tail, '\n'); i >= 0 {
			tail = tail[i+1:]
		} else {
			tail = nil
		}
	}
	tmpName := fileName + ".tmp-" + rand.Text()
	tf, err := mbDir.OpenFile(tmpName, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	_, err = tf.Write(append(tail, line...))
	if err = errors.Join(err, tf.Sync(), tf.Close()); err != nil {
		_ = mbDir.Remove(tmpName)
		return err
	}
	if err := mbDir.Rename(tmpName, fileName); err != nil {
		_ = mbDir.Remove(tmpName)
		return err
	}
	return syncRootDirectory(mbDir)
}

func (s *Store) ReadTeamMailbox(name string) ([]TeamMessage, error) {
	msgs, _, err := s.ReadTeamMailboxTail(name)
	return msgs, err
}

// ReadTeamMailboxTail returns up to the most recent maxTeamMailboxMessages
// messages fitting within maxTeamMailboxBytes, reporting truncated=true if
// older, oversized, or unparseable entries were omitted.
func (s *Store) ReadTeamMailboxTail(name string) ([]TeamMessage, bool, error) {
	name = strings.TrimSpace(name)
	if name == "" {
		name = "lead"
	}
	if err := ValidateTeamMemberName(name); err != nil {
		return nil, false, err
	}
	var out []TeamMessage
	truncated := false
	err := s.withOpenManagementLock(func() error {
		family, _, err := s.openFamilyRootLocked(false)
		if err != nil {
			if os.IsNotExist(err) {
				return nil
			}
			return err
		}
		defer family.Close()
		teamDir, err := openSessionChildDirRoot(family, teamDirName, false)
		if err != nil {
			if os.IsNotExist(err) {
				return nil
			}
			return err
		}
		defer teamDir.Close()
		mbDir, err := openSessionChildDirRoot(teamDir, teamMailboxDir, false)
		if err != nil {
			if os.IsNotExist(err) {
				return nil
			}
			return err
		}
		defer mbDir.Close()
		fileName := name + ".jsonl"
		info, err := checkRootRegularOrMissing(mbDir, fileName, "team mailbox")
		if err != nil {
			return err
		}
		if info == nil {
			return nil
		}
		f, err := mbDir.OpenFile(fileName, os.O_RDONLY|metadataReadFlags, 0)
		if err != nil {
			if os.IsNotExist(err) {
				return nil
			}
			return err
		}
		defer f.Close()
		opened, err := f.Stat()
		if err != nil || !os.SameFile(info, opened) || checkTranscriptLinks(f) != nil {
			return fmt.Errorf("mailbox %s changed or has unsafe links", fileName)
		}
		scanner := bufio.NewScanner(f)
		scanner.Buffer(make([]byte, 16*1024), maxRecordBytes)
		var sizes []int
		totalBytes := 0
		for scanner.Scan() {
			raw := bytes.TrimSpace(scanner.Bytes())
			if len(raw) == 0 {
				continue
			}
			var m TeamMessage
			if err := json.Unmarshal(raw, &m); err != nil {
				// A torn or corrupt line (for example from a crash mid-append)
				// must not hide every other message in the mailbox.
				truncated = true
				continue
			}
			sz := len(raw)
			if sz > maxTeamMailboxBytes {
				out = nil
				sizes = nil
				totalBytes = 0
				truncated = true
				continue
			}
			out = append(out, m)
			sizes = append(sizes, sz)
			totalBytes += sz
			drop := 0
			for len(out)-drop > maxTeamMailboxMessages || totalBytes > maxTeamMailboxBytes {
				totalBytes -= sizes[drop]
				drop++
				truncated = true
			}
			if drop > 0 {
				kept := len(out) - drop
				copy(out, out[drop:])
				clear(out[kept:])
				out = out[:kept]
				copy(sizes, sizes[drop:])
				sizes = sizes[:kept]
			}
		}
		return scanner.Err()
	})
	return out, truncated, err
}
