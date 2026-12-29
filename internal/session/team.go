package session

import (
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"time"
)

const (
	teamDirName       = "team"
	teamTasksFile     = "tasks.json"
	maxTeamStateBytes = 4 * 1024 * 1024
)

const (
	TeamTaskPending    = "pending"
	TeamTaskInProgress = "in_progress"
	TeamTaskCompleted  = "completed"
	TeamTaskAccepted   = "accepted"
	TeamTaskDiscarded  = "discarded"
)

// TeamTask represents one item on the session's shared team task board.
type TeamTask struct {
	ID            string   `json:"id"`
	Title         string   `json:"title"`
	Status        string   `json:"status"`
	Owner         string   `json:"owner,omitempty"`
	DependsOn     []string `json:"depends_on,omitempty"`
	WorktreeID    string   `json:"worktree_id,omitempty"`
	WorktreeDir   string   `json:"worktree_dir,omitempty"`
	ResultSummary string   `json:"result_summary,omitempty"`
	UpdatedAt     string   `json:"updated_at"`
}

// Blocked reports whether the task has any prerequisite that is not yet
// completed or accepted.
func TeamTaskBlocked(task TeamTask, byID map[string]TeamTask) bool {
	for _, depID := range task.DependsOn {
		dep, ok := byID[depID]
		if !ok {
			return true
		}
		if dep.Status != TeamTaskCompleted && dep.Status != TeamTaskAccepted {
			return true
		}
	}
	return false
}

// TeamTaskUnreachable reports whether a task can never become unblocked: a
// dependency, direct or transitive, was discarded or no longer exists.
func TeamTaskUnreachable(task TeamTask, byID map[string]TeamTask) bool {
	return teamTaskUnreachable(task, byID, make(map[string]bool))
}

func teamTaskUnreachable(task TeamTask, byID map[string]TeamTask, seen map[string]bool) bool {
	for _, depID := range task.DependsOn {
		if seen[depID] {
			continue // already found reachable; dependencies are acyclic
		}
		dep, ok := byID[depID]
		if !ok || dep.Status == TeamTaskDiscarded {
			return true
		}
		if dep.Status != TeamTaskCompleted && dep.Status != TeamTaskAccepted && teamTaskUnreachable(dep, byID, seen) {
			return true
		}
		seen[depID] = true
	}
	return false
}

func (s *Store) withTeamTasks(mutate bool, fn func(tasks *[]TeamTask) error) error {
	return s.withOpenManagementLock(func() error {
		family, _, err := s.openFamilyRootLocked(mutate)
		if err != nil {
			if !mutate && os.IsNotExist(err) {
				var empty []TeamTask
				return fn(&empty)
			}
			return err
		}
		defer family.Close()
		dir, err := openSessionChildDirRoot(family, teamDirName, mutate)
		if err != nil {
			if !mutate && os.IsNotExist(err) {
				var empty []TeamTask
				return fn(&empty)
			}
			return err
		}
		defer dir.Close()

		var tasks []TeamTask
		info, statErr := checkRootRegularOrMissing(dir, teamTasksFile, "team tasks")
		if statErr != nil {
			return statErr
		}
		if info != nil {
			f, err := dir.OpenFile(teamTasksFile, os.O_RDONLY|metadataReadFlags, 0)
			if err != nil {
				return err
			}
			opened, err := f.Stat()
			if err != nil || !os.SameFile(info, opened) || checkTranscriptLinks(f) != nil {
				_ = f.Close()
				return fmt.Errorf("%s changed or has unsafe links", teamTasksFile)
			}
			data, readErr := io.ReadAll(io.LimitReader(f, maxTeamStateBytes+1))
			_ = f.Close()
			if readErr != nil {
				return readErr
			}
			if len(data) > maxTeamStateBytes {
				return fmt.Errorf("%s exceeds %d-byte limit", teamTasksFile, maxTeamStateBytes)
			}
			if len(strings.TrimSpace(string(data))) > 0 {
				if err := json.Unmarshal(data, &tasks); err != nil {
					return fmt.Errorf("parse %s: %w", teamTasksFile, err)
				}
			}
		}

		if err := fn(&tasks); err != nil {
			return err
		}
		if !mutate {
			return nil
		}
		data, err := json.MarshalIndent(tasks, "", "  ")
		if err != nil {
			return err
		}
		tmpName := teamTasksFile + ".tmp-" + rand.Text()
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
		if err := dir.Rename(tmpName, teamTasksFile); err != nil {
			_ = dir.Remove(tmpName)
			return err
		}
		return syncRootDirectory(dir)
	})
}

func nowRFC3339() string {
	return time.Now().UTC().Format(time.RFC3339Nano)
}

func (s *Store) CreateTeamTask(title string, dependsOn []string) (TeamTask, error) {
	title = strings.TrimSpace(title)
	if title == "" {
		return TeamTask{}, errors.New("team task requires a non-empty title")
	}
	var created TeamTask
	err := s.withTeamTasks(true, func(tasks *[]TeamTask) error {
		byID := make(map[string]TeamTask, len(*tasks))
		for _, t := range *tasks {
			byID[t.ID] = t
		}
		var deps []string
		for _, d := range dependsOn {
			d = strings.TrimSpace(d)
			if d == "" || slices.Contains(deps, d) {
				continue
			}
			if _, ok := byID[d]; !ok {
				return fmt.Errorf("unknown dependency task %q", d)
			}
			deps = append(deps, d)
		}
		id := fmt.Sprintf("task-%d", len(*tasks)+1)
		created = TeamTask{
			ID:        id,
			Title:     title,
			Status:    TeamTaskPending,
			DependsOn: deps,
			UpdatedAt: nowRFC3339(),
		}
		*tasks = append(*tasks, created)
		return nil
	})
	return created, err
}

func (s *Store) ListTeamTasks() ([]TeamTask, error) {
	var out []TeamTask
	err := s.withTeamTasks(false, func(tasks *[]TeamTask) error {
		out = slices.Clone(*tasks)
		return nil
	})
	return out, err
}

func (s *Store) GetTeamTask(id string) (TeamTask, bool, error) {
	id = strings.TrimSpace(id)
	if id == "" {
		return TeamTask{}, false, errors.New("team task id is empty")
	}
	var found TeamTask
	var ok bool
	err := s.withTeamTasks(false, func(tasks *[]TeamTask) error {
		for _, t := range *tasks {
			if t.ID == id {
				found = t
				ok = true
				return nil
			}
		}
		return nil
	})
	return found, ok, err
}

func blockedTaskError(t TeamTask, byID map[string]TeamTask) error {
	if TeamTaskUnreachable(t, byID) {
		return fmt.Errorf("task %q depends on a discarded or missing task and can never start; discard it or create a new task", t.ID)
	}
	return fmt.Errorf("task %q is blocked by unfinished dependencies", t.ID)
}

func (s *Store) ClaimTeamTask(id, owner string) (TeamTask, error) {
	id = strings.TrimSpace(id)
	owner = strings.TrimSpace(owner)
	if id == "" || owner == "" {
		return TeamTask{}, errors.New("claim requires task id and owner")
	}
	var updated TeamTask
	err := s.withTeamTasks(true, func(tasks *[]TeamTask) error {
		byID := make(map[string]TeamTask, len(*tasks))
		for _, t := range *tasks {
			byID[t.ID] = t
		}
		for i := range *tasks {
			if (*tasks)[i].ID != id {
				continue
			}
			t := &(*tasks)[i]
			if t.Status != TeamTaskPending {
				return fmt.Errorf("task %q cannot be claimed in status %q", id, t.Status)
			}
			if TeamTaskBlocked(*t, byID) {
				return blockedTaskError(*t, byID)
			}
			t.Status = TeamTaskInProgress
			t.Owner = owner
			t.UpdatedAt = nowRFC3339()
			updated = *t
			return nil
		}
		return fmt.Errorf("task %q not found", id)
	})
	return updated, err
}

// StartTeamTask moves a task to in_progress for a delegated run. A pending task
// must have every dependency completed or accepted. An in_progress task (for
// example one the lead claimed first) or a completed task being reworked may be
// restarted; callers must ensure no other live run holds the task. prev is the
// task as it was before the call so a failed run can restore it.
func (s *Store) StartTeamTask(id, owner string) (prev, updated TeamTask, err error) {
	id = strings.TrimSpace(id)
	owner = strings.TrimSpace(owner)
	if id == "" || owner == "" {
		return TeamTask{}, TeamTask{}, errors.New("start requires task id and owner")
	}
	err = s.withTeamTasks(true, func(tasks *[]TeamTask) error {
		byID := make(map[string]TeamTask, len(*tasks))
		for _, t := range *tasks {
			byID[t.ID] = t
		}
		for i := range *tasks {
			if (*tasks)[i].ID != id {
				continue
			}
			t := &(*tasks)[i]
			switch t.Status {
			case TeamTaskPending:
				if TeamTaskBlocked(*t, byID) {
					return blockedTaskError(*t, byID)
				}
			case TeamTaskInProgress, TeamTaskCompleted:
			default:
				return fmt.Errorf("task %q is already settled (%s)", id, t.Status)
			}
			prev = *t
			t.Status = TeamTaskInProgress
			t.Owner = owner
			t.UpdatedAt = nowRFC3339()
			updated = *t
			return nil
		}
		return fmt.Errorf("task %q not found", id)
	})
	return prev, updated, err
}

// RestoreTeamTask puts back the status and owner saved by StartTeamTask after a
// delegated run ends without completing the task. It does nothing when the task
// has left in_progress in the meantime (for example the lead settled it).
func (s *Store) RestoreTeamTask(prev TeamTask) error {
	if prev.ID == "" {
		return nil
	}
	return s.withTeamTasks(true, func(tasks *[]TeamTask) error {
		for i := range *tasks {
			t := &(*tasks)[i]
			if t.ID != prev.ID {
				continue
			}
			if t.Status != TeamTaskInProgress {
				return nil
			}
			t.Status = prev.Status
			t.Owner = prev.Owner
			t.UpdatedAt = nowRFC3339()
			return nil
		}
		return nil
	})
}

// ReleaseTeamTask returns an in_progress task to pending and clears its owner,
// for example after its delegation died with the process.
func (s *Store) ReleaseTeamTask(id string) (TeamTask, error) {
	id = strings.TrimSpace(id)
	if id == "" {
		return TeamTask{}, errors.New("release requires task id")
	}
	var updated TeamTask
	err := s.withTeamTasks(true, func(tasks *[]TeamTask) error {
		for i := range *tasks {
			t := &(*tasks)[i]
			if t.ID != id {
				continue
			}
			if t.Status != TeamTaskInProgress {
				return fmt.Errorf("task %q cannot be released in status %q", id, t.Status)
			}
			t.Status = TeamTaskPending
			t.Owner = ""
			t.UpdatedAt = nowRFC3339()
			updated = *t
			return nil
		}
		return fmt.Errorf("task %q not found", id)
	})
	return updated, err
}

func (s *Store) CompleteTeamTask(id, owner, summary, worktreeID, worktreeDir string) (TeamTask, error) {
	updated, _, _, err := s.CompleteTeamTaskReplace(id, owner, summary, worktreeID, worktreeDir)
	return updated, err
}

// CompleteTeamTaskReplace marks a task completed and returns any previous
// worktree attachment replaced by the new worktreeID/worktreeDir so callers
// can clean up the superseded worktree without leaking it.
func (s *Store) CompleteTeamTaskReplace(id, owner, summary, worktreeID, worktreeDir string) (updated TeamTask, replacedWTID, replacedWTDir string, err error) {
	id = strings.TrimSpace(id)
	if id == "" {
		return TeamTask{}, "", "", errors.New("complete requires task id")
	}
	worktreeID = strings.TrimSpace(worktreeID)
	worktreeDir = strings.TrimSpace(worktreeDir)
	err = s.withTeamTasks(true, func(tasks *[]TeamTask) error {
		for i := range *tasks {
			if (*tasks)[i].ID != id {
				continue
			}
			t := &(*tasks)[i]
			if t.Status == TeamTaskAccepted || t.Status == TeamTaskDiscarded {
				return fmt.Errorf("task %q is already settled (%s)", id, t.Status)
			}
			if t.Status != TeamTaskInProgress {
				return fmt.Errorf("task %q must be claimed (in_progress) before complete (current status: %s)", id, t.Status)
			}
			if owner != "" {
				t.Owner = strings.TrimSpace(owner)
			}
			if summary != "" {
				t.ResultSummary = strings.TrimSpace(summary)
			}
			if worktreeID != "" {
				if t.WorktreeID != "" && t.WorktreeID != worktreeID {
					replacedWTID, replacedWTDir = t.WorktreeID, t.WorktreeDir
				}
				t.WorktreeID = worktreeID
			}
			if worktreeDir != "" {
				if replacedWTDir == "" && t.WorktreeDir != "" && t.WorktreeDir != worktreeDir {
					replacedWTDir = t.WorktreeDir
				}
				t.WorktreeDir = worktreeDir
			}
			t.Status = TeamTaskCompleted
			t.UpdatedAt = nowRFC3339()
			updated = *t
			return nil
		}
		return fmt.Errorf("task %q not found", id)
	})
	return updated, replacedWTID, replacedWTDir, err
}

func (s *Store) SettleTeamTask(id, action string) (TeamTask, error) {
	id = strings.TrimSpace(id)
	action = strings.TrimSpace(action)
	if id == "" {
		return TeamTask{}, errors.New("settle requires task id")
	}
	var targetStatus string
	switch action {
	case "accept":
		targetStatus = TeamTaskAccepted
	case "discard":
		targetStatus = TeamTaskDiscarded
	default:
		return TeamTask{}, fmt.Errorf("invalid settle action %q (want accept or discard)", action)
	}
	var updated TeamTask
	err := s.withTeamTasks(true, func(tasks *[]TeamTask) error {
		for i := range *tasks {
			if (*tasks)[i].ID != id {
				continue
			}
			t := &(*tasks)[i]
			if t.Status == TeamTaskAccepted || t.Status == TeamTaskDiscarded {
				return fmt.Errorf("task %q is already settled (%s)", id, t.Status)
			}
			if targetStatus == TeamTaskAccepted && t.Status != TeamTaskCompleted {
				return fmt.Errorf("task %q must be completed before accept (current status: %s)", id, t.Status)
			}
			t.Status = targetStatus
			t.UpdatedAt = nowRFC3339()
			updated = *t
			return nil
		}
		return fmt.Errorf("task %q not found", id)
	})
	return updated, err
}
