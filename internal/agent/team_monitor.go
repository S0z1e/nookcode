package agent

import (
	"encoding/json"
	"fmt"
	"time"

	"nook/internal/session"
	"nook/internal/tools"
)

const defaultTeamStallThreshold = 3 * time.Minute

type TeamTaskCounts struct {
	Pending    int `json:"pending"`
	InProgress int `json:"in_progress"`
	Completed  int `json:"completed"`
	Accepted   int `json:"accepted"`
	Discarded  int `json:"discarded"`
	Blocked    int `json:"blocked"`
}

type TeamHealthReport struct {
	Tasks          TeamTaskCounts       `json:"tasks"`
	Members        []session.TeamMember `json:"members"`
	StalledMembers []string             `json:"stalled_members,omitempty"`
	// OrphanedMembers were recorded as running but have no live run in this
	// process (for example after a restart); the check marks them stopped.
	OrphanedMembers []string `json:"orphaned_members,omitempty"`
	// UnattendedTasks are in_progress with no running delegation; release,
	// re-delegate, or complete them.
	UnattendedTasks  []string `json:"unattended_tasks,omitempty"`
	PendingWorktrees []string `json:"pending_worktrees,omitempty"`
	// UnreachableTasks are pending and depend, directly or transitively, on a
	// discarded or missing task, so they can never start.
	UnreachableTasks []string `json:"unreachable_tasks,omitempty"`
	BlockedDeadlock  bool     `json:"blocked_deadlock,omitempty"`
	CheckedAt        string   `json:"checked_at"`
}

// CheckTeamHealth performs a deterministic (zero-LLM) inspection of the team
// task board, registered members, live subtasks, and unaccepted worktrees.
// Members recorded as running without a live run are marked stopped.
func (c *Config) CheckTeamHealth(stallThreshold time.Duration) (TeamHealthReport, error) {
	return c.CheckTeamHealthFor(c.Session, stallThreshold)
}

// CheckTeamHealthFor inspects team state stored in store against this Config's
// active subtasks. Callers on concurrent goroutines (such as RPC query handlers)
// pass their snapshotted *session.Store to avoid racing on Config.Session.
func (c *Config) CheckTeamHealthFor(store *session.Store, stallThreshold time.Duration) (TeamHealthReport, error) {
	if store == nil {
		return TeamHealthReport{}, fmt.Errorf("team_status requires an active session")
	}
	if stallThreshold <= 0 {
		stallThreshold = defaultTeamStallThreshold
	}
	now := time.Now().UTC()
	report := TeamHealthReport{CheckedAt: now.Format(time.RFC3339Nano)}

	tasks, err := store.ListTeamTasks()
	if err != nil {
		return TeamHealthReport{}, err
	}
	byID := make(map[string]session.TeamTask, len(tasks))
	for _, t := range tasks {
		byID[t.ID] = t
	}
	hasInProgress := false
	for _, t := range tasks {
		switch t.Status {
		case session.TeamTaskPending:
			report.Tasks.Pending++
			if session.TeamTaskBlocked(t, byID) {
				report.Tasks.Blocked++
				if session.TeamTaskUnreachable(t, byID) {
					report.UnreachableTasks = append(report.UnreachableTasks, t.ID)
				}
			}
		case session.TeamTaskInProgress:
			report.Tasks.InProgress++
			hasInProgress = true
			if !c.teamRuns.taskActive(t.ID) {
				report.UnattendedTasks = append(report.UnattendedTasks, t.ID)
			}
		case session.TeamTaskCompleted:
			report.Tasks.Completed++
			if t.WorktreeID != "" || t.WorktreeDir != "" {
				report.PendingWorktrees = append(report.PendingWorktrees, t.ID)
			}
		case session.TeamTaskAccepted:
			report.Tasks.Accepted++
		case session.TeamTaskDiscarded:
			report.Tasks.Discarded++
		}
	}

	members, err := store.ListTeamMembers()
	if err != nil {
		return TeamHealthReport{}, err
	}
	liveByID := make(map[string]SubtaskStatus)
	for _, st := range c.Subtasks() {
		liveByID[st.InvocationID] = st
	}
	for i, m := range members {
		if m.State != session.TeamMemberRunning {
			continue
		}
		st, ok := liveByID[m.InvocationID]
		if !ok {
			m.State = session.TeamMemberStopped
			if err := store.UpdateTeamMemberIf(m.InvocationID, m); err != nil {
				return TeamHealthReport{}, err
			}
			members[i] = m
			report.OrphanedMembers = append(report.OrphanedMembers, m.Name)
			continue
		}
		if !st.LastActivityAt.IsZero() && now.Sub(st.LastActivityAt) >= stallThreshold {
			report.StalledMembers = append(report.StalledMembers, m.Name)
		}
	}

	report.Members = members

	// A running delegation for a team task keeps that task in_progress, so
	// unrelated live subtasks cannot unblock the board and are ignored here.
	if !hasInProgress && report.Tasks.Pending > 0 && report.Tasks.Blocked == report.Tasks.Pending {
		report.BlockedDeadlock = true
	}
	return report, nil
}

func (c *Config) teamStatus(argsJSON string) (tools.ToolResult, error) {
	var args struct {
		StallSeconds int `json:"stall_seconds"`
	}
	if argsJSON != "" {
		if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
			return tools.ToolResult{}, err
		}
	}
	threshold := defaultTeamStallThreshold
	if args.StallSeconds > 0 {
		threshold = time.Duration(args.StallSeconds) * time.Second
	}
	report, err := c.CheckTeamHealth(threshold)
	if err != nil {
		return tools.ToolResult{}, err
	}
	data, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return tools.ToolResult{}, err
	}
	return tools.ToolResult{Text: string(data)}, nil
}
