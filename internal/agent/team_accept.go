package agent

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"nook/internal/session"
	"nook/internal/tools"
)

const gitSymlinkMode = "120000"

// appliedTaskPatch is a task's change set already applied to the workspace. It
// can be reverted while the accept has not been recorded yet.
type appliedTaskPatch struct {
	repoRoot string
	path     string
	files    []string
}

func (p *appliedTaskPatch) revert() error {
	if p == nil || p.path == "" {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), worktreeGitTimeout)
	defer cancel()
	_, err := runGit(ctx, p.repoRoot, "apply", "-R", "--binary", "--whitespace=nowarn", p.path)
	return err
}

func (p *appliedTaskPatch) close() {
	if p != nil && p.path != "" {
		_ = os.Remove(p.path)
	}
}

// worktreeChange is one entry of `git diff --raw`.
type worktreeChange struct {
	path string
	mode string // destination mode; 000000 when deleted
	blob string // destination blob
}

// parseRawDiff reads `git diff --raw -z --no-renames` output.
func parseRawDiff(out string) ([]worktreeChange, error) {
	fields := strings.Split(out, "\x00")
	var changes []worktreeChange
	for i := 0; i < len(fields); i++ {
		meta := fields[i]
		if meta == "" {
			continue
		}
		parts := strings.Fields(strings.TrimPrefix(meta, ":"))
		if !strings.HasPrefix(meta, ":") || len(parts) < 5 || i+1 >= len(fields) {
			return nil, fmt.Errorf("unexpected git diff --raw entry %q", meta)
		}
		i++
		changes = append(changes, worktreeChange{path: fields[i], mode: parts[1], blob: parts[3]})
	}
	return changes, nil
}

// symlinkEscapes reports whether a link at linkRel (relative to the
// workspace) with the given target would point outside the workspace.
func symlinkEscapes(linkRel, target string) bool {
	if target == "" || filepath.IsAbs(target) || filepath.VolumeName(target) != "" || strings.HasPrefix(target, "/") {
		return true
	}
	return !filepath.IsLocal(filepath.Join(filepath.Dir(linkRel), filepath.FromSlash(target)))
}

// applyTaskWorktree applies the changes a completed task made in its kept
// worktree to the parent workspace. git apply is all-or-nothing, so on any
// conflict the workspace is untouched and the task stays completed with its
// worktree. The caller closes the result and reverts it if the accept cannot
// be recorded.
func (c *Config) applyTaskWorktree(task session.TeamTask) (*appliedTaskPatch, error) {
	if task.WorktreeDir == "" {
		return nil, nil
	}
	if c.ActiveToolMode() == ToolModePlan {
		return nil, errors.New("accepting a task with a worktree writes to the workspace and is not available in plan mode")
	}
	if c.Exec == nil || c.Exec.Root == "" {
		return nil, errors.New("accept requires a workspace")
	}
	if !strings.HasPrefix(filepath.Base(filepath.Dir(filepath.Clean(task.WorktreeDir))), "gmh-worktree-") {
		return nil, fmt.Errorf("task %q worktree %s is not a delegation worktree", task.ID, task.WorktreeDir)
	}
	if info, err := os.Stat(task.WorktreeDir); err != nil || !info.IsDir() {
		return nil, fmt.Errorf("task %q worktree %s is missing; discard the task or delegate it again", task.ID, task.WorktreeDir)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*worktreeGitTimeout)
	defer cancel()
	top, err := runGit(ctx, c.Exec.Root, "rev-parse", "--show-toplevel")
	if err != nil {
		return nil, fmt.Errorf("accept requires a git workspace: %w", err)
	}
	repoRoot := strings.TrimSpace(top)
	wt := &worktreeHandle{dir: task.WorktreeDir, repoRoot: repoRoot, tmpBase: filepath.Dir(filepath.Clean(task.WorktreeDir))}
	if err := wt.stageAll(ctx); err != nil {
		return nil, fmt.Errorf("stage worktree changes: %w", err)
	}
	base := wt.changeBase()
	raw, err := wt.git(ctx, "diff", "--cached", "--raw", "-z", "--no-renames", "--no-ext-diff", base)
	if err != nil {
		return nil, fmt.Errorf("list worktree changes: %w", err)
	}
	changes, err := parseRawDiff(raw)
	if err != nil {
		return nil, fmt.Errorf("list worktree changes: %w", err)
	}
	workspaceRoot := c.Exec.Root
	if resolved, err := filepath.EvalSymlinks(workspaceRoot); err == nil {
		workspaceRoot = resolved // git reports the canonical top level
	}
	var files []string
	for _, ch := range changes {
		rel := ch.path
		inWorkspace, err := filepath.Rel(workspaceRoot, filepath.Join(repoRoot, rel))
		if err != nil || inWorkspace == ".." || strings.HasPrefix(inWorkspace, ".."+string(filepath.Separator)) {
			return nil, fmt.Errorf("task %q changes %s outside the workspace; apply it manually from %s", task.ID, rel, task.WorktreeDir)
		}
		if tools.IsProtectedWorkspacePath(c.Exec.Root, inWorkspace) {
			return nil, fmt.Errorf("task %q changes protected path %s; review and apply it manually from %s", task.ID, rel, task.WorktreeDir)
		}
		if ch.mode == gitSymlinkMode {
			target, err := wt.git(ctx, "cat-file", "blob", ch.blob)
			if err != nil {
				return nil, fmt.Errorf("read symlink %s: %w", rel, err)
			}
			if symlinkEscapes(inWorkspace, target) {
				return nil, fmt.Errorf("task %q adds symlink %s pointing outside the workspace (%s); review and apply it manually from %s", task.ID, rel, target, task.WorktreeDir)
			}
		}
		files = append(files, rel)
	}
	if len(files) == 0 {
		return nil, nil
	}
	f, err := os.CreateTemp("", "nook-accept-*.patch")
	if err != nil {
		return nil, err
	}
	patchPath := f.Name()
	_ = f.Close()
	applied := &appliedTaskPatch{repoRoot: repoRoot, path: patchPath, files: files}
	if _, err := wt.git(ctx, "diff", "--cached", "--binary", "--no-color", "--no-ext-diff", "--no-renames", "--output="+patchPath, base); err != nil {
		applied.close()
		return nil, fmt.Errorf("build worktree patch: %w", err)
	}
	if _, err := runGit(ctx, repoRoot, "apply", "--binary", "--whitespace=nowarn", patchPath); err != nil {
		applied.close()
		return nil, fmt.Errorf("task %q does not apply cleanly to the workspace (it changed since the delegation started?); nothing was written: %w", task.ID, err)
	}
	return applied, nil
}
