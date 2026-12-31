package agent

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"nook/internal/textutil"
)

const (
	worktreeGitTimeout    = 30 * time.Second
	worktreeMaxDiffBytes  = 2048
	worktreeMaxFilesBytes = 1024
	// worktreeMaxPatchBytes bounds the full patch saved for the parent.
	worktreeMaxPatchBytes = 16 << 20
	// worktreeMaxUntrackedBytes bounds how much untracked (not ignored) parent
	// content is copied into a new worktree.
	worktreeMaxUntrackedBytes = 64 << 20
	// worktreeBaseFile, inside the temp base next to the worktree, records the
	// commit the child started from so its changes can be diffed after restarts.
	worktreeBaseFile = "base"
	// worktreeGitDirFile, next to worktreeBaseFile, records the worktree's
	// administrative Git directory inside the parent repository. The child can
	// rewrite the worktree's .git file, so host-side Git never trusts it.
	worktreeGitDirFile = "gitdir"
)

// worktreeSafeGitArgs keep host-side Git in a child-written worktree from
// starting programs the repository configuration might name.
var worktreeSafeGitArgs = []string{"-c", "core.fsmonitor=false", "-c", "core.hooksPath=" + os.DevNull}

type worktreeHandle struct {
	id       string
	repoRoot string
	tmpBase  string
	dir      string
	root     string // dir plus the workspace's path inside the repository
	base     string // commit the child started from; empty means HEAD
	gitDir   string // administrative Git directory; empty means read worktreeGitDirFile
	keep     bool
	patch    string // summary line naming the saved full patch, if any
	owner    string // subtask ID of the latest run that kept it; continue reuses it
}

type worktreeRegistry struct {
	mu   sync.Mutex
	byID map[string]*worktreeHandle
}

func (r *worktreeRegistry) register(wt *worktreeHandle) {
	if wt == nil || wt.id == "" {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.byID == nil {
		r.byID = make(map[string]*worktreeHandle)
	}
	r.byID[wt.id] = wt
}

func (r *worktreeRegistry) take(id string) (*worktreeHandle, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	wt, ok := r.byID[id]
	if ok {
		delete(r.byID, id)
	}
	return wt, ok
}

// takeOwnedBy removes and returns the worktree kept by subtask owner.
func (r *worktreeRegistry) takeOwnedBy(owner string) (*worktreeHandle, bool) {
	if owner == "" {
		return nil, false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	for id, wt := range r.byID {
		if wt.owner == owner {
			delete(r.byID, id)
			return wt, true
		}
	}
	return nil, false
}

func (r *worktreeRegistry) list() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]string, 0, len(r.byID))
	for id := range r.byID {
		out = append(out, id)
	}
	return out
}

// removeAll deletes every registered worktree from disk.
func (r *worktreeRegistry) removeAll() {
	r.mu.Lock()
	list := r.byID
	r.byID = nil
	r.mu.Unlock()
	for _, wt := range list {
		wt.keep = false
		wt.cleanup()
	}
}

func (r *worktreeRegistry) clear() {
	r.mu.Lock()
	r.byID = nil
	r.mu.Unlock()
}

func runGit(ctx context.Context, dir string, args ...string) (string, error) {
	return runGitEnv(ctx, dir, nil, args...)
}

func runGitEnv(ctx context.Context, dir string, env []string, args ...string) (string, error) {
	cctx, cancel := context.WithTimeout(ctx, worktreeGitTimeout)
	defer cancel()
	cmd := exec.CommandContext(cctx, "git", append([]string{"-C", dir}, args...)...)
	if env != nil {
		cmd.Env = env
	}
	var out, errBuf bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &errBuf
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(errBuf.String())
		if msg == "" {
			msg = err.Error()
		}
		return "", fmt.Errorf("git %s: %s", strings.Join(args, " "), msg)
	}
	return out.String(), nil
}

// createWorktree creates an isolated detached git worktree at HEAD so a
// writable subagent can edit files and run commands without touching the
// parent workspace working tree.
func createWorktree(ctx context.Context, workspaceRoot string, keep bool) (*worktreeHandle, error) {
	topOut, err := runGit(ctx, workspaceRoot, "rev-parse", "--show-toplevel")
	if err != nil {
		return nil, fmt.Errorf("writable delegation requires a git repository: %w", err)
	}
	repoRoot := strings.TrimSpace(topOut)
	if repoRoot == "" {
		return nil, errors.New("writable delegation requires a git repository")
	}
	if _, err := runGit(ctx, repoRoot, "rev-parse", "--verify", "HEAD"); err != nil {
		return nil, fmt.Errorf("writable delegation requires at least one commit (HEAD): %w", err)
	}
	// A workspace below the repository top level maps to the same
	// subdirectory of the worktree, so the child keeps the parent's scope.
	prefixOut, err := runGit(ctx, workspaceRoot, "rev-parse", "--show-prefix")
	if err != nil {
		return nil, fmt.Errorf("locate workspace inside the repository: %w", err)
	}
	prefix := filepath.FromSlash(strings.TrimSuffix(strings.TrimSpace(prefixOut), "/"))
	if !filepath.IsLocal(prefix) && prefix != "" {
		return nil, fmt.Errorf("workspace path %q is not inside the repository", prefix)
	}
	tmpBase, err := os.MkdirTemp("", "gmh-worktree-*")
	if err != nil {
		return nil, fmt.Errorf("create worktree temp dir: %w", err)
	}
	wtDir := filepath.Join(tmpBase, "wt")
	if _, err := runGit(ctx, repoRoot, "worktree", "add", "--detach", wtDir, "HEAD"); err != nil {
		_ = os.RemoveAll(tmpBase)
		return nil, fmt.Errorf("create git worktree: %w", err)
	}
	canonical := wtDir
	if resolved, err := filepath.EvalSymlinks(wtDir); err == nil {
		canonical = resolved
	}
	wt := &worktreeHandle{
		id:       filepath.Base(tmpBase),
		repoRoot: repoRoot,
		tmpBase:  tmpBase,
		dir:      canonical,
		keep:     keep,
	}
	// Record the administrative directory before the child can touch .git.
	gitDir, err := runGit(ctx, canonical, "rev-parse", "--absolute-git-dir")
	if err == nil {
		wt.gitDir = strings.TrimSpace(gitDir)
		err = os.WriteFile(filepath.Join(tmpBase, worktreeGitDirFile), []byte(wt.gitDir+"\n"), 0600)
	}
	if err != nil {
		wt.keep = false
		wt.cleanup()
		return nil, fmt.Errorf("record worktree git directory: %w", err)
	}
	base, err := snapshotParentChanges(ctx, repoRoot, canonical, tmpBase)
	if err != nil {
		wt.keep = false
		wt.cleanup()
		return nil, fmt.Errorf("copy uncommitted changes into worktree: %w", err)
	}
	wt.base = base
	wt.root = filepath.Join(canonical, prefix)
	if err := os.MkdirAll(wt.root, 0o755); err != nil {
		wt.keep = false
		wt.cleanup()
		return nil, fmt.Errorf("create workspace directory in worktree: %w", err)
	}
	if err := os.WriteFile(filepath.Join(tmpBase, worktreeBaseFile), []byte(base+"\n"), 0600); err != nil {
		wt.keep = false
		wt.cleanup()
		return nil, fmt.Errorf("record worktree base: %w", err)
	}
	return wt, nil
}

// snapshotParentChanges copies the parent's uncommitted tracked changes and
// untracked, non-ignored files into the new worktree and commits them there,
// so the child starts from what the user sees and its own changes can be
// diffed against that commit. It returns the base commit.
func snapshotParentChanges(ctx context.Context, repoRoot, wtDir, tmpBase string) (string, error) {
	// Write the patch straight to disk: tracked binary changes can be large.
	patchFile := filepath.Join(tmpBase, "parent.patch")
	defer os.Remove(patchFile)
	if _, err := runGit(ctx, repoRoot, "diff", "--binary", "--no-color", "--ignore-submodules", "--output="+patchFile, "HEAD"); err != nil {
		return "", err
	}
	changed := false
	if info, err := os.Stat(patchFile); err != nil {
		return "", err
	} else if info.Size() > 0 {
		if _, err := runGit(ctx, wtDir, "apply", "--binary", "--whitespace=nowarn", patchFile); err != nil {
			return "", err
		}
		changed = true
	}
	list, err := runGit(ctx, repoRoot, "ls-files", "--others", "--exclude-standard", "-z")
	if err != nil {
		return "", err
	}
	var copied int64
	for _, rel := range strings.Split(list, "\x00") {
		if rel == "" || strings.HasSuffix(rel, "/") {
			continue // nested repositories are listed as directories
		}
		n, err := copyUntracked(filepath.Join(repoRoot, rel), filepath.Join(wtDir, rel), worktreeMaxUntrackedBytes-copied)
		if err != nil {
			return "", err
		}
		copied += n
		changed = true
	}
	if !changed {
		head, err := runGit(ctx, wtDir, "rev-parse", "HEAD")
		return strings.TrimSpace(head), err
	}
	if _, err := runGit(ctx, wtDir, "add", "-A"); err != nil {
		return "", err
	}
	if _, err := runGit(ctx, wtDir,
		"-c", "user.name=nook", "-c", "user.email=nook@localhost",
		"-c", "commit.gpgsign=false", "-c", "core.hooksPath="+os.DevNull,
		"commit", "--no-verify", "-q", "-m", "nook: parent working tree snapshot"); err != nil {
		return "", err
	}
	head, err := runGit(ctx, wtDir, "rev-parse", "HEAD")
	return strings.TrimSpace(head), err
}

var errUntrackedTooLarge = fmt.Errorf("untracked files exceed %d bytes; commit, ignore, or remove them first", worktreeMaxUntrackedBytes)

// copyUntracked copies one regular file or symlink and returns the bytes
// copied. It refuses, without reading past it, a file over the remaining budget.
func copyUntracked(src, dst string, budget int64) (int64, error) {
	info, err := os.Lstat(src)
	if err != nil {
		if os.IsNotExist(err) {
			return 0, nil // removed since it was listed
		}
		return 0, err
	}
	switch {
	case info.Mode()&os.ModeSymlink != 0:
		target, err := os.Readlink(src)
		if err != nil {
			return 0, err
		}
		if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
			return 0, err
		}
		return 0, os.Symlink(target, dst)
	case info.Mode().IsRegular():
		if info.Size() > budget {
			return 0, errUntrackedTooLarge
		}
		if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
			return 0, err
		}
		return copyFileLimited(src, dst, info.Mode().Perm(), budget)
	default:
		return 0, nil
	}
}

func copyFileLimited(src, dst string, perm os.FileMode, budget int64) (int64, error) {
	in, err := os.Open(src)
	if err != nil {
		return 0, err
	}
	defer in.Close()
	out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, perm)
	if err != nil {
		return 0, err
	}
	n, err := io.Copy(out, io.LimitReader(in, budget+1))
	if closeErr := out.Close(); err == nil {
		err = closeErr
	}
	if err == nil && n > budget {
		err = errUntrackedTooLarge // the file grew after it was listed
	}
	return n, err
}

// changeBase returns the commit the child's changes are measured against.
func (w *worktreeHandle) changeBase() string {
	if w.base != "" {
		return w.base
	}
	if data, err := os.ReadFile(filepath.Join(w.tmpBase, worktreeBaseFile)); err == nil {
		if base := strings.TrimSpace(string(data)); base != "" {
			return base
		}
	}
	return "HEAD"
}

// adminDir returns the worktree's administrative Git directory: the one
// recorded at creation or, for a worktree created before it was recorded, the
// parent repository's entry whose gitdir names this worktree.
func (w *worktreeHandle) adminDir(ctx context.Context) (string, error) {
	if w.gitDir != "" {
		return w.gitDir, nil
	}
	if data, err := os.ReadFile(filepath.Join(w.tmpBase, worktreeGitDirFile)); err == nil {
		if dir := strings.TrimSpace(string(data)); filepath.IsAbs(dir) {
			w.gitDir = dir
			return dir, nil
		}
	}
	if w.repoRoot == "" {
		return "", fmt.Errorf("worktree %s has no recorded git directory", w.dir)
	}
	common, err := runGit(ctx, w.repoRoot, "rev-parse", "--path-format=absolute", "--git-common-dir")
	if err != nil {
		return "", err
	}
	admin := filepath.Join(strings.TrimSpace(common), "worktrees")
	entries, err := os.ReadDir(admin)
	if err != nil {
		return "", fmt.Errorf("worktree %s is not registered with the repository: %w", w.dir, err)
	}
	want := canonicalPath(filepath.Join(w.dir, ".git"))
	for _, e := range entries {
		data, err := os.ReadFile(filepath.Join(admin, e.Name(), "gitdir"))
		if err == nil && canonicalPath(strings.TrimSpace(string(data))) == want {
			w.gitDir = filepath.Join(admin, e.Name())
			return w.gitDir, nil
		}
	}
	return "", fmt.Errorf("worktree %s is not registered with the repository", w.dir)
}

func canonicalPath(p string) string {
	if resolved, err := filepath.EvalSymlinks(p); err == nil {
		return resolved
	}
	return filepath.Clean(p)
}

// git runs Git on the host in a worktree the child has written to. The Git
// directory and work tree are passed explicitly so a rewritten .git file
// cannot point Git at child-written configuration.
func (w *worktreeHandle) git(ctx context.Context, args ...string) (string, error) {
	gitDir, err := w.adminDir(ctx)
	if err != nil {
		return "", err
	}
	env := append(os.Environ(), "GIT_DIR="+gitDir, "GIT_WORK_TREE="+w.dir)
	return runGitEnv(ctx, w.dir, env, append(slices.Clone(worktreeSafeGitArgs), args...)...)
}

// stageAll stages every change in the worktree, including new files, so a
// cached diff against changeBase covers all of the child's work.
func (w *worktreeHandle) stageAll(ctx context.Context) error {
	_, err := w.git(ctx, "add", "-A")
	return err
}

func (w *worktreeHandle) summary(ctx context.Context) string {
	if w == nil {
		return ""
	}
	var b strings.Builder
	b.WriteString("[Worktree Summary]\n")
	if w.id != "" {
		fmt.Fprintf(&b, "Worktree ID: %s\n", w.id)
	}
	if w.keep {
		b.WriteString("Worktree (kept): ")
		b.WriteString(w.dir)
		b.WriteByte('\n')
	} else {
		b.WriteString("Worktree: cleaned up after run\n")
	}
	if w.patch != "" {
		b.WriteString(w.patch)
		b.WriteByte('\n')
	}

	base := w.changeBase()
	var status string
	statusErr := w.stageAll(ctx)
	if statusErr == nil {
		status, statusErr = w.git(ctx, "diff", "--cached", "--name-status", "--no-color", "--no-ext-diff", base)
	}
	status = strings.TrimSpace(status)
	if statusErr != nil {
		fmt.Fprintf(&b, "Status error: %v\n", statusErr)
		return strings.TrimSpace(b.String())
	}
	if status == "" {
		b.WriteString("Changed files: (none)")
		return strings.TrimSpace(b.String())
	}
	b.WriteString("Changed files:\n")
	if len(status) > worktreeMaxFilesBytes {
		b.WriteString(textutil.Prefix(status, worktreeMaxFilesBytes))
		b.WriteString("\n... (truncated)")
	} else {
		b.WriteString(status)
	}

	diff, diffErr := w.git(ctx, "diff", "--cached", "--no-color", "--no-ext-diff", base)
	diff = strings.TrimSpace(diff)
	if diffErr == nil && diff != "" {
		b.WriteString("\nDiff:\n")
		if len(diff) > worktreeMaxDiffBytes {
			b.WriteString(textutil.Prefix(diff, worktreeMaxDiffBytes))
			b.WriteString("\n... (diff truncated)")
		} else {
			b.WriteString(diff)
		}
	}
	return strings.TrimSpace(b.String())
}

// savePatch writes the child's full change set to a private file in dir (the
// session output directory, which the parent's read tool may open) and
// records a summary line, so changes outlive a removed worktree.
func (w *worktreeHandle) savePatch(ctx context.Context, dir string) {
	if w == nil || dir == "" {
		return
	}
	w.patch = "" // a continued worktree must not report an earlier run's patch
	if err := w.stageAll(ctx); err != nil {
		w.patch = fmt.Sprintf("Full patch: not saved (%v)", err)
		return
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		w.patch = fmt.Sprintf("Full patch: not saved (%v)", err)
		return
	}
	f, err := os.CreateTemp(dir, "subtask-*.patch") // 0600
	if err != nil {
		w.patch = fmt.Sprintf("Full patch: not saved (%v)", err)
		return
	}
	path := f.Name()
	_ = f.Close()
	if _, err := w.git(ctx, "diff", "--cached", "--binary", "--no-color", "--no-ext-diff", "--output="+path, w.changeBase()); err != nil {
		_ = os.Remove(path)
		w.patch = fmt.Sprintf("Full patch: not saved (%v)", err)
		return
	}
	info, err := os.Stat(path)
	switch {
	case err != nil:
		_ = os.Remove(path)
		w.patch = fmt.Sprintf("Full patch: not saved (%v)", err)
	case info.Size() == 0:
		_ = os.Remove(path)
	case info.Size() > worktreeMaxPatchBytes:
		_ = os.Remove(path)
		w.patch = fmt.Sprintf("Full patch: not saved (%d bytes exceeds %d; use keep_worktree to inspect it)", info.Size(), worktreeMaxPatchBytes)
	default:
		w.patch = fmt.Sprintf("Full patch: %s (%d bytes; apply from the repository root with git apply)", path, info.Size())
	}
}

func (w *worktreeHandle) cleanup() {
	if w == nil || w.keep {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	_, _ = runGit(ctx, w.repoRoot, "worktree", "remove", "--force", w.dir)
	_ = os.RemoveAll(w.tmpBase)
	_, _ = runGit(ctx, w.repoRoot, "worktree", "prune")
}

// cleanupWorktreeDir removes a previously created temp worktree directory after
// verifying it lives under a gmh-worktree-* temp base directory.
func cleanupWorktreeDir(repoRoot, wtDir string) bool {
	if repoRoot == "" || wtDir == "" {
		return false
	}
	base := filepath.Dir(filepath.Clean(wtDir))
	if !strings.HasPrefix(filepath.Base(base), "gmh-worktree-") {
		return false
	}
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	_, _ = runGit(ctx, repoRoot, "worktree", "remove", "--force", wtDir)
	rmErr := os.RemoveAll(base)
	_, _ = runGit(ctx, repoRoot, "worktree", "prune")
	return rmErr == nil
}

func mergeWorktreeSummary(answer, wtSummary string, maxBytes int) (string, bool) {
	if wtSummary == "" {
		return textutil.Prefix(answer, maxBytes), len(answer) > maxBytes
	}
	if answer == "" {
		return textutil.Prefix(wtSummary, maxBytes), len(wtSummary) > maxBytes
	}
	const sep = "\n\n"
	if len(answer)+len(sep)+len(wtSummary) <= maxBytes {
		return answer + sep + wtSummary, false
	}
	wtBudget := min(len(wtSummary), maxBytes/2)
	ansBudget := maxBytes - len(sep) - wtBudget
	ans := textutil.Prefix(answer, ansBudget)
	wt := textutil.Prefix(wtSummary, maxBytes-len(sep)-len(ans))
	return ans + sep + wt, true
}
