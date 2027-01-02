package tools

import (
	"context"
	"fmt"
	"path/filepath"
	"runtime"
	"strings"

	"nook/internal/fileguard"
)

// Mutation is prepared before approval and consumed by Dispatch. It binds both
// the requested spelling and resolved target to the same directory handles.
type Mutation struct {
	Path       string
	TargetPath string
	Protected  bool
	executor   *Executor
	target     *fileguard.Target
}

type mutationKey struct{}

func (e *Executor) PrepareMutation(path string) (*Mutation, error) {
	target, err := fileguard.Prepare(e.Root, path)
	if err != nil {
		return nil, err
	}
	return &Mutation{Path: path, TargetPath: target.Path, Protected: protectedTarget(e.Root, target), executor: e, target: target}, nil
}

func protectedTarget(root string, target *fileguard.Target) bool {
	if rootInNookState(root) {
		return true
	}
	for _, alias := range target.Aliases {
		if protectedSpelling(root, alias) {
			return true
		}
	}
	return protectedSpelling(root, target.Path) || target.Touches(".nook.json", false) || target.Touches(".nook", true) || target.Touches(".git", true) || target.Touches(".agents/plugins", true) || target.Touches(".agents/agents", true)
}

func (m *Mutation) Close() error { return m.target.Close() }

func WithMutation(ctx context.Context, m *Mutation) context.Context {
	return context.WithValue(ctx, mutationKey{}, m)
}

func (e *Executor) mutationTarget(ctx context.Context, path string) (*fileguard.Target, error) {
	m, _ := ctx.Value(mutationKey{}).(*Mutation)
	if m == nil {
		return nil, nil
	}
	if m.executor != e || m.Path != path {
		return nil, fmt.Errorf("mutation does not match approved target")
	}
	return m.target, nil
}

// IsProtectedWorkspacePath reports whether path points to harness config/state (.nook/),
// plugins, or git internals that should always require explicit approval.
func IsProtectedWorkspacePath(root, path string) bool {
	if rootInNookState(root) || protectedSpelling(root, path) {
		return true
	}
	target, err := fileguard.Prepare(root, path)
	if err != nil {
		return false
	}
	defer target.Close()
	return protectedTarget(root, target)
}

func protectedSpelling(root, path string) bool {
	abs, err := filepath.Abs(root)
	if err != nil {
		return false
	}
	full := filepath.Clean(path)
	if !filepath.IsAbs(full) {
		full = filepath.Join(abs, full)
	}
	if rel, err := filepath.Rel(abs, full); err == nil && isProtectedRel(rel) {
		return true
	}
	// Resolve symlinks on existing prefixes (for example macOS /var -> /private/var)
	// so symlinked root/path spellings cannot bypass protected path checks.
	absCanon := evalExistingPrefix(abs)
	fullCanon := evalExistingPrefix(full)
	if absCanon != abs || fullCanon != full {
		if rel, err := filepath.Rel(absCanon, fullCanon); err == nil && isProtectedRel(rel) {
			return true
		}
	}
	return false
}

func isProtectedRel(rel string) bool {
	rel = strings.ToLower(filepath.ToSlash(filepath.Clean(rel)))
	if runtime.GOOS == "windows" {
		parts := strings.Split(rel, "/")
		for i, part := range parts {
			part, _, _ = strings.Cut(part, ":") // Alternate data streams share the file.
			parts[i] = strings.TrimRight(part, ". ")
		}
		rel = strings.Join(parts, "/")
	}
	return rel == ".nook.json" ||
		rel == ".nook" || strings.HasPrefix(rel, ".nook/") ||
		rel == ".git" || strings.HasPrefix(rel, ".git/") ||
		rel == ".agents/plugins" || strings.HasPrefix(rel, ".agents/plugins/") ||
		rel == ".agents/agents" || strings.HasPrefix(rel, ".agents/agents/")
}

func evalExistingPrefix(p string) string {
	if resolved, err := filepath.EvalSymlinks(p); err == nil {
		return resolved
	}
	var tail []string
	cur := p
	for {
		parent := filepath.Dir(cur)
		if parent == cur {
			return p
		}
		tail = append(tail, filepath.Base(cur))
		cur = parent
		if resolved, err := filepath.EvalSymlinks(cur); err == nil {
			parts := make([]string, 0, 1+len(tail))
			parts = append(parts, resolved)
			for i := len(tail) - 1; i >= 0; i-- {
				parts = append(parts, tail[i])
			}
			return filepath.Join(parts...)
		}
	}
}

// rootInNookState reports whether the workspace root itself is, or is under,
// a .nook state directory (e.g. nookcode opened inside ~/.nook). Relative
// protected-path checks cannot see that case — memory/global/memories.json
// looks like an ordinary file — so every path under such a root is protected.
func rootInNookState(root string) bool {
	abs, err := filepath.Abs(root)
	if err != nil {
		return false
	}
	for _, candidate := range []string{abs, evalExistingPrefix(abs)} {
		for _, part := range strings.FieldsFunc(candidate, func(r rune) bool {
			return r == '/' || r == filepath.Separator
		}) {
			if runtime.GOOS == "windows" {
				part, _, _ = strings.Cut(part, ":")
				part = strings.TrimRight(part, ". ")
			}
			if strings.EqualFold(part, ".nook") {
				return true
			}
		}
	}
	return false
}
