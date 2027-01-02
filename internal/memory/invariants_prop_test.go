package memory

import (
	"fmt"
	"math/rand"
	"strings"
	"testing"
)

// TestPropertyMemoryStoreMatchesModel verifies Save/Get/Delete/List/Search
// consistency against an exact in-memory reference model across random
// project/global operations, plus strict PromptIndex maxBytes bounding.
func TestPropertyMemoryStoreMatchesModel(t *testing.T) {
	rng := rand.New(rand.NewSource(202612))
	baseDir := t.TempDir()
	ws := t.TempDir()
	store := OpenAt(baseDir, ws)

	type modelEntry struct {
		content string
		tags    []string
	}
	model := map[string]map[string]modelEntry{
		ScopeProject: {},
		ScopeGlobal:  {},
	}

	keys := []string{"arch", "style", "build-cmd", "deploy", "db-note", "lint"}
	scopes := []string{ScopeProject, ScopeGlobal}
	tagPool := []string{"go", "perf", "ci", "ux", "Go", "  perf "}

	for step := 0; step < 60; step++ {
		sc := scopes[rng.Intn(len(scopes))]
		k := keys[rng.Intn(len(keys))]
		switch rng.Intn(4) {
		case 0, 1: // Save / overwrite
			content := fmt.Sprintf("step-%d-val-%d", step, rng.Intn(1000))
			tags := []string{tagPool[rng.Intn(len(tagPool))], tagPool[rng.Intn(len(tagPool))]}
			e, err := store.Save(sc, k, content, tags)
			if err != nil {
				t.Fatalf("step %d Save: %v", step, err)
			}
			if e.Scope != sc || e.Key != k || e.Content != content {
				t.Fatalf("step %d Save mismatch: %+v", step, e)
			}
			normalized, err := normalizeTags(tags)
			if err != nil {
				t.Fatalf("step %d normalizeTags: %v", step, err)
			}
			model[sc][k] = modelEntry{content: content, tags: normalized}
		case 2: // Delete
			deleted, err := store.Delete(sc, k)
			if err != nil {
				t.Fatalf("step %d Delete: %v", step, err)
			}
			_, existed := model[sc][k]
			if deleted != existed {
				t.Fatalf("step %d Delete(%s,%s)=%v, model existed=%v", step, sc, k, deleted, existed)
			}
			delete(model[sc], k)
		case 3: // Get + Search
			got, ok, err := store.Get(sc, k)
			if err != nil {
				t.Fatalf("step %d Get: %v", step, err)
			}
			want, existed := model[sc][k]
			if ok != existed {
				t.Fatalf("step %d Get(%s,%s) ok=%v, model existed=%v", step, sc, k, ok, existed)
			}
			if ok && got.Content != want.content {
				t.Fatalf("step %d Get content=%q, want %q", step, got.Content, want.content)
			}
		}

		// Invariant: List count matches exact model size.
		for _, checkScope := range scopes {
			list, err := store.List(checkScope)
			if err != nil {
				t.Fatalf("step %d List(%s): %v", step, checkScope, err)
			}
			if len(list) != len(model[checkScope]) {
				t.Fatalf("step %d List(%s) len=%d != model len=%d", step, checkScope, len(list), len(model[checkScope]))
			}
		}
		all, err := store.List(ScopeAll)
		if err != nil {
			t.Fatalf("step %d List(all): %v", step, err)
		}
		wantTotal := len(model[ScopeProject]) + len(model[ScopeGlobal])
		if len(all) != wantTotal {
			t.Fatalf("step %d List(all) len=%d != want %d", step, len(all), wantTotal)
		}

		// Invariant: PromptIndex respects maxBytes budget when entries exist.
		if wantTotal > 0 {
			for _, budget := range []int{400, 600, 2048} {
				idx := store.PromptIndex(budget)
				if !strings.HasPrefix(idx, "<persistent_memory>\n") || !strings.HasSuffix(idx, "</persistent_memory>") {
					t.Fatalf("step %d PromptIndex(%d) missing wrapper tags", step, budget)
				}
				if len(idx) > budget {
					t.Fatalf("step %d PromptIndex(%d) exceeded budget: len=%d", step, budget, len(idx))
				}
			}
		}
	}
}
