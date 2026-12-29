package agent

import (
	"fmt"
	"slices"
	"strings"

	"nook/internal/llm"
)

// requestVideoCapPlaceholder replaces the oldest historical video entries that
// cannot fit into a single model request. It is applied only to transient
// request views; persisted and in-memory session history keeps the original
// video references and blobs.
const requestVideoCapPlaceholder = "[video omitted: request video byte limit exceeded]"

// videoCapRecoveryState tracks per-task recovery so a failed or ineffective
// cap compaction is attempted at most once per turn.
type videoCapRecoveryState struct {
	compactionTried bool
}

// videoCapTurnStart returns the first message belonging to the current user
// turn. Videos from this point forward are protected from cap recovery.
func videoCapTurnStart(view []llm.Message) int {
	for i := len(view) - 1; i >= 0; i-- {
		if view[i].Role == "user" && view[i].Kind == "task" {
			return i
		}
	}
	for i := len(view) - 1; i >= 0; i-- {
		if view[i].Role == "user" {
			return i
		}
	}
	return len(view)
}

func requestVideoCapError(payload int) error {
	return fmt.Errorf("videos in this request total %d bytes (%.1f MiB), over the per-request cap of %d bytes (%d MiB); the current turn's videos alone exceed the cap: remove or trim videos, start a new session, or wait for compaction to drop older videos",
		payload, float64(payload)/(1<<20), llm.MaxRequestVideoBytes, llm.MaxRequestVideoBytes>>20)
}

// ensureVideoRequestCap recovers a history whose cumulative videos exceed the
// request cap by compacting once per turn through the normal summary path.
// If the current turn's own videos exceed the cap it returns a clear error
// without attempting compaction or a model request. Transient placeholder
// replacement is handled in streamTurnStep when compaction fails or leaves the
// request above the cap.
func (t *taskRun) ensureVideoRequestCap(state *videoCapRecoveryState) error {
	view := t.promptView()
	if llm.RequestVideoBytes(view) <= llm.MaxRequestVideoBytes {
		return nil
	}
	start := videoCapTurnStart(view)
	if protected := llm.RequestVideoBytes(view[start:]); protected > llm.MaxRequestVideoBytes {
		return requestVideoCapError(protected)
	}
	if state.compactionTried {
		return nil
	}
	state.compactionTried = true
	if t.c.CompactHistory == nil && t.c.Client == nil {
		return nil
	}
	prepare := &checkpointPreparation{guidance: t.guidance, skipFork: true}
	compacted, usage, err := t.c.compactMessagesPrepared(t.ctx, t.msgs, true, prepare)
	t.c.addObservedUsage(&t.total, usage)
	t.c.emit(Event{Kind: EventStepUsage, Usage: usage})
	if err != nil {
		if t.ctx.Err() != nil {
			return t.ctx.Err()
		}
		if t.c.persistErr != nil {
			return t.c.persistErr
		}
		// Compaction is a recovery attempt; placeholder omission still lets
		// the turn proceed when summarization is unavailable.
		return nil
	}
	t.msgs = compacted
	t.viewCache.invalidate()
	return nil
}

// fitVideoRequestCap returns a request view at or under the video payload cap.
// It replaces the oldest historical inline videos (before the current turn)
// with text placeholders until the request fits, preserving newer history and
// the current turn's videos. The input view and its messages/videos are never
// mutated. It returns an error only when the current turn's videos alone
// exceed the cap.
func fitVideoRequestCap(view []llm.Message) ([]llm.Message, int, error) {
	total := llm.RequestVideoBytes(view)
	if total <= llm.MaxRequestVideoBytes {
		return view, 0, nil
	}
	start := videoCapTurnStart(view)
	if protected := llm.RequestVideoBytes(view[start:]); protected > llm.MaxRequestVideoBytes {
		return nil, 0, requestVideoCapError(protected)
	}
	out := slices.Clone(view)
	omitted := 0
	for i := 0; i < start && total > llm.MaxRequestVideoBytes; i++ {
		if len(out[i].Videos) == 0 {
			continue
		}
		m := out[i]
		kept := make([]llm.Video, 0, len(m.Videos))
		placeholders := make([]string, 0, len(m.Videos))
		for j := range m.Videos {
			v := m.Videos[j]
			payload := llm.VideoRequestBytes(v)
			if total > llm.MaxRequestVideoBytes && payload > 0 {
				total -= payload
				omitted++
				placeholders = append(placeholders, requestVideoCapPlaceholder)
				continue
			}
			kept = append(kept, v)
		}
		if len(placeholders) == 0 {
			continue
		}
		m.Videos = nil
		if len(kept) > 0 {
			m.Videos = kept
		}
		text := strings.Join(placeholders, "\n")
		if m.Content == "" {
			m.Content = text
		} else {
			m.Content += "\n" + text
		}
		out[i] = m
	}
	if total > llm.MaxRequestVideoBytes {
		return nil, 0, requestVideoCapError(total)
	}
	return out, omitted, nil
}
