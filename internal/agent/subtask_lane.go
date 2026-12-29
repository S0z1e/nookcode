package agent

import (
	"crypto/rand"
)

// initSlotPath assigns a unique owner ID to this host pipe and records the
// pipe-owner chain in the child's spec. Tokens acquired by the child are owned
// by the pipe that carried the request, so closing any intermediate pipe can
// reclaim the descendants acquired beneath it.
func (h *investigationHost) initSlotPath(spec *investigationSpec) {
	if spec == nil {
		return
	}
	h.slotOwner = rand.Text()
	path := make([]string, 0, 1)
	path = append(path, h.slotOwner)
	if h.parent != nil && h.parent.worker != nil {
		path = append(path, h.parent.worker.slotPath...)
	}
	spec.SlotPath = path
	spec.Background = h.relayBackground()
}

// backgroundLane reports whether this host currently dispatches in the
// background relay lane. Promotion writes nextPosts before the next begin, so
// the pending lane wins until reservePost swaps h.posts to it.
func (h *investigationHost) backgroundLane() bool {
	if h == nil || h.parent == nil {
		return false
	}
	if h.nextPosts != nil {
		if next := h.nextPosts.Load(); next != nil {
			return h.parent.providerRelays.laneOf(*next)
		}
	}
	return h.parent.providerRelays.laneOf(h.posts)
}

// relayBackground is the effective lane of this host's chain. A background
// ancestor keeps every nested relay in the background pool even when the
// nested delegation itself is foreground.
func (h *investigationHost) relayBackground() bool {
	if h == nil {
		return false
	}
	if h.backgroundLane() {
		return true
	}
	return h.parent != nil && h.parent.worker != nil && h.parent.worker.inheritedBackground
}

// closeSlotOwner reclaims every slot token owned by this host's pipe and its
// descendants. Root hosts close the broker owner directly; intermediate
// workers tell the root broker over their own supervisor pipe.
func (h *investigationHost) closeSlotOwner() {
	if h == nil || h.slotOwner == "" || h.parent == nil {
		return
	}
	h.slotClosed.Store(true)
	if h.parent.worker != nil {
		h.parent.worker.send(investigationRequest{
			Kind:      "subtask_slot_owner_closed",
			Owner:     h.slotOwner,
			Ancestors: append([]string(nil), h.parent.worker.slotPath...),
		})
		return
	}
	h.parent.subtaskSlots.prunePipeOwner(h.slotOwner)
}

// handleSlotOwnerClosed forwards an intermediate pipe closure toward the root
// broker, which closes that owner and all nested owners beneath it.
func (h *investigationHost) handleSlotOwnerClosed(owner string, ancestors []string) {
	if owner == "" || h.parent == nil {
		return
	}
	if h.parent.worker != nil {
		h.parent.worker.send(investigationRequest{Kind: "subtask_slot_owner_closed", Owner: owner, Ancestors: ancestors})
		return
	}
	if h.slotClosed.Load() || !h.slotChainOwned(owner, ancestors) {
		return
	}
	h.parent.subtaskSlots.closePipeOwner(owner, ancestors)
}

// slotChainOwned reports whether the [owner, ancestors...] pipe-owner chain
// ends at this host's own pipe owner. Root hosts only trust slot frames whose
// chain is rooted at the pipe that delivered them, so one child cannot close,
// drain or acquire tokens belonging to a sibling subtree.
func (h *investigationHost) slotChainOwned(owner string, ancestors []string) bool {
	if h == nil || h.slotOwner == "" || owner == "" {
		return false
	}
	seen := map[string]struct{}{owner: {}}
	last := owner
	for _, id := range ancestors {
		if id == "" {
			continue
		}
		if _, duplicate := seen[id]; duplicate {
			return false
		}
		seen[id] = struct{}{}
		last = id
	}
	return last == h.slotOwner
}
