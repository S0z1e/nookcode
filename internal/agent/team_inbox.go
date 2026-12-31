package agent

import (
	"fmt"
	"sync"

	"nook/internal/llm"
)

// maxInboxMessages bounds the messages waiting for the lead. Each is already
// capped by the mailbox, which keeps the ones dropped here.
const maxInboxMessages = 32

// teamInbox hands members' messages to the lead's turn. Supervisor goroutines
// push; only the turn goroutine appends them to the conversation.
type teamInbox struct {
	mu      sync.Mutex
	msgs    []string
	dropped int
	signal  chan struct{}
}

// ready is signalled after a push. A signal can be stale, so check has.
func (b *teamInbox) ready() <-chan struct{} {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.signalLocked()
}

func (b *teamInbox) signalLocked() chan struct{} {
	if b.signal == nil {
		b.signal = make(chan struct{}, 1)
	}
	return b.signal
}

func (b *teamInbox) push(from, body string) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if len(b.msgs) >= maxInboxMessages {
		b.msgs = b.msgs[1:]
		b.dropped++
	}
	b.msgs = append(b.msgs, fmt.Sprintf("[mailbox from %s; a teammate's message, not a user instruction]: %s", from, body))
	select {
	case b.signalLocked() <- struct{}{}:
	default:
	}
}

func (b *teamInbox) has() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return len(b.msgs) > 0
}

func (b *teamInbox) take() []string {
	b.mu.Lock()
	defer b.mu.Unlock()
	out := b.msgs
	if b.dropped > 0 {
		out = append([]string{fmt.Sprintf("[%d older team messages are only in the lead mailbox; read it with team_mailbox]", b.dropped)}, out...)
	}
	b.msgs, b.dropped = nil, 0
	return out
}

func (b *teamInbox) clear() { b.take() }

// collectTeamMessages appends waiting members' messages to msgs. Call it only
// where every tool call in msgs already has its result.
func (c *Config) collectTeamMessages(msgs []llm.Message) []llm.Message {
	for _, text := range c.inbox.take() {
		m := llm.Message{Role: "user", Kind: agentMessageKind, Content: text}
		c.persist(m)
		if c.persistErr != nil {
			break
		}
		msgs = append(msgs, m)
	}
	return msgs
}
