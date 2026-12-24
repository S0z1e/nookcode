package tools

import (
	"context"
	"sync"
)

// editMutex is a context-aware reader-writer lock. File mutations (write, edit,
// apply_patch) acquire the exclusive write lock, while concurrent reads share
// the read lock so parallel read-only tool calls do not block one another.
// A canceled waiter leaves immediately without acquiring the lock.
type editMutex struct {
	mu      sync.Mutex
	readers int
	writer  bool
	waiters int
	notify  chan struct{}
}

func (m *editMutex) broadcastLocked() {
	if m.notify != nil {
		close(m.notify)
		m.notify = nil
	}
}

func (m *editMutex) waitChanLocked() <-chan struct{} {
	if m.notify == nil {
		m.notify = make(chan struct{})
	}
	return m.notify
}

func (m *editMutex) Lock() { _ = m.LockContext(context.Background()) }

func (m *editMutex) LockContext(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	m.mu.Lock()
	m.waiters++
	defer func() {
		m.mu.Lock()
		m.waiters--
		if !m.writer && m.waiters == 0 {
			m.broadcastLocked()
		}
		m.mu.Unlock()
	}()
	for {
		if !m.writer && m.readers == 0 {
			if err := ctx.Err(); err != nil {
				m.mu.Unlock()
				return err
			}
			m.writer = true
			m.mu.Unlock()
			return nil
		}
		ch := m.waitChanLocked()
		m.mu.Unlock()
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ch:
		}
		m.mu.Lock()
	}
}

func (m *editMutex) Unlock() {
	m.mu.Lock()
	if !m.writer {
		m.mu.Unlock()
		panic("unlock of unlocked edit mutex")
	}
	m.writer = false
	m.broadcastLocked()
	m.mu.Unlock()
}

func (m *editMutex) RLockContext(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	m.mu.Lock()
	for {
		// Yield to waiting writers so writes are not starved by continuous reads.
		if !m.writer && m.waiters == 0 {
			if err := ctx.Err(); err != nil {
				m.mu.Unlock()
				return err
			}
			m.readers++
			m.mu.Unlock()
			return nil
		}
		ch := m.waitChanLocked()
		m.mu.Unlock()
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ch:
		}
		m.mu.Lock()
	}
}

func (m *editMutex) RUnlock() {
	m.mu.Lock()
	if m.readers <= 0 {
		m.mu.Unlock()
		panic("runlock of unlocked edit mutex")
	}
	m.readers--
	if m.readers == 0 {
		m.broadcastLocked()
	}
	m.mu.Unlock()
}
