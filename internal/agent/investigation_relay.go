package agent

import (
	"context"
	"crypto/rand"
	"io"
	"net/http"
	"sync"

	"nook/internal/llm"
)

// nestedProviderTransport runs inside a worker process that is hosting nested
// subagents. Downstream provider POSTs are relayed up the worker's supervisor
// pipe (provider_relay frames keyed by a fresh exchange ID) so the root
// supervisor's configured transport, cookies, and relay slot caps apply at every
// depth. It never dials the provider from inside the worker.
type nestedProviderTransport struct {
	peer       *investigationPeer
	reviewer   bool
	background bool
}

func (t *nestedProviderTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	defer req.Body.Close()
	data, err := io.ReadAll(req.Body)
	if err != nil {
		return nil, err
	}
	if err := req.Context().Err(); err != nil {
		return nil, err
	}
	p := t.peer
	ctx, cancel := context.WithCancel(req.Context())
	x := &providerExchange{ctx: ctx, frames: make(chan *providerFrame)}
	var id string
	for {
		id = rand.Text()
		if _, loaded := p.exchanges.LoadOrStore(id, x); !loaded {
			break
		}
	}
	body := &nestedRelayBody{x: x}
	body.closeFn = func() {
		cancel()
		p.exchanges.Delete(id)
		p.send(investigationRequest{Kind: "provider_relay_done", ID: id})
	}
	// Register the provider_relay frame before any cancellation cleanup can send
	// provider_relay_done, so the root hub never sees a done frame for an
	// exchange it has not started.
	p.send(investigationRequest{
		Kind: "provider_relay",
		ID:   id,
		Post: &providerPost{Header: req.Header, Body: data, Reviewer: t.reviewer, Background: t.background},
	})
	// Always release the upstream exchange if the caller abandons the context;
	// Close is idempotent, so cancel-after-close only triggers a no-op.
	context.AfterFunc(ctx, func() { _ = body.Close() })
	frame, err := x.next()
	if err != nil {
		_ = body.Close()
		return nil, err
	}
	return &http.Response{Status: frame.Status, StatusCode: frame.StatusCode, Header: frame.Header, Body: body, Request: req}, nil
}

type nestedRelayBody struct {
	x       *providerExchange
	once    sync.Once
	closeFn func()
}

func (b *nestedRelayBody) Read(dst []byte) (int, error) { return b.x.Read(dst) }

func (b *nestedRelayBody) Close() error {
	b.once.Do(func() { b.closeFn() })
	return nil
}

func clientWithPeerTransport(client *llm.Client, peer *investigationPeer, reviewer, background bool) *llm.Client {
	if client == nil {
		return nil
	}
	out := client.Clone()
	if client.HTTP != nil {
		copied := *client.HTTP
		copied.Transport = &nestedProviderTransport{peer: peer, reviewer: reviewer, background: background}
		out.HTTP = &copied
		return out
	}
	timeout := out.Timeout
	if timeout <= 0 {
		timeout = llm.DefaultTotalTimeout
	}
	out.HTTP = &http.Client{Timeout: timeout, Transport: &nestedProviderTransport{peer: peer, reviewer: reviewer, background: background}}
	return out
}

// providerRelayHub executes relayed downstream provider POSTs on the root
// supervisor using its real model client and background relay slot pool. Each
// stream runs in its own goroutine and replies are framed by exchange ID, so
// concurrent nested streams never serialize on the host serve loop or touch its
// single-child begin/provider_post state.
type providerRelayHub struct {
	ctx     context.Context
	parent  *Config
	model   *Config
	write   func(investigationReply) error
	mu      sync.Mutex
	cancels map[string]context.CancelFunc
}

func (hub *providerRelayHub) start(id string, post *providerPost) {
	if id == "" || post == nil || hub.parent == nil {
		return
	}
	ctx, cancel := context.WithCancel(hub.ctx)
	hub.mu.Lock()
	if hub.cancels == nil {
		hub.cancels = make(map[string]context.CancelFunc)
	}
	if old := hub.cancels[id]; old != nil {
		old()
	}
	hub.cancels[id] = cancel
	hub.mu.Unlock()

	// Relay slots follow the caller's effective lane: foreground chains use
	// the foreground pool and background chains (including inherited nested
	// work) use the background pool.
	slots := hub.parent.providerRelays.slots(post.Background, hub.parent.backgroundLimit())
	go func() {
		defer func() {
			hub.mu.Lock()
			delete(hub.cancels, id)
			hub.mu.Unlock()
			cancel()
		}()
		select {
		case slots <- struct{}{}:
		case <-ctx.Done():
			return
		}
		// relayProviderPost owns releasing this slot token when it returns.
		var client *llm.Client
		if !post.Reviewer && hub.model != nil {
			client = hub.model.Client
		}
		if client == nil {
			client = hub.parent.Client
		}
		if client == nil {
			<-slots
			_ = hub.write(investigationReply{Provider: &providerFrame{ID: id, Error: "no provider client configured"}})
			return
		}
		if hub.parent.worker != nil {
			// An intermediate worker forwards the relay up its own pipe to the
			// root supervisor, preserving the caller's lane and reviewer flag.
			client = clientWithPeerTransport(client, hub.parent.worker, post.Reviewer, post.Background)
		}
		frames := relayProviderPost(ctx, client, id, post, slots)
		for {
			select {
			case <-ctx.Done():
				return
			case f, ok := <-frames:
				if !ok || f == nil {
					return
				}
				if err := hub.write(investigationReply{Provider: f}); err != nil {
					cancel()
					return
				}
				if f.StatusCode == 0 && len(f.Data) == 0 {
					return
				}
			}
		}
	}()
}

func (hub *providerRelayHub) cancel(id string) {
	hub.mu.Lock()
	cancel := hub.cancels[id]
	hub.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

func (hub *providerRelayHub) stopAll() {
	hub.mu.Lock()
	cancels := make([]context.CancelFunc, 0, len(hub.cancels))
	for id, cancel := range hub.cancels {
		cancels = append(cancels, cancel)
		delete(hub.cancels, id)
	}
	hub.mu.Unlock()
	for _, cancel := range cancels {
		cancel()
	}
}

func (h *investigationHost) handleRelayUsage(req investigationRequest) {
	if req.Trace == nil || h.parent == nil {
		return
	}
	// Account the descendant's usage in this host's subtree total, then mirror
	// it upward so every intermediate delegate result includes its full subtree
	// while the root supervisor accumulates each usage record exactly once.
	if req.Trace.Usage != nil && req.Trace.Usage.Valid() {
		h.parent.addObservedUsage(&h.spent, *req.Trace.Usage)
	}
	if h.parent.worker != nil {
		h.parent.worker.send(investigationRequest{Kind: "relay_usage", Trace: req.Trace})
	}
}
