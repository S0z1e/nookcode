package agent

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"sync"
	"time"

	"nook/internal/llm"
)

var errChildTransportLimit = errors.New("configured provider transport calls are still running")

// The parent loop owns these slot pools across turns and session switches.
// Background calls use their own capped pool so they cannot consume the
// foreground slot (1).
type providerRelaySlots struct {
	mu         sync.Mutex
	foreground chan struct{}
	background chan struct{}
}

// laneOf reports whether ch is the background lane's pool channel. An
// uninitialised background pool means any non-nil channel is foreground.
func (s *providerRelaySlots) laneOf(ch chan struct{}) bool {
	if ch == nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return ch == s.background
}

func (s *providerRelaySlots) slots(background bool, bgLimit int) chan struct{} {
	s.mu.Lock()
	defer s.mu.Unlock()
	if background {
		if bgLimit <= 0 {
			bgLimit = maxBackgroundSubtasks
		}
		if s.background == nil {
			s.background = make(chan struct{}, bgLimit)
		}
		return s.background
	}
	if s.foreground == nil {
		s.foreground = make(chan struct{}, 1)
	}
	return s.foreground
}

// Reserve before creating a pending usage marker. A previous stream gets
// the cooperative stop interval to finish closing its response body.
func (h *investigationHost) reservePost(ctx context.Context) error {
	// A promoted child moves to the background lane between dispatches, so
	// it stops competing with the next foreground child.
	if h.nextPosts != nil && !h.postReserved {
		if next := h.nextPosts.Swap(nil); next != nil {
			h.posts = *next
		}
	}
	if h.posts == nil {
		// No configured slot pool (e.g. default HTTP client): still admit the
		// POST so provider_post is accepted, just without a cap token.
		h.postReserved = true
		return nil
	}
	timer := time.NewTimer(investigationStopGrace)
	defer timer.Stop()
	select {
	case h.posts <- struct{}{}:
		h.postReserved = true
		return nil
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return errChildTransportLimit
	}
}

func (h *investigationHost) releaseUnusedPost() {
	if h.postReserved {
		if h.posts != nil {
			<-h.posts
		}
		h.postReserved = false
	}
}

// The private worker pipe carries one provider POST per admitted attempt.
// The supervisor chooses the destination from its configured model client.
type providerPost struct {
	Header     http.Header
	Body       []byte
	Reviewer   bool `json:",omitempty"` // nested approval-review POST: root uses parent model client
	Background bool `json:",omitempty"` // effective relay lane of the requesting chain
}

// A response starts with its HTTP status and headers, followed by body
// chunks. A frame with neither a status nor data terminates the stream.
type providerFrame struct {
	ID         string
	StatusCode int         `json:",omitempty"`
	Status     string      `json:",omitempty"`
	Header     http.Header `json:",omitempty"`
	Data       []byte      `json:",omitempty"`
	Error      string      `json:",omitempty"`
	Retryable  bool        `json:",omitempty"`
}

func relayProviderPost(ctx context.Context, client *llm.Client, id string, post *providerPost, slots chan struct{}) <-chan *providerFrame {
	out := make(chan *providerFrame)
	send := func(frame *providerFrame) bool {
		frame.ID = id
		select {
		case out <- frame:
			return true
		case <-ctx.Done():
			return false
		}
	}
	go func() {
		defer func() {
			if slots != nil {
				<-slots
			}
		}()
		if ctx.Err() != nil {
			return
		}
		resp, err := client.PostProvider(ctx, post.Header, post.Body)
		if err == nil {
			closeBody := sync.OnceFunc(func() { _ = resp.Body.Close() })
			stop := context.AfterFunc(ctx, closeBody)
			defer stop()
			defer closeBody()
			if !send(&providerFrame{Status: resp.Status, StatusCode: resp.StatusCode, Header: resp.Header}) {
				return
			}
			buf := make([]byte, 32<<10)
			for err == nil && ctx.Err() == nil {
				var n int
				n, err = resp.Body.Read(buf)
				if n > 0 && !send(&providerFrame{Data: bytes.Clone(buf[:n])}) {
					return
				}
			}
		}
		end := &providerFrame{}
		switch {
		case errors.Is(err, context.DeadlineExceeded):
			end.Error = context.DeadlineExceeded.Error()
		case errors.Is(err, context.Canceled):
			end.Error = context.Canceled.Error()
		case err != nil && err != io.EOF:
			end.Error = err.Error()
			end.Retryable = llm.IsRetryable(err)
		}
		send(end)
	}()
	return out
}

type providerExchange struct {
	ctx    context.Context
	cancel context.CancelFunc
	frames chan *providerFrame
	unread []byte
	err    error
}

// RoundTrip runs inside the worker. The worker still observes the original
// endpoint, idle timeout, streaming usage and provider response headers.
func (p *investigationPeer) RoundTrip(req *http.Request) (*http.Response, error) {
	defer req.Body.Close()
	data, err := io.ReadAll(req.Body)
	if err != nil {
		return nil, err
	}
	if err := req.Context().Err(); err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(req.Context())
	id := llm.RequestAttemptID(ctx)
	x := &providerExchange{ctx: ctx, frames: make(chan *providerFrame)}
	x.cancel = func() {
		cancel()
		p.exchanges.Delete(id)
	}
	p.exchanges.Store(id, x)
	p.send(investigationRequest{Kind: "provider_post", ID: id, Post: &providerPost{Header: req.Header, Body: data}})
	frame, err := x.next()
	if err != nil {
		x.cancel()
		return nil, err
	}
	return &http.Response{Status: frame.Status, StatusCode: frame.StatusCode, Header: frame.Header, Body: x, Request: req}, nil
}

func (p *investigationPeer) receiveProviderFrame(frame *providerFrame) {
	entry, ok := p.exchanges.Load(frame.ID)
	if !ok {
		return
	}
	x := entry.(*providerExchange)
	select {
	case x.frames <- frame:
	case <-x.ctx.Done():
	}
}

func (x *providerExchange) next() (*providerFrame, error) {
	select {
	case <-x.ctx.Done():
		return nil, x.ctx.Err()
	case f := <-x.frames:
		if f.StatusCode != 0 || len(f.Data) != 0 {
			return f, nil
		}
		switch f.Error {
		case "":
			return nil, io.EOF
		case context.Canceled.Error():
			return nil, context.Canceled
		case context.DeadlineExceeded.Error():
			return nil, context.DeadlineExceeded
		case io.ErrUnexpectedEOF.Error():
			return nil, io.ErrUnexpectedEOF
		default:
			if f.Retryable {
				return nil, llm.RetryableTransportError(f.Error)
			}
			return nil, errors.New(f.Error)
		}
	}
}

func (x *providerExchange) Read(dst []byte) (int, error) {
	if len(x.unread) == 0 && x.err == nil {
		var f *providerFrame
		f, x.err = x.next()
		if f != nil {
			x.unread = f.Data
		}
	}
	n := copy(dst, x.unread)
	x.unread = x.unread[n:]
	return n, x.err
}

func (x *providerExchange) Close() error {
	x.cancel()
	return nil
}
