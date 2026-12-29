package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"sync"
	"sync/atomic"
	"time"

	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

const investigationStopGrace = 250 * time.Millisecond

type investigationHost struct {
	parent        *Config
	model         *Config // issuing investigation model
	spent         llm.Usage
	pending       string
	pendingClient *llm.Client
	posts         chan struct{}
	nextPosts     *atomic.Pointer[chan struct{}] // lane to use from the next dispatch on
	postReserved  bool                           // ownership transfers to the relay goroutine on dispatch
	timeout       time.Duration
	timer         *activeDeadline
	expired       atomic.Bool
	invID         string
	member        string // team member name the child runs as, if any
	steer         <-chan string
	writeMu       sync.Mutex
	writer        *json.Encoder
	relayHub      *providerRelayHub
	slotOwner     string      // unique pipe owner ID for slots acquired by this host's child
	slotClosed    atomic.Bool // this host's pipe closed; late slot frames are rejected
	slotMu        sync.Mutex
	slotCancels   map[string]context.CancelFunc
}

func (h *investigationHost) run(ctx context.Context, spec *investigationSpec) investigationResult {
	if err := ctx.Err(); err != nil {
		return failedInvestigation("abort", err)
	}
	releaseSlot, err := h.acquireChildSlot(ctx)
	if err != nil {
		return failedInvestigation("abort", err)
	}
	defer releaseSlot()
	runCtx, cancelRun := context.WithCancel(ctx)
	defer cancelRun()
	if h.timeout > 0 {
		h.timer = newActiveDeadline(h.timeout, func() {
			h.expired.Store(true)
			cancelRun()
		})
		defer h.timer.stop()
	}
	ctx = runCtx
	self, err := os.Executable()
	if err != nil {
		return failedInvestigation("child_exit", err)
	}
	tmp, err := os.MkdirTemp("", "gmh-investigation-")
	if err != nil {
		return failedInvestigation("child_exit", err)
	}
	defer os.RemoveAll(tmp)
	cmd := exec.Command(self, investigationArg)
	cmd.Env = append(os.Environ(), "TMPDIR="+tmp, "TMP="+tmp, "TEMP="+tmp)
	cmd.Stderr = os.Stderr
	in, err := cmd.StdinPipe()
	if err != nil {
		return failedInvestigation("child_exit", err)
	}
	defer in.Close()
	out, err := cmd.StdoutPipe()
	if err != nil {
		return failedInvestigation("child_exit", err)
	}
	defer out.Close()
	kill, err := tools.StartInvestigation(cmd)
	if err != nil {
		return failedInvestigation("child_exit", fmt.Errorf("contain investigation: %w", err))
	}
	stopTree := sync.OnceValue(func() error {
		err := kill()
		if err != nil {
			// Unblock a pipe read even if the OS refused group cleanup.
			_ = cmd.Process.Kill()
		}
		return err
	})
	finished := make(chan struct{})
	watcherDone := make(chan struct{})
	var forced atomic.Bool
	stopWatch := context.AfterFunc(ctx, func() {
		defer close(watcherDone)
		timer := time.NewTimer(investigationStopGrace)
		defer timer.Stop()
		select {
		case <-finished:
		case <-timer.C:
			forced.Store(true)
			_ = stopTree()
		}
	})
	writer := json.NewEncoder(in)
	h.initSlotPath(spec)
	var result investigationResult
	if err := writer.Encode(spec); err != nil {
		result = failedInvestigation("child_exit", err)
	} else {
		result = h.serve(ctx, out, writer)
	}
	close(finished)
	if !stopWatch() {
		<-watcherDone
	}
	// A final frame is sent after the worker has closed its transcript.
	// Revoke even a normally finished tree before reaping its leader.
	killErr := stopTree()
	_ = in.Close()
	_ = out.Close()
	waitErr := cmd.Wait()
	if forced.Load() {
		result.Report = session.SubtaskResult{Status: "cancelled", Reason: "forced_stop"}
	} else if waitErr != nil && result.Report.Reason == "child_exit" {
		result = failedInvestigation("child_exit", fmt.Errorf("investigation exited: %w", waitErr))
	}
	if killErr != nil {
		result.StorageError = fmt.Sprintf("stop investigation process tree: %v", killErr)
	}
	return result
}

type investigationInput struct {
	request investigationRequest
	err     error
}

func (h *investigationHost) serve(ctx context.Context, reader io.Reader, writer *json.Encoder) investigationResult {
	defer h.releaseUnusedPost()
	h.writer = writer
	defer h.closeSlotOwner()
	relayCtx, cancelRelays := context.WithCancel(ctx)
	defer cancelRelays()
	h.relayHub = &providerRelayHub{ctx: relayCtx, parent: h.parent, model: h.model, write: h.writeReply}
	defer h.relayHub.stopAll()
	done := make(chan struct{})
	defer close(done)
	input := make(chan investigationInput)
	go func() {
		dec := json.NewDecoder(reader)
		for {
			var item investigationInput
			item.err = dec.Decode(&item.request)
			select {
			case input <- item:
			case <-done:
				return
			}
			if item.err != nil {
				return
			}
		}
	}()
	dialogCtx, cancelDialog := context.WithCancel(ctx)
	defer cancelDialog()
	var dialog <-chan investigationReply
	// A configured HTTP client stays in the supervisor. Its stream uses a
	// separate reply channel so cancellation never waits on a transport call.
	var frames <-chan *providerFrame
	var cancelPost context.CancelFunc
	defer func() {
		if cancelPost != nil {
			cancelPost()
		}
	}()
	cancelled := ctx.Done()
	steer := h.steer
	for {
		var reply investigationReply
		select {
		case <-cancelled:
			cancelled = nil
			steer = nil
			reply.Cancel = true
		case text := <-steer:
			reply.Steer = text
		case reply = <-dialog:
			dialog = nil
			h.timer.resume()
		case frame := <-frames:
			if h.parent != nil {
				h.parent.activeSubtasks.touch(h.invID)
			}
			reply.Provider = frame
			if frame.StatusCode == 0 && len(frame.Data) == 0 {
				frames = nil
			}
		case item := <-input:
			if item.err != nil {
				return failedInvestigation("child_exit", fmt.Errorf("investigation exited before its result: %w", item.err))
			}
			if h.parent != nil {
				h.parent.activeSubtasks.touch(h.invID)
			}
			req := item.request
			// Async relay, metering, and slot frames never wait on or write into a
			// pending dialog's reply slot; only peer.call requests expect replies.
			switch req.Kind {
			case "provider_relay":
				post := req.Post
				if post != nil && h.relayBackground() {
					copied := *post
					copied.Background = true
					post = &copied
				}
				h.relayHub.start(req.ID, post)
				continue
			case "provider_relay_done", "provider_relay_cancel":
				h.relayHub.cancel(req.ID)
				continue
			case "relay_usage":
				h.handleRelayUsage(req)
				continue
			case "subtask_slot_acquire", "subtask_slot_release":
				h.handleSlotRequest(ctx, req, h.writeReply)
				continue
			case "subtask_slot_cancel":
				h.cancelSlotRequest(req.TargetSlotID)
				continue
			case "subtask_slot_owner_closed":
				h.handleSlotOwnerClosed(req.Owner, req.Ancestors)
				continue
			}
			if dialog != nil {
				return failedInvestigation("child_exit", errors.New("unexpected request during an investigation dialog"))
			}
			switch req.Kind {
			case "provider_post":
				if req.ID == "" || req.ID != h.pending || req.Post == nil || !h.postReserved {
					reply.Provider = &providerFrame{ID: req.ID, Error: "provider dispatch was not admitted"}
					break
				}
				h.postReserved = false
				postCtx, cancel := context.WithCancel(ctx)
				cancelPost = cancel
				frames = relayProviderPost(postCtx, h.pendingClient, req.ID, req.Post, h.posts)
				continue
			case "stream_event":
				if req.Event == nil {
					return failedInvestigation("child_exit", errors.New("missing investigation event"))
				}
				ev := *req.Event
				if req.StreamError != "" {
					ev.ToolErr = errors.New(req.StreamError)
				}
				switch ev.Kind {
				case EventThinkingDelta, EventThinkingEnd, EventTextDelta, EventToolStart, EventToolEnd, EventStepRetry, EventStepDiscard, EventSubtaskStarted, EventSubtaskDone:
					h.parent.publishEvent(ev)
				}
				continue
			case "finished":
				if req.Result == nil || h.pending != "" {
					return failedInvestigation("child_exit", errors.New("incomplete investigation result"))
				}
				return *req.Result
			case "ask", "continue":
				h.timer.pause()
				dialog = h.dialog(dialogCtx, req)
				continue
			default:
				if cancelPost != nil && (req.Kind == "usage" || req.Kind == "undispatched") {
					cancelPost()
					cancelPost, frames = nil, nil
				}
				var err error
				reply, err = h.handle(ctx, req)
				if err != nil {
					return failedInvestigation("child_exit", err)
				}
			}
		}
		if err := h.writeReply(reply); err != nil {
			return failedInvestigation("child_exit", err)
		}
	}
}

func (h *investigationHost) writeReply(r investigationReply) error {
	h.writeMu.Lock()
	defer h.writeMu.Unlock()
	return h.writer.Encode(r)
}

// A dialog belongs to the frontend. Its context and reply channel belong to
// this invocation, so a late answer cannot reach a subsequent investigation.
func (h *investigationHost) dialog(ctx context.Context, req investigationRequest) <-chan investigationReply {
	done := make(chan investigationReply, 1)
	go func() {
		var r investigationReply
		err := ctx.Err()
		if err == nil {
			switch {
			case req.Kind == "ask" && req.Approval != nil:
				r.Approved, err = h.parent.ask(ctx, *req.Approval)
			case req.Kind == "continue" && req.Continuation != nil && h.parent.ConfirmContinuation != nil:
				req.Continuation.Context = ctx
				r.Decision, err = h.parent.ConfirmContinuation(*req.Continuation)
			default:
				err = errors.New("unavailable investigation dialog")
			}
		}
		if err != nil {
			r.Error = err.Error()
			r.Detached = errors.Is(err, ErrApprovalDetached)
			r.TimedOut = errors.Is(err, ErrApprovalTimedOut)
		}
		done <- r
	}()
	return done
}

func (h *investigationHost) handle(ctx context.Context, req investigationRequest) (r investigationReply, protocolErr error) {
	var err error
	switch req.Kind {
	case "approval_mode":
		r.Mode = h.parent.ApprovalMode()
	case "event":
		if req.Event == nil {
			return r, errors.New("missing investigation event")
		}
		switch req.Event.Kind {
		case EventApproval, EventApprovalReview, EventLLMRequest, EventStepUsage:
			h.parent.publishEvent(*req.Event)
		}
	case "begin":
		if h.pending != "" || req.ID == "" {
			return r, errors.New("invalid investigation dispatch")
		}
		model := h.model
		isReview := req.Operation == "Subtask approval_review"
		if isReview {
			model = h.parent
		}
		var client *llm.Client
		if model != nil {
			client = model.Client
		}
		if client != nil && h.parent != nil && h.parent.worker != nil {
			// Inside a worker host, forward nested downstream POSTs up our own
			// supervisor pipe rather than calling this worker's pipe RoundTrip.
			client = clientWithPeerTransport(client, h.parent.worker, isReview, h.relayBackground())
		}
		if client == nil {
			err = errors.New("investigation has no provider client")
		} else {
			err = h.reservePost(ctx)
		}
		if err == nil {
			err = ctx.Err()
		}
		if err == nil {
			h.pendingClient = client
			h.pending = req.ID
		}
		if err != nil {
			h.releaseUnusedPost()
		}
	case "undispatched":
		if req.ID != "" && req.ID == h.pending {
			h.releaseUnusedPost()
			h.pending = ""
		}
	case "team_send", "team_mailbox":
		r.Text, err = h.parent.handleMemberTeam(h.member, req.Kind, req.Team)
	case "usage":
		if req.Trace == nil || h.pending == "" || req.Trace.ID != h.pending {
			return r, errors.New("usage does not match investigation dispatch")
		}
		h.releaseUnusedPost()
		trace := *req.Trace
		if trace.Usage != nil && trace.Usage.Valid() {
			h.parent.addObservedUsage(&h.spent, *trace.Usage)
		}
		h.pending = ""
		if h.parent.worker != nil {
			// Nested trace: mirror usage up to the root supervisor pipe so root
			// accounts it in host.spent exactly once without manual accumulation.
			h.parent.worker.send(investigationRequest{Kind: "relay_usage", Trace: req.Trace})
		}
	default:
		return r, fmt.Errorf("unknown investigation request %q", req.Kind)
	}
	if err != nil {
		r.Error = err.Error()
	}
	return r, nil
}
