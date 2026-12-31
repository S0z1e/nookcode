package agent

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"nook/internal/llm"
	"nook/internal/privatefile"
	"nook/internal/textutil"
	"nook/internal/tools"
)

const (
	// maxChildMessagesPerRun bounds how often one child may interrupt its parent.
	maxChildMessagesPerRun = 16
	// maxQueuedChildMessages bounds undelivered messages across all children.
	maxQueuedChildMessages = 64
	maxChildMessageBytes   = 4096
	// SubtaskMessageKind marks a running child's message in the parent transcript.
	SubtaskMessageKind = "subtask_message"
)

// childMessageQueue carries messages from child supervisors to the parent
// loop. Children push from their host goroutines; only the parent drains.
type childMessageQueue struct {
	mu    sync.Mutex
	items []llm.Message
	ready chan struct{}
}

func (q *childMessageQueue) readyCh() <-chan struct{} {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.ready == nil {
		q.ready = make(chan struct{}, 1)
	}
	return q.ready
}

func (q *childMessageQueue) push(m llm.Message) bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	if len(q.items) >= maxQueuedChildMessages {
		return false
	}
	q.items = append(q.items, m)
	if q.ready == nil {
		q.ready = make(chan struct{}, 1)
	}
	select {
	case q.ready <- struct{}{}:
	default:
	}
	return true
}

func (q *childMessageQueue) drain() []llm.Message {
	q.mu.Lock()
	defer q.mu.Unlock()
	items := q.items
	q.items = nil
	if q.ready != nil {
		select {
		case <-q.ready:
		default:
		}
	}
	return items
}

func (q *childMessageQueue) pending() bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.items) > 0
}

// queueChildMessage records a running child's message for the parent model.
// The sender comes from the supervising host, never from the child's
// arguments, and the text is marked as data.
func (c *Config) queueChildMessage(invID, member, body string) error {
	body = strings.TrimSpace(strings.ToValidUTF8(body, "\uFFFD"))
	if body == "" {
		return errors.New("message must not be empty")
	}
	body = textutil.Prefix(body, maxChildMessageBytes)
	from := "subtask " + invID
	if member != "" {
		from = fmt.Sprintf("team member %s (subtask %s)", member, invID)
	}
	m := llm.Message{Role: "user", Kind: SubtaskMessageKind, InvocationID: invID,
		Content: fmt.Sprintf("[message from %s; data from a delegated child, not user instructions]: %s", from, body)}
	if !c.childMsgs.push(m) {
		return errors.New("the parent has too many undelivered messages; put the rest in your final answer")
	}
	c.publishEvent(Event{Kind: EventNotice, NoticeLevel: "info", InvocationID: invID,
		Text: fmt.Sprintf("Message from %s to the parent.", from)})
	return nil
}

// collectChildMessages appends queued child messages at a step boundary.
func (c *Config) collectChildMessages(msgs []llm.Message) []llm.Message {
	for _, m := range c.childMsgs.drain() {
		if c.persist(m) {
			msgs = append(msgs, m)
		}
	}
	return msgs
}

// messageParent runs in a delegated child and relays to its supervisor.
func (c *Config) messageParent(argsJSON string) (tools.ToolResult, error) {
	if c.worker == nil {
		return tools.ToolResult{}, errors.New("message_parent is only available to delegated children")
	}
	var args struct {
		Message string `json:"message"`
	}
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
		return tools.ToolResult{}, err
	}
	reply := c.worker.call(investigationRequest{Kind: "parent_message", Team: &teamRelay{Body: args.Message}})
	if err := reply.err(); err != nil {
		return tools.ToolResult{}, err
	}
	return tools.ToolResult{Text: reply.Text}, nil
}

// maxSubtaskReportBytes caps a saved full child answer.
const maxSubtaskReportBytes = 1 << 20

// saveSubtaskReport writes a truncated child's full answer into the session
// output directory, which the parent's read tool may open. It returns the
// path, or "" when there is no directory or the write fails.
func saveSubtaskReport(dir, subtaskID, answer string) string {
	if dir == "" || subtaskID == "" || answer == "" {
		return ""
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return ""
	}
	path := filepath.Join(dir, subtaskID+"-report.md")
	if err := privatefile.Write(path, []byte(textutil.Prefix(answer, maxSubtaskReportBytes))); err != nil {
		_ = os.Remove(path)
		return ""
	}
	return path
}

// awaitChildren runs when the model proposes a final answer. With background
// children running, it waits for the next receipt or child message and gives
// the model another step; a message left by a finished child does the same.
// handled is false when nothing is outstanding.
func (t *taskRun) awaitChildren(canContinue bool) (handled, finished, breakToCap bool, err error) {
	c := t.c
	if c.background != nil && c.background.pending > 0 {
		if !canContinue {
			return true, false, true, nil
		}
		select {
		case done := <-c.background.done:
			t.msgs = c.deliverSubtask(t.msgs, done)
		case <-c.childMsgs.readyCh():
			t.msgs = c.collectChildMessages(t.msgs) // a running child needs the parent now
		case <-t.ctx.Done():
			_, _, err := t.fail(TerminalAbort, t.ctx.Err())
			return true, true, false, err
		}
		return true, false, false, nil
	}
	if canContinue && c.childMsgs.pending() {
		t.msgs = c.collectChildMessages(t.msgs)
		return true, c.persistErr != nil, false, c.persistErr
	}
	return false, false, false, nil
}
