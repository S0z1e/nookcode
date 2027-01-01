package agent

import (
	"context"
	"sync"

	"nook/internal/llm"
	"nook/internal/tools"
)

const maxParallelReadOnlyTools = 6

type prefetchedToolResult struct {
	args string
	res  tools.ToolResult
	err  error
}

type readOnlyPrefetch struct {
	cancel context.CancelFunc
	wg     sync.WaitGroup
	slots  map[int]chan prefetchedToolResult
	end    int
}

func isParallelReadOnlyTool(name string) bool {
	switch name {
	case "read", "grep", "glob", tools.LSPTool:
		return true
	default:
		return false
	}
}

func (t *taskRun) stopReadOnlyPrefetch() {
	if t.prefetch == nil {
		return
	}
	p := t.prefetch
	t.prefetch = nil
	p.cancel()
	p.wg.Wait()
}

// maybeStartReadOnlyPrefetch speculatively executes the contiguous run of pure
// read-only tool calls (read, grep, glob, lsp) starting at start when there are
// at least two consecutive calls and no plugins/hooks that could rewrite or
// deny them. Calling it before each index allows mixed batches such as
// [edit A, read B, read C, lsp D] to run read-only segments concurrently after
// each barrier. The main loop still processes every tool call in strict
// original order, preserving event ordering, persistence, steering, and
// doom-loop semantics.
func (t *taskRun) maybeStartReadOnlyPrefetch(calls []llm.ToolCall, start int) {
	if t.prefetch != nil {
		if start < t.prefetch.end {
			return
		}
		t.stopReadOnlyPrefetch()
	}
	if len(calls)-start < 2 || t.c.Exec == nil || t.c.Exec.PluginsSnapshot() != nil || t.c.Exec.Hooks != nil {
		return
	}
	batchEnd := start
	for batchEnd < len(calls) {
		tc := calls[batchEnd]
		name := tc.Function.Name
		if !isParallelReadOnlyTool(name) || !t.isEagerTool(name) || !ToolAllowedInMode(t.c.ActiveToolMode(), name) {
			break
		}
		if t.validateToolArgs(name, tc.Function.Arguments) != nil {
			break
		}
		batchEnd++
	}
	if batchEnd-start < 2 {
		return
	}

	pctx, cancel := context.WithCancel(t.ctx)
	p := &readOnlyPrefetch{
		cancel: cancel,
		slots:  make(map[int]chan prefetchedToolResult, batchEnd-start),
		end:    batchEnd,
	}
	sem := make(chan struct{}, maxParallelReadOnlyTools)
	for i := start; i < batchEnd; i++ {
		ch := make(chan prefetchedToolResult, 1)
		p.slots[i] = ch
		tc := calls[i]
		p.wg.Add(1)
		go func(name, args string, out chan<- prefetchedToolResult) {
			defer p.wg.Done()
			select {
			case sem <- struct{}{}:
				defer func() { <-sem }()
			case <-pctx.Done():
				out <- prefetchedToolResult{args: args, err: pctx.Err()}
				return
			}
			res, err := t.c.Exec.Dispatch(pctx, name, args)
			out <- prefetchedToolResult{args: args, res: res, err: err}
		}(tc.Function.Name, tc.Function.Arguments, ch)
	}
	t.prefetch = p
}

func (t *taskRun) takePrefetched(callIndex int, argsJSON string) (tools.ToolResult, error, bool) {
	if t.prefetch == nil {
		return tools.ToolResult{}, nil, false
	}
	ch, ok := t.prefetch.slots[callIndex]
	if !ok {
		return tools.ToolResult{}, nil, false
	}
	delete(t.prefetch.slots, callIndex)
	r := <-ch
	if r.args != argsJSON {
		return tools.ToolResult{}, nil, false
	}
	return r.res, r.err, true
}
