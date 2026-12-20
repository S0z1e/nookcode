package plugins

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/MoeForge/moejs"
)

type callResult struct {
	res   moejs.Value
	value any
	err   error
}

type toolEnvelope struct {
	text    string
	isError bool
	hasEnv  bool
}

// errPluginCancelled is a responsive user or harness cancellation. It is not
// evidence that the runtime is wedged, so it must not mark the plugin broken.
var errPluginCancelled = errors.New("plugin call cancelled")

func loadProgram(ctx context.Context, reg *Registry, dir string, program HookProgram) (*Plugin, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	m := program.Manifest
	var mod *moejs.Module
	var err error
	if strings.EqualFold(filepath.Ext(m.Entry), ".ts") {
		mod, err = moejs.CompileTS(m.Entry, program.Source)
	} else {
		mod, err = moejs.Compile(m.Entry, program.Source)
	}
	if err != nil {
		return nil, fmt.Errorf("compile entry %q: %w", m.Entry, err)
	}
	p := &Plugin{
		Name: m.Name, Description: m.Description, Version: m.Version,
		Dir: dir, DataDir: filepath.Join(dir, "data"),
		registry:       reg,
		byName:         map[string]*Tool{},
		commandsByName: map[string]*Command{},
		loading:        true,
	}
	p.rt = moejs.NewRuntime(moejs.Options{
		MemoryLimit:        DefaultMemoryLimit,
		DisableDynamicCode: true,
	})
	loaded := false
	defer func() {
		if !loaded {
			closeRuntime(p.rt)
		}
	}()
	if err := p.installHostAPI(); err != nil {
		return nil, fmt.Errorf("install host API: %w", err)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	stopInterrupt := context.AfterFunc(ctx, func() { p.rt.Interrupt(ctx.Err()) })
	defer stopInterrupt()
	if err := p.rt.Load(mod); err != nil {
		return nil, fmt.Errorf("load entry %q: %w", m.Entry, err)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	p.loading = false
	if len(p.hooks) > 0 {
		p.hookSet = make(map[string]bool, len(p.hooks))
		for ev := range p.hooks {
			p.hookSet[ev] = true
		}
	}
	tc, tr, st := p.hookSet["tool_call"], p.hookSet["tool_result"], p.hookSet["stop"]
	if tc || tr || st {
		program.ToolCall, program.ToolResult, program.Stop = tc, tr, st
		p.program = program
	}
	loaded = true
	return p, nil
}

// invokeLocked acquires p.mu, ensures the runtime is ready, lets prepare
// snapshot any plugin-owned handlers under p.mu, and executes the returned
// thunk inside runWithTimeout so every JS allocation (ParseJSONString,
// CallFunction, ToGo, AppendJSON) is timeout-bounded and memory-limit safe.
func (p *Plugin) invokeLocked(
	ctx context.Context,
	timeout time.Duration,
	errPrefix string,
	prepare func(rt *moejs.Runtime) func() callResult,
) (callResult, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if err := p.ensureReadyLocked(ctx); err != nil {
		return callResult{}, err
	}
	cr, err := p.runWithTimeout(ctx, timeout, prepare(p.rt))
	if err != nil {
		if errPrefix != "" {
			return callResult{}, fmt.Errorf("%s: %w", errPrefix, err)
		}
		return callResult{}, err
	}
	return cr, nil
}

func (p *Plugin) call(ctx context.Context, t *Tool, argsJSON string, timeout time.Duration) (string, error) {
	if strings.TrimSpace(argsJSON) == "" {
		argsJSON = "{}"
	}
	prefix := fmt.Sprintf("plugin %s tool %s", p.Name, t.Name)
	cr, err := p.invokeLocked(ctx, timeout, prefix, func(rt *moejs.Runtime) func() callResult {
		handler := t.handler
		return func() callResult {
			argVal, err := rt.ParseJSONString(argsJSON)
			if err != nil {
				return callResult{err: fmt.Errorf("bad args JSON: %w", err)}
			}
			res, err := rt.CallFunction(handler, moejs.Undefined(), argVal)
			res, err = unwrapAsync(rt, res, err)
			if err != nil {
				return callResult{err: err}
			}
			g, err := rt.ToGo(res)
			if err != nil {
				return callResult{err: err}
			}
			if obj, ok := g.(map[string]any); ok {
				if failed, ok := obj["isError"].(bool); ok {
					text, ok := obj["text"].(string)
					if !ok {
						return callResult{value: toolEnvelope{hasEnv: true}, err: errors.New("plugin result with isError requires text")}
					}
					return callResult{value: toolEnvelope{text: capObservation(text), isError: failed, hasEnv: true}}
				}
			}
			text, err := resultFromGo(rt, res, g)
			return callResult{value: text, err: err}
		}
	})
	if err != nil {
		return "", err
	}
	if env, ok := cr.value.(toolEnvelope); ok && env.hasEnv {
		if cr.err != nil {
			return "", cr.err
		}
		if env.isError {
			return env.text, fmt.Errorf("%s: %s", prefix, env.text)
		}
		return env.text, nil
	}
	if cr.err != nil {
		return "", fmt.Errorf("%s: %w", prefix, cr.err)
	}
	s, _ := cr.value.(string)
	return s, nil
}

func (p *Plugin) callCommand(ctx context.Context, c *Command, args string, timeout time.Duration) (string, error) {
	prefix := fmt.Sprintf("plugin %s command %s", p.Name, c.Name)
	cr, err := p.invokeLocked(ctx, timeout, prefix, func(rt *moejs.Runtime) func() callResult {
		handler := c.handler
		return func() callResult {
			res, err := rt.CallFunction(handler, moejs.Undefined(), moejs.String(args))
			res, err = unwrapAsync(rt, res, err)
			if err != nil {
				return callResult{err: err}
			}
			text, err := resultString(rt, res)
			return callResult{value: text, err: err}
		}
	})
	if err != nil {
		return "", err
	}
	if cr.err != nil {
		return "", fmt.Errorf("%s: %w", prefix, cr.err)
	}
	s, _ := cr.value.(string)
	return s, nil
}

func (p *Plugin) callHook(ctx context.Context, event, inputJSON string, timeout time.Duration) (any, error) {
	asJSON := event == "context"
	cr, err := p.invokeLocked(ctx, timeout, "", func(rt *moejs.Runtime) func() callResult {
		handler := p.hooks[event]
		return func() callResult {
			argVal, err := rt.ParseJSONString(inputJSON)
			if err != nil {
				return callResult{err: fmt.Errorf("bad hook input JSON: %w", err)}
			}
			res, err := rt.CallFunction(handler, moejs.Undefined(), argVal)
			res, err = unwrapAsync(rt, res, err)
			if err != nil {
				return callResult{err: err}
			}
			if asJSON {
				if res.IsUndefined() || res.IsNull() {
					return callResult{}
				}
				data, err := rt.AppendJSON(nil, res)
				return callResult{value: json.RawMessage(data), err: err}
			}
			value, err := rt.ToGo(res)
			return callResult{value: value, err: err}
		}
	})
	if err != nil {
		return nil, err
	}
	return cr.value, cr.err
}

func isRuntimeResetErr(err error) bool {
	var ie *moejs.InterruptedError
	return errors.Is(err, moejs.ErrMemoryLimit) || errors.As(err, &ie)
}

// runWithTimeout runs fn on a goroutine and waits for it, ctx, or timeout.
// Caller holds p.mu. Memory-limit or interrupt errors reset the runtime.
func (p *Plugin) runWithTimeout(ctx context.Context, timeout time.Duration, run func() callResult) (callResult, error) {
	done := make(chan callResult, 1)
	go func() { done <- run() }()
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	select {
	case cr := <-done:
		if cr.err != nil && isRuntimeResetErr(cr.err) {
			p.rt.ClearInterrupt()
			p.rt.ResetAllocation()
		}
		return cr, nil
	case <-ctx.Done():
		p.interruptAndWait(ctx, done, errPluginCancelled)
		return callResult{}, ctx.Err()
	case <-timer.C:
		p.interruptAndWait(ctx, done, errors.New("plugin call timed out"))
		return callResult{}, fmt.Errorf("timed out after %s", timeout)
	}
}

func unwrapAsync(rt *moejs.Runtime, res moejs.Value, err error) (moejs.Value, error) {
	if err != nil {
		return res, err
	}
	if state, val, ok := moejs.PromiseResult(res); ok {
		switch state {
		case moejs.PromiseFulfilled:
			return val, nil
		case moejs.PromiseRejected:
			s, convErr := resultString(rt, val)
			if convErr != nil {
				if isRuntimeResetErr(convErr) {
					return res, fmt.Errorf("async handler rejected: %w", convErr)
				}
				return res, errors.New("async handler rejected")
			}
			if s != "" {
				return res, fmt.Errorf("async handler rejected: %s", s)
			}
			return res, errors.New("async handler rejected")
		default:
			return res, fmt.Errorf("async handler returned a %s promise; async handlers must settle without awaiting", promiseStateName(state))
		}
	}
	return res, nil
}

func promiseStateName(state moejs.PromiseState) string {
	switch state {
	case moejs.PromisePending:
		return "pending"
	case moejs.PromiseFulfilled:
		return "fulfilled"
	case moejs.PromiseRejected:
		return "rejected"
	}
	return "unknown"
}

func closeRuntime(rt any) {
	switch c := rt.(type) {
	case interface{ Close() error }:
		_ = c.Close()
	case interface{ Close() }:
		c.Close()
	}
}

func resultFromGo(rt *moejs.Runtime, v moejs.Value, g any) (string, error) {
	var s string
	switch t := g.(type) {
	case nil:
		s = ""
	case string:
		s = t
	default:
		b, err := rt.AppendJSON(nil, v)
		if err != nil {
			return "", err
		}
		s = string(b)
	}
	return capObservation(s), nil
}

func resultString(rt *moejs.Runtime, v moejs.Value) (string, error) {
	if v.IsUndefined() || v.IsNull() {
		return "", nil
	}
	g, err := rt.ToGo(v)
	if err != nil {
		return "", err
	}
	return resultFromGo(rt, v, g)
}

func capObservation(s string) string {
	if len(s) <= MaxObservationRunes {
		return s
	}
	runes := 0
	for i := range s {
		if runes == MaxObservationRunes {
			return s[:i] + "\n[… truncated: plugin output continues, first 32 KiB shown]"
		}
		runes++
	}
	return s
}
