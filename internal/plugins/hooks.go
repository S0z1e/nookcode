package plugins

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"nook/internal/llm"
)

type sessionPayload struct {
	Session string `json:"session"`
}

type sessionModePayload struct {
	Session string `json:"session"`
	Mode    string `json:"mode"`
}

type sessionSwitchPayload struct {
	Session  string `json:"session"`
	Previous string `json:"previous"`
}

func (p *Plugin) hasHook(event string) bool { return p.hookSet[event] }

func (r *Registry) hasAnyHook(event string) bool {
	if r == nil {
		return false
	}
	for _, p := range r.plugins {
		if p.hasHook(event) {
			return true
		}
	}
	return false
}

// forEachHook iterates over loaded plugins that registered event.
// inputFn builds the JSON input lazily; onErr handles callHook errors
// (nil defaults to fail-open stderr warning); fn handles the result and
// returns false to stop iterating early.
func (r *Registry) forEachHook(
	ctx context.Context,
	event string,
	inputFn func(*Plugin) (string, error),
	onErr func(*Plugin, error) bool,
	fn func(*Plugin, any) bool,
) {
	if !r.hasAnyHook(event) {
		return
	}
	timeout := r.timeout()
	for _, p := range r.plugins {
		if !p.hasHook(event) {
			continue
		}
		input, err := inputFn(p)
		if err != nil {
			fmt.Fprintf(os.Stderr, "warning: plugin %s %s hook input failed: %v\n", p.Name, event, err)
			continue
		}
		res, err := p.callHook(ctx, event, input, timeout)
		if err != nil {
			if onErr != nil {
				if !onErr(p, err) {
					return
				}
			} else {
				fmt.Fprintf(os.Stderr, "warning: plugin %s %s hook failed: %v\n", p.Name, event, err)
			}
			continue
		}
		if fn != nil && !fn(p, res) {
			return
		}
	}
}

func (r *Registry) RunToolCallHooks(ctx context.Context, tool, argsJSON string) (string, string) {
	if !r.hasAnyHook("tool_call") {
		return argsJSON, ""
	}
	hookArgs := hookArgsJSON(argsJSON)
	var denied string
	r.forEachHook(ctx, "tool_call",
		func(*Plugin) (string, error) { return hookCallInput(tool, hookArgs), nil },
		func(p *Plugin, err error) bool {
			denied = fmt.Sprintf("%s: tool_call hook failed: %v", p.Name, err)
			return false
		},
		func(p *Plugin, res any) bool {
			deny, rewrite, bad := interpretToolCallResult(res)
			if bad != "" {
				denied = fmt.Sprintf("%s: %s", p.Name, bad)
				return false
			}
			if deny != "" {
				denied = fmt.Sprintf("%s: %s", p.Name, deny)
				return false
			}
			if rewrite != "" {
				argsJSON, hookArgs = rewrite, rewrite
			}
			return true
		},
	)
	return argsJSON, denied
}

func (r *Registry) RunToolResultHooks(ctx context.Context, tool, argsJSON, result string, toolErr error) string {
	if !r.hasAnyHook("tool_result") {
		return result
	}
	hookArgs := hookArgsJSON(argsJSON)
	r.forEachHook(ctx, "tool_result",
		func(*Plugin) (string, error) { return hookResultInput(tool, hookArgs, result, toolErr), nil },
		nil,
		func(p *Plugin, res any) bool {
			if s, ok := hookResultString(p, res); ok {
				result = s
			}
			return true
		},
	)
	return result
}

func (r *Registry) runTextHooks(ctx context.Context, event string, payload any) []string {
	if !r.hasAnyHook(event) {
		return nil
	}
	input := marshalHookInput(payload)
	var parts []string
	r.forEachHook(ctx, event,
		func(*Plugin) (string, error) { return input, nil },
		nil,
		func(p *Plugin, res any) bool {
			if s, ok := hookTextResult(p, event, res); ok {
				parts = append(parts, "[plugin "+p.Name+"] "+s)
			}
			return true
		},
	)
	return parts
}

func (r *Registry) runNotifyHooks(ctx context.Context, event string, payload any) {
	if !r.hasAnyHook(event) {
		return
	}
	input := marshalHookInput(payload)
	r.forEachHook(ctx, event, func(*Plugin) (string, error) { return input, nil }, nil, nil)
}

func (r *Registry) RunBeforeAgentStartHooks(ctx context.Context, session, mode string) string {
	return strings.Join(r.runTextHooks(ctx, "before_agent_start", sessionModePayload{session, mode}), "\n")
}

func (r *Registry) RunContextHooks(ctx context.Context, session, mode string, msgs []llm.Message) []llm.Message {
	if !r.hasAnyHook("context") {
		return msgs
	}
	var cachedInput string
	var hasCached bool
	r.forEachHook(ctx, "context",
		func(*Plugin) (string, error) {
			if !hasCached {
				in, err := hookContextInput(session, mode, msgs)
				if err != nil {
					return "", err
				}
				cachedInput, hasCached = in, true
			}
			return cachedInput, nil
		},
		nil,
		func(p *Plugin, res any) bool {
			if next, ok := hookMessagesResult(p, res); ok {
				msgs = rehydrateImages(msgs, next)
				hasCached = false
			}
			return true
		},
	)
	return msgs
}

func (r *Registry) RunSessionBeforeCompactHooks(ctx context.Context, session string, messageCount int) []string {
	return r.runTextHooks(ctx, "session_before_compact", struct {
		Session  string `json:"session"`
		Messages int    `json:"messages"`
	}{session, messageCount})
}

func (r *Registry) RunStopHooks(ctx context.Context, session, lastText string) string {
	if !r.hasAnyHook("stop") {
		return ""
	}
	input := marshalHookInput(struct {
		Session  string `json:"session"`
		LastText string `json:"lastText"`
	}{session, lastText})
	var reason string
	r.forEachHook(ctx, "stop",
		func(*Plugin) (string, error) { return input, nil },
		nil,
		func(p *Plugin, res any) bool {
			if s, ok := hookTextResult(p, "stop", res); ok {
				reason = s
				return false
			}
			return true
		},
	)
	return reason
}

func (r *Registry) RunSessionStartHooks(ctx context.Context, session string) {
	r.runNotifyHooks(ctx, "session_start", sessionPayload{session})
}

func (r *Registry) RunSessionSwitchHooks(ctx context.Context, session, previous string) {
	r.runNotifyHooks(ctx, "session_switch", sessionSwitchPayload{session, previous})
}

func (r *Registry) RunSessionRenameHooks(ctx context.Context, name, previous string) {
	r.runNotifyHooks(ctx, "session_rename", sessionSwitchPayload{name, previous})
}

func hookTextResult(p *Plugin, event string, res any) (string, bool) {
	switch v := res.(type) {
	case nil:
		return "", false
	case string:
		if strings.TrimSpace(v) == "" {
			return "", false
		}
		return v, true
	default:
		fmt.Fprintf(os.Stderr, "warning: plugin %s %s hook returned a non-string value; ignoring it\n", p.Name, event)
		return "", false
	}
}

func hookMessagesResult(p *Plugin, res any) ([]llm.Message, bool) {
	data, _ := res.(json.RawMessage)
	if data == nil {
		return nil, false
	}
	var out []llm.Message
	if err := json.Unmarshal(data, &out); err != nil {
		fmt.Fprintf(os.Stderr, "warning: plugin %s context hook returned a value that is not a message list; keeping the original history\n", p.Name)
		return nil, false
	}
	for _, m := range out {
		switch m.Role {
		case "user", "assistant", "tool":
		default:
			fmt.Fprintf(os.Stderr, "warning: plugin %s context hook returned a message with role %q; keeping the original history\n", p.Name, m.Role)
			return nil, false
		}
	}
	return out, true
}

// rehydrateImages restores image and video bytes on a context hook's rewritten
// history and drops any media reference invented by the hook.
func rehydrateImages(orig, rewritten []llm.Message) []llm.Message {
	type key struct{ path, digest string }
	var byImage map[key]llm.Image
	var byVideo map[key]llm.Video
	for _, m := range orig {
		for _, img := range m.Images {
			if byImage == nil {
				byImage = map[key]llm.Image{}
			}
			byImage[key{img.Path, img.Digest}] = img
		}
		for _, vid := range m.Videos {
			if byVideo == nil {
				byVideo = map[key]llm.Video{}
			}
			byVideo[key{vid.Path, vid.Digest}] = vid
		}
	}
	for i := range rewritten {
		if len(rewritten[i].Images) > 0 {
			kept := rewritten[i].Images[:0]
			for _, img := range rewritten[i].Images {
				if src, ok := byImage[key{img.Path, img.Digest}]; ok {
					kept = append(kept, src)
				}
			}
			rewritten[i].Images = kept
		}
		if len(rewritten[i].Videos) > 0 {
			kept := rewritten[i].Videos[:0]
			for _, vid := range rewritten[i].Videos {
				if src, ok := byVideo[key{vid.Path, vid.Digest}]; ok {
					kept = append(kept, src)
				}
			}
			rewritten[i].Videos = kept
		}
	}
	return rewritten
}

func marshalHookInput(v any) string {
	b, _ := json.Marshal(v)
	return string(b)
}

func hookContextInput(session, mode string, msgs []llm.Message) (string, error) {
	b, err := json.Marshal(struct {
		Session  string        `json:"session"`
		Mode     string        `json:"mode"`
		Messages []llm.Message `json:"messages"`
	}{Session: session, Mode: mode, Messages: msgs})
	if err != nil {
		return "", err
	}
	return string(b), nil
}

// hookArgsJSON returns argsJSON if it is valid JSON, or "{}" otherwise.
func hookArgsJSON(argsJSON string) string {
	if strings.TrimSpace(argsJSON) == "" || !json.Valid([]byte(argsJSON)) {
		return "{}"
	}
	return argsJSON
}

func hookCallInput(tool, argsJSON string) string {
	return marshalHookInput(struct {
		Tool string          `json:"tool"`
		Args json.RawMessage `json:"args"`
	}{Tool: tool, Args: json.RawMessage(argsJSON)})
}

func hookResultInput(tool, argsJSON, result string, toolErr error) string {
	var errPtr *string
	if toolErr != nil {
		s := toolErr.Error()
		errPtr = &s
	}
	return marshalHookInput(struct {
		Tool   string          `json:"tool"`
		Args   json.RawMessage `json:"args"`
		Result string          `json:"result"`
		Error  *string         `json:"error"`
	}{Tool: tool, Args: json.RawMessage(argsJSON), Result: result, Error: errPtr})
}

func interpretToolCallResult(res any) (deny, rewrite, bad string) {
	switch v := res.(type) {
	case nil:
		return "", "", ""
	case bool:
		if v {
			return "", "", ""
		}
		return "", "", "tool_call hook returned false"
	case map[string]any:
		if d, ok := v["deny"]; ok {
			s, ok := d.(string)
			if !ok || strings.TrimSpace(s) == "" {
				return "", "", "tool_call hook denied the call without a reason"
			}
			return s, "", ""
		}
		if a, ok := v["args"]; ok {
			m, ok := a.(map[string]any)
			if !ok {
				return "", "", "tool_call hook returned args that is not an object"
			}
			b, err := json.Marshal(m)
			if err != nil {
				return "", "", fmt.Sprintf("tool_call hook returned args that are not JSON: %v", err)
			}
			return "", string(b), ""
		}
		return "", "", ""
	default:
		return "", "", "tool_call hook returned an unexpected value"
	}
}

func hookResultString(p *Plugin, res any) (string, bool) {
	switch v := res.(type) {
	case nil:
		return "", false
	case string:
		return v, true
	default:
		fmt.Fprintf(os.Stderr, "warning: plugin %s tool_result hook returned a non-string value; keeping the original result\n", p.Name)
		return "", false
	}
}
