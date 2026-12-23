// Package mcp implements a lightweight Model Context Protocol (MCP) client
// supporting stdio subprocess servers and Streamable HTTP (+ SSE) servers.
package mcp

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync/atomic"
	"time"
)

const (
	ProtocolVersion    = "2025-03-26"
	DefaultCallTimeout = 60 * time.Second
)

// ServerConfig configures one MCP server (either stdio via Command or
// Streamable HTTP via URL).
type ServerConfig struct {
	Command        string            `json:"command,omitempty"`
	Args           []string          `json:"args,omitempty"`
	Env            map[string]string `json:"env,omitempty"`
	URL            string            `json:"url,omitempty"`
	Headers        map[string]string `json:"headers,omitempty"`
	Disabled       bool              `json:"disabled,omitempty"`
	TimeoutSeconds int               `json:"timeoutSeconds,omitempty"`
	// Keep always mounts this server in lazy mode instead of unloading it.
	Keep bool `json:"keep,omitempty"`
}

// Tool describes one tool exposed by an MCP server.
type Tool struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	InputSchema json.RawMessage `json:"inputSchema,omitempty"`
}

type jsonRPCRequest struct {
	JSONRPC string `json:"jsonrpc"`
	ID      int64  `json:"id,omitempty"`
	Method  string `json:"method"`
	Params  any    `json:"params,omitempty"`
}

type jsonRPCError struct {
	Code    int             `json:"code"`
	Message string          `json:"message"`
	Data    json.RawMessage `json:"data,omitempty"`
}

func (e *jsonRPCError) Error() string {
	if e == nil {
		return ""
	}
	return fmt.Sprintf("mcp rpc error %d: %s", e.Code, e.Message)
}

type jsonRPCResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Result  json.RawMessage `json:"result,omitempty"`
	Error   *jsonRPCError   `json:"error,omitempty"`
}

// Transport exchanges JSON-RPC 2.0 requests and notifications with an MCP server.
type Transport interface {
	Send(ctx context.Context, req jsonRPCRequest) (jsonRPCResponse, error)
	Notify(ctx context.Context, method string, params any) error
	Close() error
}

// Client speaks MCP JSON-RPC 2.0 over a Transport.
type Client struct {
	transport Transport
	nextID    atomic.Int64
	timeout   time.Duration
}

// NewClient wraps transport in an MCP client.
func NewClient(transport Transport, timeout time.Duration) *Client {
	if timeout <= 0 {
		timeout = DefaultCallTimeout
	}
	return &Client{transport: transport, timeout: timeout}
}

// Alive reports whether the underlying transport is still healthy.
func (c *Client) Alive() bool {
	if c == nil || c.transport == nil {
		return false
	}
	if probe, ok := c.transport.(interface{ Alive() bool }); ok {
		return probe.Alive()
	}
	return true
}

func (c *Client) call(ctx context.Context, method string, params any, out any) error {
	callCtx := ctx
	var cancel context.CancelFunc
	if _, hasDeadline := ctx.Deadline(); !hasDeadline && c.timeout > 0 {
		callCtx, cancel = context.WithTimeout(ctx, c.timeout)
		defer cancel()
	}
	id := c.nextID.Add(1)
	resp, err := c.transport.Send(callCtx, jsonRPCRequest{
		JSONRPC: "2.0",
		ID:      id,
		Method:  method,
		Params:  params,
	})
	if err != nil {
		return err
	}
	if resp.Error != nil {
		return resp.Error
	}
	if out != nil && len(resp.Result) > 0 {
		if err := json.Unmarshal(resp.Result, out); err != nil {
			return fmt.Errorf("decode %s result: %w", method, err)
		}
	}
	return nil
}

// Initialize performs the MCP initialize handshake and sends notifications/initialized.
func (c *Client) Initialize(ctx context.Context) error {
	params := map[string]any{
		"protocolVersion": ProtocolVersion,
		"capabilities":    map[string]any{},
		"clientInfo": map[string]any{
			"name":    "nook",
			"version": "1.0.0",
		},
	}
	var result struct {
		ProtocolVersion string `json:"protocolVersion"`
	}
	if err := c.call(ctx, "initialize", params, &result); err != nil {
		return fmt.Errorf("mcp initialize: %w", err)
	}
	_ = c.transport.Notify(ctx, "notifications/initialized", map[string]any{})
	return nil
}

// ListTools fetches all tools exposed by the server, following pagination cursors.
func (c *Client) ListTools(ctx context.Context) ([]Tool, error) {
	var all []Tool
	cursor := ""
	for page := 0; page < 32; page++ {
		var params any
		if cursor != "" {
			params = map[string]any{"cursor": cursor}
		} else {
			params = map[string]any{}
		}
		var res struct {
			Tools      []Tool `json:"tools"`
			NextCursor string `json:"nextCursor"`
		}
		if err := c.call(ctx, "tools/list", params, &res); err != nil {
			return nil, fmt.Errorf("mcp tools/list: %w", err)
		}
		all = append(all, res.Tools...)
		if res.NextCursor == "" || res.NextCursor == cursor {
			break
		}
		cursor = res.NextCursor
	}
	return all, nil
}

// CallTool invokes a named MCP tool with raw JSON arguments and returns the
// concatenated text output.
func (c *Client) CallTool(ctx context.Context, name, argsJSON string) (string, error) {
	args := map[string]any{}
	if strings.TrimSpace(argsJSON) != "" {
		if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
			return "", fmt.Errorf("invalid arguments for mcp tool %s: %w", name, err)
		}
	}
	params := map[string]any{
		"name":      name,
		"arguments": args,
	}
	var res struct {
		Content []struct {
			Type     string `json:"type"`
			Text     string `json:"text,omitempty"`
			MimeType string `json:"mimeType,omitempty"`
			Data     string `json:"data,omitempty"`
			Resource *struct {
				URI  string `json:"uri,omitempty"`
				Text string `json:"text,omitempty"`
			} `json:"resource,omitempty"`
		} `json:"content"`
		IsError bool `json:"isError"`
	}
	if err := c.call(ctx, "tools/call", params, &res); err != nil {
		return "", err
	}
	var parts []string
	for _, block := range res.Content {
		switch block.Type {
		case "text":
			if block.Text != "" {
				parts = append(parts, block.Text)
			}
		case "resource":
			if block.Resource != nil {
				if block.Resource.Text != "" {
					parts = append(parts, block.Resource.Text)
				} else if block.Resource.URI != "" {
					parts = append(parts, "[resource: "+block.Resource.URI+"]")
				}
			}
		case "image":
			parts = append(parts, fmt.Sprintf("[image: %s, %d base64 chars]", block.MimeType, len(block.Data)))
		default:
			if block.Text != "" {
				parts = append(parts, block.Text)
			}
		}
	}
	text := strings.Join(parts, "\n")
	if res.IsError {
		if text == "" {
			text = "mcp tool returned error"
		}
		return text, fmt.Errorf("%s", text)
	}
	return text, nil
}

// Close shuts down the underlying transport.
func (c *Client) Close() error {
	if c == nil || c.transport == nil {
		return nil
	}
	return c.transport.Close()
}
