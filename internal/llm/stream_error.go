package llm

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
)

// StreamError preserves a provider failure sent after HTTP headers succeeded.
type StreamError struct {
	API, Type, Code, Message, Param string
	StatusCode                      int
}

func (e *StreamError) Error() string {
	return fmt.Sprintf("LLM %s stream error (%s): %s", e.API, strings.Trim(strings.Join([]string{e.Type, e.Code}, "/"), "/"), e.Message)
}

func (e *StreamError) retryable() bool {
	switch e.Code {
	case "context_length_exceeded", "invalid_request_error", "invalid_api_key", "authentication_error", "permission_error", "content_policy_violation":
		return false
	}
	switch e.Type {
	case "invalid_request_error", "authentication_error", "permission_error", "not_found_error",
		"INVALID_ARGUMENT", "PERMISSION_DENIED", "UNAUTHENTICATED", "NOT_FOUND", "FAILED_PRECONDITION":
		return false
	}
	for _, code := range []string{e.Type, e.Code} {
		switch code {
		case "overloaded_error", "overloaded", "rate_limit_error", "rate_limit_exceeded",
			"server_error", "api_error", "internal_error", "timeout_error", "request_timeout",
			"RESOURCE_EXHAUSTED", "UNAVAILABLE", "INTERNAL", "DEADLINE_EXCEEDED", "ABORTED":
			return true
		}
	}
	switch e.StatusCode {
	case 408, 429, 500, 502, 503, 504, 529:
		return true
	}
	return false
}

var (
	errKeyBytes        = []byte("error")
	failedBytes        = []byte("failed")
	unicodeEscapeBytes = []byte(`\u`)
)

func isEmptyProviderError(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return true
	}
	switch string(trimmed) {
	case "null", "false", `""`, "{}":
		return true
	}
	if trimmed[0] == '{' && trimmed[len(trimmed)-1] == '}' && len(bytes.TrimSpace(trimmed[1:len(trimmed)-1])) == 0 {
		return true
	}
	return false
}

func streamProviderError(api string, data []byte) error {
	// Fast skip: valid JSON cannot have type="error", type="response.failed",
	// or an "error" key without containing "error", "failed", or a Unicode escape.
	if !bytes.Contains(data, errKeyBytes) && !bytes.Contains(data, failedBytes) && !bytes.Contains(data, unicodeEscapeBytes) {
		return nil
	}
	var event struct {
		Type     string          `json:"type"`
		Error    json.RawMessage `json:"error"`
		Response struct {
			Error json.RawMessage `json:"error"`
		} `json:"response"`
	}
	if json.Unmarshal(data, &event) != nil {
		return nil
	}
	raw := event.Error
	if event.Type == "error" && isEmptyProviderError(raw) {
		raw = json.RawMessage(data)
	}
	if event.Type == "response.failed" {
		raw = event.Response.Error
	}
	if event.Type != "error" && event.Type != "response.failed" && isEmptyProviderError(raw) {
		return nil
	}
	var detail struct {
		Type       string          `json:"type"`
		Code       json.RawMessage `json:"code"`
		Message    string          `json:"message"`
		Param      string          `json:"param"`
		Parameter  string          `json:"parameter"`
		Status     json.RawMessage `json:"status"`
		StatusCode int             `json:"status_code"`
	}
	_ = json.Unmarshal(raw, &detail)
	if detail.Message == "" {
		var msgStr string
		if json.Unmarshal(raw, &msgStr) == nil && msgStr != "" {
			detail.Message = msgStr
		}
	}
	code := ""
	if len(detail.Code) > 0 && string(detail.Code) != "null" {
		if json.Unmarshal(detail.Code, &code) != nil {
			code = string(detail.Code)
		}
	}
	if len(detail.Status) > 0 && string(detail.Status) != "null" {
		var statusInt int
		var statusStr string
		if json.Unmarshal(detail.Status, &statusInt) == nil {
			if detail.StatusCode == 0 {
				detail.StatusCode = statusInt
			}
		} else if json.Unmarshal(detail.Status, &statusStr) == nil && detail.Type == "" {
			detail.Type = statusStr
		}
	}
	if detail.Message == "" {
		detail.Message = "provider reported a failed stream"
	}
	if detail.StatusCode == 0 {
		detail.StatusCode, _ = strconv.Atoi(code)
	}
	param := detail.Param
	if param == "" {
		param = detail.Parameter
	}
	return &StreamError{API: api, Type: detail.Type, Code: code, Message: detail.Message, Param: param, StatusCode: detail.StatusCode}
}
