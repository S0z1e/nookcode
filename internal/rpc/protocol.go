// Package rpc speaks JSONL over stdio for a GUI: one JSON object per
// line on stdin (requests) and stdout (responses and events), LF
// terminated, split on LF only. The MyGo demo client already speaks it,
// so a GUI written against this protocol needs only small changes to
// talk to this harness.
// Diagnostics go to stderr; stdout carries protocol data only.
package rpc

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"

	"nook/internal/agent"
	"nook/internal/llm"
	"nook/internal/textutil"
)

// Request is one line from the GUI. ID is echoed in the response when
// present; a request without one still gets a response, without an id.
type Request struct {
	accepted <-chan struct{}
	ID       string `json:"id,omitempty"`
	// Type is one of: prompt, approval_response, continuation_response,
	// question_response, abort, clear_queue, steer_prompt, get_state, help,
	// status, export, new_session, clear, compact, usage, jobs, skill, quit,
	// attach_image, list_pending_images, attach_file, list_pending_files,
	// attach_document, list_pending_documents, clear_pending_attachments,
	// set_model, set_effort, set_context_window, list_sessions, search_sessions, rename_session,
	// resume_session, delete_session, set_tool_mode, set_approval_mode,
	// undo, rollback, prune_artifacts, stop_job, list_plugins, list_models,
	// list_skills, history, subtasks, cancel_subtask, steer_subtask, command.
	Type string `json:"type"`
	// Message is the task for prompt, and the raw args string for
	// command (the text after "/name", unparsed). For compact it is an
	// optional follow-up, which makes the request run as a turn.
	Message string `json:"message,omitempty"`
	// TurnID selects a pending prompt for steer_prompt. For a new
	// prompt, the server assigns its own ID at acceptance.
	TurnID string `json:"turn_id,omitempty"`
	// ActiveTurnID is the running turn that steer_prompt should update.
	ActiveTurnID string `json:"active_turn_id,omitempty"`
	// Name is the skill name for skill, and the command name for
	// command (without the leading "/").
	Name string `json:"name,omitempty"`
	// Path is the user-selected file for attach_image, attach_file, or export.
	Path string `json:"path,omitempty"`
	// Model and Provider select a model for set_model: "provider/model"
	// arrives split via app.SplitModelArg; a bare model id searches the
	// current provider first, then the rest.
	Model    string `json:"model,omitempty"`
	Provider string `json:"provider,omitempty"`
	// Effort is the reasoning effort for set_effort (required; "" clears the
	// session override) and set_model (optional).
	Effort *string `json:"effort,omitempty"`
	// ContextWindow is the token limit for set_context_window (required; 0 clears the override).
	ContextWindow *int `json:"context_window,omitempty"`
	// Session is the session id for resume_session, delete_session, and history.
	Session string `json:"session,omitempty"`
	// New is the new id for rename_session (Name holds the old one).
	New string `json:"new,omitempty"`
	// Mode selects a tool mode or an approval mode for the corresponding request.
	Mode string `json:"mode,omitempty"`
	// ApprovalID names the approval_request being answered, for
	// approval_response. It is separate from ID, which correlates
	// the response to this request.
	ApprovalID string `json:"approval_id,omitempty"`
	// Approved answers an approval_request, for approval_response.
	Approved bool `json:"approved,omitempty"`
	// ContinuationID names the continuation_request being answered,
	// for continuation_response (the doom-loop guard's prompt, which
	// is deliberately separate from approval_response).
	ContinuationID string `json:"continuation_id,omitempty"`
	// Decision answers a continuation_request: "once", "session" or
	// "deny".
	Decision string `json:"decision,omitempty"`
	// UpdatedArgs is the edited arguments JSON for a
	// continuation_response, when the GUI let the user edit the
	// repeated call's input.
	UpdatedArgs string `json:"updated_args,omitempty"`
	// Count is the turn count for rollback (default 1 when omitted) or limit for search_sessions.
	Count int `json:"count,omitempty"`
	// Query is the search string for search_sessions.
	Query string `json:"query,omitempty"`
	// QuestionID names the question_request being answered, for
	// question_response (the ask_user tool's structured questions).
	QuestionID string `json:"question_id,omitempty"`
	// Answers answers a question_request, one per question.
	Answers []agent.QuestionAnswer `json:"answers,omitempty"`
	// ConnectionID verifies the target connection for approval_response,
	// continuation_response, and question_response. Empty means the current
	// connection.
	ConnectionID string `json:"connection_id,omitempty"`
	// JobID identifies a background job for stop_job.
	JobID string `json:"job_id,omitempty"`
	// InvocationID selects the delegate call for cancel_subtask and steer_subtask.
	InvocationID string `json:"invocation_id,omitempty"`
	// TrashID identifies a trashed session entry for restore_trash and purge_trash.
	TrashID string `json:"trash_id,omitempty"`
}

// Response is the reply to one request, correlated by ID. Type is "response"
// or "error"; an error response sets Error and may also include Data when
// structured recovery metadata applies (such as replay paging skip hints).
type Response struct {
	Sequence uint64 `json:"sequence,omitempty"`
	ID       string `json:"id,omitempty"`
	Type     string `json:"type"`
	Data     any    `json:"data,omitempty"`
	Error    string `json:"error,omitempty"`
}

// UsageJSON is one usage object: prompt/cached/completion/total tokens.
type UsageJSON struct {
	CacheUsageReported        bool   `json:"cache_usage_reported"`
	CacheUsageSource          string `json:"cache_usage_source,omitempty"`
	CacheReportedPromptTokens int    `json:"cache_reported_prompt_tokens"`
	Prompt                    int    `json:"prompt"`
	Cached                    int    `json:"cached"`
	Completion                int    `json:"completion"`
	Total                     int    `json:"total"`
	// Reasoning is the thinking part of the completion tokens: a
	// subset of Completion, never an extra charge. Omitted when the
	// provider did not report it.
	Reasoning int `json:"reasoning,omitempty"`
}

// Event is one line to the GUI. Only the fields for its Type are set;
// the rest are omitted. Types: ready, turn_started, text_delta,
// thinking_delta, thinking_end, step_usage, tool_start, tool_end,
// tool_backgrounded, background_wait, tool_background_done,
// approval_request, prompt_steered, agent_settled, compacted, notice, error.
type Event struct {
	OriginTurnID    string            `json:"origin_turn_id,omitempty"`
	OriginRequestID string            `json:"origin_request_id,omitempty"`
	OriginStepID    string            `json:"origin_step_id,omitempty"`
	Sequence        uint64            `json:"sequence,omitempty"`
	ConnectionID    string            `json:"connection_id,omitempty"`
	TurnID          string            `json:"turn_id,omitempty"`
	RequestID       string            `json:"request_id,omitempty"`
	StepID          string            `json:"step_id,omitempty"`
	Request         *llm.RequestTrace `json:"request,omitempty"`
	Operation       string            `json:"operation,omitempty"`
	Attempt         int               `json:"attempt,omitempty"`
	Type            string            `json:"type"`
	// ready: protocol version and session identity.
	Protocol       int    `json:"protocol,omitempty"`
	Session        string `json:"session,omitempty"`
	Model          string `json:"model,omitempty"`
	API            string `json:"api,omitempty"`
	Mode           string `json:"mode,omitempty"`
	Root           string `json:"root,omitempty"`
	MaxSteps       *int   `json:"max_steps,omitempty"`
	Resumed        bool   `json:"resumed,omitempty"`
	Messages       int    `json:"messages,omitempty"`
	ResumedMessage string `json:"resumed_message,omitempty"`
	// text_delta, background_wait, turn_started: the text.
	Text string `json:"text,omitempty"`
	// step_usage, agent_settled.
	Usage        *UsageJSON `json:"usage,omitempty"`
	SessionUsage *UsageJSON `json:"session_usage,omitempty"`
	RunUsage     *UsageJSON `json:"current_run_usage,omitempty"`
	// tool_start / tool_end / background events.
	SubtaskID    string `json:"subtask_id,omitempty"`
	Background   bool   `json:"background,omitempty"`
	ToolCallID   string `json:"tool_call_id,omitempty"`
	InvocationID string `json:"invocation_id,omitempty"`
	TargetPath   string `json:"target_path,omitempty"`

	Tool       string `json:"tool,omitempty"`
	Status     string `json:"status,omitempty"` // deferred means the tool did not execute
	ExitCode   *int   `json:"exit_code,omitempty"`
	OutputFile string `json:"output_file,omitempty"`
	Args       any    `json:"args,omitempty"`
	Output     string `json:"output,omitempty"`
	Truncated  bool   `json:"truncated,omitempty"`
	Error      string `json:"error,omitempty"`
	// tool_end only: display detail (write content / edit diff) and,
	// for grep/glob, the match count (0 omitted; the output text
	// says "no matches" then). The GUI renders these; the model
	// never sees them.
	Detail          string `json:"detail,omitempty"`
	Count           int    `json:"count,omitempty"`
	CountLowerBound bool   `json:"count_lower_bound,omitempty"`
	// tool_backgrounded / tool_background_done.
	Job string `json:"job,omitempty"`
	// background_wait: the waiting job ids, comma-separated.
	Jobs string `json:"jobs,omitempty"`
	// approval_request.
	ID     string `json:"id,omitempty"`
	Prompt string `json:"prompt,omitempty"`
	// approval_review.
	Decision string `json:"decision,omitempty"`
	// agent_settled.
	Aborted bool `json:"aborted,omitempty"`
	// agent_settled: structured terminal reason — "end_turn",
	// "max_turns", "abort", "error", "repeated_tool_call_denied"
	// or "continuation_timed_out" (plus "output_limit", "blocked",
	// "stop_cap", "verification_failed") — so the GUI never has to parse an error
	// string to tell how the turn ended. Aborted turns carry reason
	// "abort" and no error string: cancellation is not an error.
	Reason string `json:"reason,omitempty"`
	// outcome is a separate task-level result. Omitted when no completion claim
	// was established; end_turn alone does not mean the task is completed.
	Outcome string `json:"outcome,omitempty"`
	// continuation_request: how many identical calls were seen and
	// the threshold that tripped the guard.
	RepeatCount int `json:"repeat_count,omitempty"`
	Threshold   int `json:"threshold,omitempty"`
	// question_request: the ask_user tool's questions, in the
	// agent.QuestionRequest shape.
	Questions any `json:"questions,omitempty"`
	// ToolMode is the loop's tool mode ("default" or "plan") on
	// agent_settled, so the GUI knows which tools the next turn
	// offers without polling get_state.
	ToolMode string `json:"tool_mode,omitempty"`
	// compacted: the summary's token count (the completion tokens of
	// the compact call, which generated the summary). Messages
	// carries the new message count after the compact. Reason is "auto"
	// or "manual". SummaryText is a bounded UTF-8-safe preview of the
	// rendered summary/ledger message.
	SummaryTokens int                     `json:"summary_tokens,omitempty"`
	CompactMode   string                  `json:"compact_mode,omitempty"`
	BeforeTokens  int                     `json:"before_tokens,omitempty"`
	AfterTokens   int                     `json:"after_tokens,omitempty"`
	PrunedOutputs int                     `json:"pruned_outputs,omitempty"`
	Steps         int                     `json:"steps_summarized,omitempty"`
	DurationMS    int64                   `json:"duration_ms,omitempty"`
	SummaryText   string                  `json:"summary_text,omitempty"`
	SummaryTrunc  bool                    `json:"summary_truncated,omitempty"`
	BeforeParts   *agent.CompactBreakdown `json:"before_breakdown,omitempty"`
	AfterParts    *agent.CompactBreakdown `json:"after_breakdown,omitempty"`
	RetainedCount int                     `json:"retained_messages,omitempty"`
	Archive       string                  `json:"archive,omitempty"`
	// get_state answers (also carried in the response data, not events).
	Streaming   bool `json:"streaming,omitempty"`
	Queued      int  `json:"queued,omitempty"`
	Turns       int  `json:"turns,omitempty"`
	TotalTokens int  `json:"total_tokens,omitempty"`
}

// Typed RPC response payloads.
type (
	okResponse struct {
		OK bool `json:"ok"`
	}
	modeResponse struct {
		Mode string `json:"mode"`
	}
	abortResponse struct {
		Aborted bool `json:"aborted"`
	}
	clearQueueResponse struct {
		Cleared int `json:"cleared"`
	}
	subtasksResponse struct {
		Subtasks any `json:"subtasks"`
	}
	cancelSubResponse struct {
		Cancelled bool `json:"cancelled"`
	}
	steerSubResponse struct {
		Steered bool `json:"steered"`
	}
	pruneResponse struct {
		DeletedBlobs   int   `json:"deleted_blobs"`
		ReclaimedBytes int64 `json:"reclaimed_bytes"`
		PurgedTrash    int   `json:"purged_trash,omitempty"`
	}
	undoResponse struct {
		Restored []string `json:"restored"`
	}
	sessionIDResponse struct {
		Session string `json:"session"`
	}
	skillLoadedResponse struct {
		Loaded bool `json:"loaded"`
		Bytes  int  `json:"bytes"`
	}
	setModelResponse struct {
		Provider string `json:"provider"`
		Model    string `json:"model"`
		API      string `json:"api"`
		effortState
		EffortFallback bool `json:"effort_fallback"`
	}
	renameResponse struct {
		Renamed bool   `json:"renamed"`
		From    string `json:"from"`
		To      string `json:"to"`
	}
	resumeResponse struct {
		Session        string `json:"session"`
		Messages       int    `json:"messages"`
		ResumedMessage string `json:"resumed_message"`
	}
	deleteResponse struct {
		Deleted bool   `json:"deleted"`
		Session string `json:"session"`
	}
	restoreTrashResponse struct {
		Restored bool   `json:"restored"`
		ID       string `json:"id"`
		Session  string `json:"session"`
	}
	purgeTrashResponse struct {
		Purged bool   `json:"purged"`
		ID     string `json:"id"`
	}
	purgeExpiredTrashResponse struct {
		Purged         int   `json:"purged"`
		ReclaimedBytes int64 `json:"reclaimed_bytes"`
	}
	toolModeResponse struct {
		ToolMode string `json:"tool_mode"`
	}
	exportResponse struct {
		Exported bool   `json:"exported"`
		Path     string `json:"path"`
	}
	commandResponse struct {
		OK     bool   `json:"ok"`
		Output string `json:"output"`
	}
)

type promptAcceptResponse struct {
	Disposition string `json:"disposition"`
	TurnID      string `json:"turn_id"`
}

type steerPromptResponse struct {
	TurnID       string `json:"turn_id"`
	ActiveTurnID string `json:"active_turn_id"`
	Disposition  string `json:"disposition,omitempty"`
}

type rollbackResultResponse struct {
	RolledBack int    `json:"rolled_back"`
	Dropped    int    `json:"dropped"`
	Messages   int    `json:"messages"`
	Archive    string `json:"archive"`
}

// effortState is the session's reasoning effort as get_state, set_effort, and
// set_model report it.
type effortState struct {
	Effort             string `json:"effort"`
	SessionEffort      string `json:"session_effort"`
	ModelDefaultEffort string `json:"model_default_effort"`
}

type stateResponse struct {
	Session          string `json:"session"`
	Model            string `json:"model"`
	API              string `json:"api"`
	Mode             string `json:"mode"`
	ToolMode         string `json:"tool_mode"`
	Root             string `json:"root"`
	Streaming        bool   `json:"streaming"`
	WorkspaceTrusted bool   `json:"workspace_trusted"`
	Queued           int    `json:"queued"`
	Messages         int    `json:"messages"`
	Turns            int    `json:"turns"`
	TotalTokens      int    `json:"total_tokens"`
	ContextWindow    int    `json:"context_window"`
	MaxTokens        int    `json:"max_tokens"`
	MaxSteps         int    `json:"max_steps"`
	UndoTurns        int    `json:"undo_turns"`
	effortState
}

type contextWindowResponse struct {
	ContextWindow          int  `json:"context_window"`
	MaxTokens              int  `json:"max_tokens"`
	AutoCompactTokens      int  `json:"auto_compact_tokens,omitempty"`
	ContextTokens          int  `json:"context_tokens,omitempty"`
	ContextTokensEstimated bool `json:"context_tokens_estimated"`
}

type usageResponse struct {
	AutoCompactTokens      int        `json:"auto_compact_tokens,omitempty"`
	ContextTokens          int        `json:"context_tokens,omitempty"`
	ContextTokensEstimated bool       `json:"context_tokens_estimated"`
	Session                *UsageJSON `json:"session"`
	CurrentRun             *UsageJSON `json:"current_run"`
	Turns                  int        `json:"turns"`
}

type jobRow struct {
	ID         string  `json:"id"`
	Status     string  `json:"status"`
	Elapsed    float64 `json:"elapsed"`
	Command    string  `json:"command"`
	Cwd        string  `json:"cwd,omitempty"`
	OutputFile string  `json:"output_file,omitempty"`
	PID        int     `json:"pid,omitempty"`
	ExitCode   *int    `json:"exit_code,omitempty"`
	Error      string  `json:"error,omitempty"`
}

type sessionRow struct {
	ID       string `json:"id"`
	Messages int    `json:"messages"`
	Modified string `json:"modified"`
	Preview  string `json:"preview"`
	Current  bool   `json:"current"`
}

type trashRow struct {
	ID        string `json:"id"`
	SessionID string `json:"session_id,omitempty"`
	DeletedAt string `json:"deleted_at,omitempty"`
	ExpiresAt string `json:"expires_at,omitempty"`
	Bytes     int64  `json:"bytes,omitempty"`
	Corrupt   bool   `json:"corrupt,omitempty"`
	Error     string `json:"error,omitempty"`
}

type sessionMatchRow struct {
	Session  string `json:"session"`
	Role     string `json:"role"`
	Snippet  string `json:"snippet"`
	Messages int    `json:"messages"`
	Modified string `json:"modified"`
	Current  bool   `json:"current"`
}

type pluginRow struct {
	Name        string   `json:"name"`
	Version     string   `json:"version"`
	Description string   `json:"description"`
	Scope       string   `json:"scope,omitempty"`
	Tools       []string `json:"tools"`
	Commands    []string `json:"commands,omitempty"`
	Hooks       []string `json:"hooks,omitempty"`
	State       string   `json:"state"`
	Error       string   `json:"error,omitempty"`
}

type skillRow struct {
	Name        string `json:"name"`
	Description string `json:"description"`
}

type helpCommandRow struct {
	Name        string   `json:"name"`
	Aliases     []string `json:"aliases,omitempty"`
	Usage       string   `json:"usage"`
	Description string   `json:"description"`
}

type helpResponse struct {
	Commands []helpCommandRow `json:"commands"`
	Plugins  []string         `json:"plugins,omitempty"`
	Text     string           `json:"text"`
}

type imageAttachmentRow struct {
	Attached  bool   `json:"attached,omitempty"`
	Path      string `json:"path"`
	MediaType string `json:"media_type"`
	Bytes     int    `json:"bytes"`
	Width     int    `json:"width"`
	Height    int    `json:"height"`
}

type textAttachmentRow struct {
	Attached  bool   `json:"attached,omitempty"`
	Path      string `json:"path"`
	MediaType string `json:"media_type"`
	Bytes     int    `json:"bytes"`
}

type documentAttachmentRow struct {
	Attached       bool   `json:"attached,omitempty"`
	Path           string `json:"path"`
	Name           string `json:"name"`
	MediaType      string `json:"media_type"`
	Kind           string `json:"kind"`
	Bytes          int64  `json:"bytes"`
	Extraction     string `json:"extraction"`
	ExtractedBytes int    `json:"extracted_bytes"`
	Truncated      bool   `json:"truncated"`
}

type stopJobResponse struct {
	JobID      string `json:"job_id"`
	Text       string `json:"text"`
	ExitCode   *int   `json:"exit_code"`
	OutputFile string `json:"output_file"`
}

// encodeLine marshals v as one JSON object plus LF.
func encodeLine(v any) ([]byte, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	return append(b, '\n'), nil
}

// decodeRequest parses one LF-terminated line into a Request. Empty
// lines are the caller's to skip; a line that is not JSON is an error.
func decodeRequest(line string) (Request, error) {
	line = strings.TrimSuffix(line, "\n")
	line = strings.TrimSuffix(line, "\r")
	var req Request
	if err := json.Unmarshal([]byte(line), &req); err != nil {
		return req, err
	}
	if req.Type == "" {
		return req, fmt.Errorf("request has no type")
	}
	if !requestIDFits(req.ID) {
		return Request{}, fmt.Errorf("request id exceeds the output frame limit")
	}
	return req, nil
}

// requestIDFits reports whether an error response can echo id. JSON encoding
// expands <, > and & to \u escapes, so an id that fit in the 4 MiB input can
// still make the error envelope larger than one output frame.
func requestIDFits(id string) bool {
	if id == "" || len(id)*6+128 <= maxOutputFrameBytes {
		return true
	}
	line, err := json.Marshal(Response{ID: id, Type: "error", Sequence: math.MaxUint64, Error: "response exceeds the output frame limit"})
	return err == nil && len(line)+1 <= maxOutputFrameBytes
}

// parseToolArgs validates a tool-call arguments JSON string for an event.
// Valid JSON is returned as json.RawMessage so json.Marshal embeds it without
// decoding into intermediate maps; invalid JSON is returned as a raw string so
// the GUI still sees what was asked.
func parseToolArgs(argsJSON string) any {
	raw := []byte(argsJSON)
	if !json.Valid(raw) {
		return argsJSON
	}
	return json.RawMessage(raw)
}

// capOutput caps s at maxChars with a head+tail cut, like the loop's
// truncation of tool results for the LLM view: a GUI must never be
// flooded by one huge read. It returns the capped text and whether
// anything was cut.
func capOutput(s string, maxChars int) (string, bool) {
	if len(s) <= maxChars {
		return s, false
	}
	head := maxChars / 2
	tail := maxChars - head
	marker := fmt.Sprintf("\n[truncated: %d chars shown of %d]", maxChars, len(s))
	return textutil.Prefix(s, head) + marker + textutil.Suffix(s, tail), true
}
