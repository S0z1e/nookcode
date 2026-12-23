package rpc

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"

	"nook/internal/agent"
	"nook/internal/app"
	"nook/internal/llm"
	"nook/internal/session"
	"nook/internal/tools"
)

// handlePrompt routes built-in slash commands via app.ParseSlashCommand (shared
// with the REPL), plugin slash commands via app.ParsePluginCommand, and treats
// all other text as a model prompt.
func (s *Server) handlePrompt(req Request) {
	req.Message = strings.TrimSpace(req.Message)
	if req.Message == "" {
		s.respond(req, nil, errors.New("prompt message is empty"))
		return
	}
	if cmd, ok := app.ParseSlashCommand(req.Message); ok {
		if cmd.UsageErr != "" {
			s.respond(req, nil, errors.New(cmd.UsageErr))
			return
		}
		ctrl := slashToRequest(req.ID, cmd)
		switch cmd.Kind {
		case app.SlashReadOnly:
			s.handleQuery(ctrl)
		case app.SlashImmediate:
			s.handleSetApprovalMode(ctrl)
		default:
			s.enqueue(ctrl, workControl)
		}
		return
	}
	if name, args, ok := app.ParsePluginCommand(req.Message); ok && s.app.Plugins != nil && s.app.Plugins.HasCommand(name) {
		s.enqueue(Request{ID: req.ID, Type: "command", Name: name, Message: args}, workControl)
		return
	}
	req.TurnID = rand.Text()
	accepted := make(chan struct{})
	req.accepted = accepted
	s.enqueue(req, workPrompt)
	close(accepted)
}

func slashToRequest(id string, cmd app.SlashCommand) Request {
	ctrl := Request{ID: id, Type: cmd.RPCType}
	switch cmd.RPCType {
	case "skill":
		ctrl.Name = cmd.Arg
	case "attach_image", "attach_file", "export":
		ctrl.Path = cmd.Arg
	case "set_model":
		ctrl.Provider, ctrl.Model = app.SplitModelArg(cmd.Arg)
	case "set_approval_mode":
		ctrl.Mode = cmd.Arg
	case "resume_session":
		ctrl.Session = cmd.Arg
	case "rename_session":
		parts := strings.Fields(cmd.Arg)
		if len(parts) == 2 {
			ctrl.Name, ctrl.New = parts[0], parts[1]
		}
	case "search_sessions":
		ctrl.Query = cmd.Arg
	case "stop_job":
		ctrl.JobID = cmd.Arg
	case "trash":
		ctrl.Subcommand, ctrl.Arg = cmd.Subcommand, cmd.Arg
	case "rollback":
		n := 1
		if cmd.Arg != "" {
			n, _ = strconv.Atoi(cmd.Arg)
		}
		ctrl.Count = n
	}
	return ctrl
}

func (s *Server) execTrash(req Request) (any, bool, error) {
	switch req.Subcommand {
	case "", "list":
		entries, err := session.ListTrash()
		if err != nil {
			return nil, false, err
		}
		rows := make([]trashEntryRow, 0, len(entries))
		for _, e := range entries {
			rows = append(rows, trashEntryRow{
				ID: e.ID, SessionID: e.SessionID,
				DeletedAt: e.DeletedAt.Format(time.RFC3339),
				Artifacts: e.Artifacts, Bytes: e.Bytes, Corrupt: e.Corrupt,
			})
		}
		return trashListResponse{Entries: rows}, false, nil
	case "restore":
		if req.Arg == "" {
			return nil, false, errors.New("trash restore requires an id")
		}
		if err := session.RestoreTrash(req.Arg); err != nil {
			return nil, false, err
		}
		return trashActionResponse{Restored: req.Arg}, true, nil
	case "purge":
		if req.Arg == "" {
			return nil, false, errors.New("trash purge requires an id")
		}
		if err := session.PurgeTrash(req.Arg); err != nil {
			return nil, false, err
		}
		return trashActionResponse{Purged: req.Arg}, false, nil
	case "purge-expired":
		n, err := session.PurgeExpiredTrash(time.Now())
		if err != nil {
			return nil, false, err
		}
		return trashActionResponse{PurgedExpired: n}, false, nil
	default:
		return nil, false, fmt.Errorf("unknown trash subcommand %q", req.Subcommand)
	}
}

func (s *Server) handleQuery(req Request) {
	s.mu.Lock()
	st := s.state
	s.mu.Unlock()
	switch req.Type {
	case "get_state":
		s.workMu.Lock()
		queued := s.work.len()
		s.workMu.Unlock()
		undoTurns := 0
		if s.app != nil && s.app.Undo != nil {
			undoTurns = s.app.Undo.Len()
		}
		s.respond(req, stateResponse{
			Session: st.sessionID, Model: st.model, API: st.api,
			Mode: st.mode, ToolMode: st.toolMode, Root: st.root, Streaming: st.streaming,
			WorkspaceTrusted: st.workspaceTrusted, Queued: queued, Messages: st.messages,
			Turns: st.turns, TotalTokens: st.sessionUsage.TotalTokens,
			ContextWindow: st.contextWindow, MaxTokens: st.maxTokens,
			MaxSteps: st.maxSteps, UndoTurns: undoTurns,
		}, nil)
	case "status":
		status := st.status
		if s.app != nil {
			if s.app.Undo != nil {
				status.UndoTurns = s.app.Undo.Len()
			}
			if s.app.Cfg != nil && s.app.Cfg.Exec != nil {
				status.TodoCount = len(s.app.Cfg.Exec.ListTodos())
			}
		}
		s.respond(req, status, nil)
	case "help":
		s.respond(req, s.helpPayload(), nil)
	case "usage":
		s.respond(req, usageResponse{
			Session: usageJSON(st.sessionUsage), CurrentRun: usageJSON(st.runUsage), Turns: st.turns,
		}, nil)
	case "jobs":
		s.respond(req, struct {
			Jobs []jobRow `json:"jobs"`
		}{Jobs: s.jobsList()}, nil)
	case "todos":
		var items []tools.TodoItem
		if s.app != nil && s.app.Cfg != nil && s.app.Cfg.Exec != nil {
			items = s.app.Cfg.Exec.ListTodos()
		}
		if items == nil {
			items = []tools.TodoItem{}
		}
		s.respond(req, struct {
			Todos []tools.TodoItem `json:"todos"`
		}{Todos: items}, nil)
	case "list_sessions":
		list, err := session.List()
		if err != nil {
			s.respond(req, nil, err)
			return
		}
		rows := make([]sessionRow, 0, len(list))
		for _, info := range list {
			rows = append(rows, sessionRow{
				ID: info.ID, Messages: info.Messages,
				Modified: info.Modified.Format(time.RFC3339), Preview: info.Preview,
				Current: info.ID == st.sessionID,
			})
		}
		s.respond(req, struct {
			Sessions []sessionRow `json:"sessions"`
		}{Sessions: rows}, nil)
	case "search_sessions":
		matches, err := session.Search(req.Query, req.Count)
		if err != nil {
			s.respond(req, nil, err)
			return
		}
		rows := make([]sessionMatchRow, 0, len(matches))
		for _, m := range matches {
			rows = append(rows, sessionMatchRow{
				Session: m.SessionID, Role: m.Role, Snippet: m.Snippet,
				Messages: m.Messages, Modified: m.Modified.Format(time.RFC3339),
				Current: m.SessionID == st.sessionID,
			})
		}
		s.respond(req, struct {
			Matches []sessionMatchRow `json:"matches"`
		}{Matches: rows}, nil)
	case "list_plugins":
		s.respond(req, struct {
			Plugins []pluginRow `json:"plugins"`
		}{Plugins: s.pluginsList()}, nil)
	case "list_models":
		s.respond(req, struct {
			Providers []app.ResolvedProvider `json:"providers"`
		}{Providers: app.ListResolvedModels(s.app.Config)}, nil)
	case "list_skills":
		s.respond(req, struct {
			Skills []skillRow `json:"skills"`
		}{Skills: s.skillsList()}, nil)
	case "history":
		id := req.Session
		if id == "" {
			id = st.sessionID
		}
		if err := session.ValidateSessionID(id); err != nil {
			s.respond(req, nil, err)
			return
		}
		var (
			msgs []llm.Message
			err  error
		)
		if id == st.sessionID && st.store != nil {
			msgs, err = st.store.Load()
		} else {
			msgs, err = session.Load(id)
		}
		if err != nil {
			s.respond(req, nil, err)
			return
		}
		if msgs == nil {
			msgs = []llm.Message{}
		}
		s.respond(req, struct {
			Session  string        `json:"session"`
			Messages []llm.Message `json:"messages"`
		}{Session: id, Messages: msgs}, nil)
	}
}

func (s *Server) helpPayload() helpResponse {
	specs := app.BuiltinSlashCommands()
	rows := make([]helpCommandRow, 0, len(specs))
	var b strings.Builder
	b.WriteString("Built-in commands:\n")
	for i, sp := range specs {
		rows = append(rows, helpCommandRow{Name: sp.Name, Aliases: sp.Aliases, Usage: sp.Usage, Description: sp.Description})
		if i > 0 {
			b.WriteByte('\n')
		}
		fmt.Fprintf(&b, "  %-22s %s", sp.Usage, sp.Description)
	}
	var pluginCmds []string
	if s.app != nil && s.app.Plugins != nil {
		if names := s.app.Plugins.CommandNames(); len(names) > 0 {
			pluginCmds = names
			b.WriteString("\n\nPlugin commands:\n")
			for i, name := range names {
				if i > 0 {
					b.WriteByte('\n')
				}
				fmt.Fprintf(&b, "  /%s", name)
			}
		}
	}
	return helpResponse{Commands: rows, Plugins: pluginCmds, Text: b.String()}
}

func (s *Server) pluginsList() []pluginRow {
	if s.app == nil || s.app.Plugins == nil {
		return []pluginRow{}
	}
	infos := s.app.Plugins.Infos()
	list := make([]pluginRow, 0, len(infos))
	for _, info := range infos {
		list = append(list, pluginRow{
			Name: info.Name, Version: info.Version,
			Description: info.Description, Tools: info.Tools,
			State: info.State, Error: info.Reason,
		})
	}
	return list
}

func (s *Server) skillsList() []skillRow {
	if s.app == nil {
		return []skillRow{}
	}
	list := make([]skillRow, 0, len(s.app.Skills))
	for _, sk := range s.app.Skills {
		list = append(list, skillRow{Name: sk.Name, Description: sk.Description})
	}
	return list
}

func (s *Server) jobsList() []jobRow {
	if s.app == nil || s.app.Cfg == nil || s.app.Cfg.Exec == nil {
		return []jobRow{}
	}
	jobs := s.app.Cfg.Exec.Jobs()
	list := make([]jobRow, 0, len(jobs))
	for _, j := range jobs {
		snap := j.Snapshot()
		row := jobRow{
			ID: snap.ID, Status: fmt.Sprintf("%s", snap.Status),
			Elapsed: j.Elapsed().Seconds(), Command: snap.Command,
			Cwd: snap.Cwd, OutputFile: snap.OutputFile, PID: snap.PID,
		}
		if snap.Status == tools.JobDone {
			code := snap.Result.ExitCode
			row.ExitCode = &code
			if snap.Result.Err != nil {
				row.Error = snap.Result.Err.Error()
			}
		}
		list = append(list, row)
	}
	return list
}

func (s *Server) execControl(ctx context.Context, req Request) (data any, refresh bool, err error) {
	switch req.Type {
	case "trash":
		return s.execTrash(req)
	case "prune_artifacts":
		report, err := session.PruneArtifacts(ctx, time.Now())
		return pruneResponse{DeletedBlobs: report.DeletedBlobs, ReclaimedBytes: report.ReclaimedBytes}, false, err
	case "clear":
		if err := s.runner.ClearHistory(); err != nil {
			return nil, false, err
		}
		return okResponse{OK: true}, true, nil
	case "compact":
		s.runner.Handle(ctx, "/compact")
		if s.runner.LastErr != nil {
			return nil, true, s.runner.LastErr
		}
		return okResponse{OK: true}, true, nil
	case "undo":
		paths, err := s.app.Undo.UndoLastTurn()
		if err != nil {
			return nil, false, err
		}
		return undoResponse{Restored: paths}, false, nil
	case "rollback":
		n := max(req.Count, 1)
		dropped, archive, err := s.runner.Rollback(n)
		if err != nil {
			return nil, false, err
		}
		return rollbackResultResponse{RolledBack: n, Dropped: dropped, Messages: len(s.app.History), Archive: archive}, true, nil
	case "new_session":
		id, err := s.runner.NewSession()
		if err != nil {
			return nil, false, err
		}
		return sessionIDResponse{Session: id}, true, nil
	case "skill":
		n, err := s.runner.LoadSkill(req.Name)
		if err != nil {
			return nil, false, err
		}
		return skillLoadedResponse{Loaded: true, Bytes: n}, true, nil
	case "attach_image":
		img, err := s.app.AttachImage(req.Path)
		if err != nil {
			return nil, false, err
		}
		return imageAttachmentRow{
			Attached: true, Path: img.Path, MediaType: img.MediaType,
			Bytes: img.Bytes, Width: img.Width, Height: img.Height,
		}, false, nil
	case "list_pending_images":
		images := make([]imageAttachmentRow, 0, len(s.app.PendingImages))
		for _, img := range s.app.PendingImages {
			images = append(images, imageAttachmentRow{
				Path: img.Path, MediaType: img.MediaType,
				Bytes: img.Bytes, Width: img.Width, Height: img.Height,
			})
		}
		return struct {
			Images []imageAttachmentRow `json:"images"`
		}{Images: images}, false, nil
	case "attach_file":
		file, err := s.app.AttachFile(req.Path)
		if err != nil {
			return nil, false, err
		}
		return textAttachmentRow{Attached: true, Path: file.Path, MediaType: "text/plain", Bytes: len(file.Content)}, false, nil
	case "list_pending_files":
		files := make([]textAttachmentRow, 0, len(s.app.PendingFiles))
		for _, file := range s.app.PendingFiles {
			files = append(files, textAttachmentRow{Path: file.Path, MediaType: "text/plain", Bytes: len(file.Content)})
		}
		return struct {
			Files []textAttachmentRow `json:"files"`
		}{Files: files}, false, nil
	case "set_model":
		provName, modelID, api, err := s.app.SwitchModel(req.Provider, req.Model)
		if err != nil {
			return nil, false, err
		}
		return setModelResponse{Provider: provName, Model: modelID, API: api}, true, nil
	case "rename_session":
		if req.Name == "" || req.New == "" {
			return nil, false, fmt.Errorf(`rename_session needs {"name": old, "new": new}`)
		}
		if err := s.app.RenameSession(req.Name, req.New); err != nil {
			return nil, false, err
		}
		return renameResponse{Renamed: true, From: req.Name, To: req.New}, true, nil
	case "resume_session":
		if req.Session == "" {
			return nil, false, fmt.Errorf(`resume_session needs {"session": id}`)
		}
		n, err := s.runner.ResumeSession(req.Session)
		if err != nil {
			return nil, false, err
		}
		return resumeResponse{Session: req.Session, Messages: n, ResumedMessage: s.app.ResumedMessage}, true, nil
	case "delete_session":
		if req.Session == "" {
			return nil, false, fmt.Errorf(`delete_session needs {"session": id}`)
		}
		if s.app.Store != nil && s.app.Store.Owns(req.Session) {
			return nil, false, fmt.Errorf("cannot delete the current session %q (resume or start another session first)", s.app.Store.ID)
		}
		if err := session.DeleteSession(req.Session); err != nil {
			return nil, false, err
		}
		return deleteResponse{Deleted: true, Session: req.Session}, false, nil
	case "set_tool_mode":
		if err := s.app.SetToolMode(agent.ToolMode(req.Mode)); err != nil {
			return nil, false, err
		}
		return toolModeResponse{ToolMode: string(s.app.ToolMode())}, true, nil
	case "quit":
		if err := s.app.Close(); err != nil {
			return nil, false, err
		}
		return okResponse{OK: true}, false, nil
	case "stop_job":
		if req.JobID == "" {
			return nil, false, fmt.Errorf(`stop_job needs {"job_id": id}`)
		}
		res, err := s.runner.StopJob(ctx, req.JobID)
		if err != nil {
			return nil, true, err
		}
		return stopJobResponse{JobID: req.JobID, Text: res.Text, ExitCode: res.ExitCode, OutputFile: res.OutputFile}, true, nil
	case "export":
		written, err := s.runner.ExportMarkdown(req.Path)
		if err != nil {
			return nil, false, err
		}
		return exportResponse{Exported: true, Path: written}, false, nil
	case "command":
		out, err := s.runner.RunCommand(ctx, req.Name, req.Message)
		if err != nil {
			return nil, false, err
		}
		return commandResponse{OK: true, Output: out}, true, nil
	default:
		return nil, false, fmt.Errorf("unknown control request %q", req.Type)
	}
}

type trashEntryRow struct {
	ID        string `json:"id"`
	SessionID string `json:"session_id"`
	DeletedAt string `json:"deleted_at"`
	Artifacts int    `json:"artifacts"`
	Bytes     int64  `json:"bytes"`
	Corrupt   bool   `json:"corrupt,omitempty"`
}

type trashListResponse struct {
	Entries []trashEntryRow `json:"entries"`
}

type trashActionResponse struct {
	Restored      string `json:"restored,omitempty"`
	Purged        string `json:"purged,omitempty"`
	PurgedExpired int    `json:"purged_expired,omitempty"`
}
