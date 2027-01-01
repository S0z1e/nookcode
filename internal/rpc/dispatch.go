package rpc

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"nook/internal/agent"
	"nook/internal/app"
	"nook/internal/llm"
	"nook/internal/plugins"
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
		if cmd.Name == "/compact" && cmd.Arg != "" {
			s.enqueueTurn(req)
			return
		}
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
	if name, args, ok := app.ParsePluginCommand(req.Message); ok {
		if reg := s.currentPlugins(); reg != nil && reg.HasCommand(name) {
			s.enqueue(Request{ID: req.ID, Type: "command", Name: name, Message: args}, workControl)
			return
		}
	}
	s.enqueueTurn(req)
}

// enqueueTurn queues a request that runs as a turn and ends with agent_settled.
func (s *Server) enqueueTurn(req Request) {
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
	case "set_team_mode":
		ctrl.Mode = cmd.Arg
	case "compact":
		ctrl.Message = cmd.Arg
	case "resume_session":
		ctrl.Session = cmd.Arg
	case "rename_session":
		parts := strings.Fields(cmd.Arg)
		if len(parts) == 2 {
			ctrl.Name, ctrl.New = parts[0], parts[1]
		}
	case "search_sessions":
		ctrl.Query = cmd.Arg
	case "restore_trash", "purge_trash":
		ctrl.TrashID = cmd.Arg
	case "stop_job":
		ctrl.JobID = cmd.Arg
	case "rollback":
		n := 1
		if cmd.Arg != "" {
			n, _ = strconv.Atoi(cmd.Arg)
		}
		ctrl.Count = n
	}
	return ctrl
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
			MaxSteps: st.maxSteps, UndoTurns: undoTurns, effortState: st.effort,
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
			AutoCompactTokens: st.autoCompactTokens, ContextTokens: st.contextTokens,
			ContextTokensEstimated: st.contextTokensEstimated,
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
	case "team_status":
		if s.app == nil || s.app.Cfg == nil {
			s.respond(req, nil, fmt.Errorf("team_status requires an active session"))
			return
		}
		report, err := s.app.Cfg.CheckTeamHealthFor(st.store, 0)
		if err != nil {
			s.respond(req, nil, err)
			return
		}
		s.respond(req, struct {
			TeamMode bool                   `json:"team_mode"`
			Health   agent.TeamHealthReport `json:"health"`
		}{TeamMode: st.teamMode, Health: report}, nil)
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
	case "list_trash":
		list, err := session.ListTrash()
		if err != nil {
			s.respond(req, nil, err)
			return
		}
		rows := make([]trashRow, 0, len(list))
		for _, entry := range list {
			row := trashRow{
				ID:        entry.ID,
				SessionID: entry.SessionID,
				Bytes:     entry.Bytes,
				Corrupt:   entry.Corrupt,
				Error:     entry.Error,
			}
			if !entry.Corrupt && !entry.DeletedAt.IsZero() {
				row.DeletedAt = entry.DeletedAt.Format(time.RFC3339)
				row.ExpiresAt = entry.ExpiresAt.Format(time.RFC3339)
			}
			rows = append(rows, row)
		}
		s.respond(req, struct {
			Entries []trashRow `json:"entries"`
		}{Entries: rows}, nil)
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

func (s *Server) currentPlugins() *plugins.Registry {
	s.mu.Lock()
	reg := s.state.plugins
	s.mu.Unlock()
	return reg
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
	if reg := s.currentPlugins(); reg != nil {
		if names := reg.CommandNames(); len(names) > 0 {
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
	reg := s.currentPlugins()
	if reg == nil {
		return []pluginRow{}
	}
	infos := reg.Infos()
	list := make([]pluginRow, 0, len(infos))
	for _, info := range infos {
		list = append(list, pluginRow{
			Name: info.Name, Version: info.Version,
			Description: info.Description, Scope: info.Scope,
			Tools: info.Tools, Commands: info.Commands, Hooks: info.Hooks,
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

// currentEffort reads the session's reasoning effort on the agent goroutine.
func (s *Server) currentEffort() (e effortState) {
	e.Effort, e.SessionEffort, e.ModelDefaultEffort = s.app.EffortState()
	return e
}

func (s *Server) execControl(ctx context.Context, req Request) (data any, refresh bool, err error) {
	switch req.Type {
	case "prune_artifacts":
		report, err := session.PruneArtifacts(ctx, time.Now())
		return pruneResponse{DeletedBlobs: report.DeletedBlobs, ReclaimedBytes: report.ReclaimedBytes, PurgedTrash: report.PurgedTrash}, false, err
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
		pendingImages := s.app.PendingImagesSnapshot()
		images := make([]imageAttachmentRow, 0, len(pendingImages))
		for _, img := range pendingImages {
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
		pendingFiles := s.app.PendingFilesSnapshot()
		files := make([]textAttachmentRow, 0, len(pendingFiles))
		for _, file := range pendingFiles {
			files = append(files, textAttachmentRow{Path: file.Path, MediaType: "text/plain", Bytes: len(file.Content)})
		}
		return struct {
			Files []textAttachmentRow `json:"files"`
		}{Files: files}, false, nil
	case "attach_document":
		doc, err := s.app.AttachDocument(req.Path)
		if err != nil {
			return nil, false, err
		}
		return documentAttachmentRow{
			Attached: true, Path: doc.Path, Name: filepath.Base(doc.Path), MediaType: doc.MediaType,
			Kind: documentKind(doc.Path), Bytes: doc.Size, Extraction: doc.Kind,
			ExtractedBytes: len(doc.Text), Truncated: doc.Truncated,
		}, false, nil
	case "list_pending_documents":
		infos := s.app.PendingDocumentsInfo()
		documents := make([]documentAttachmentRow, 0, len(infos))
		for _, doc := range infos {
			documents = append(documents, documentAttachmentRow{
				Path: doc.Path, Name: doc.Name, MediaType: doc.MediaType,
				Kind: documentKind(doc.Path), Bytes: doc.Size, Extraction: doc.Extraction,
				ExtractedBytes: doc.ExtractedBytes, Truncated: doc.Truncated,
			})
		}
		return struct {
			Documents []documentAttachmentRow `json:"documents"`
		}{Documents: documents}, false, nil
	case "clear_pending_attachments":
		images, files, documents := s.app.ClearPendingAttachments()
		return struct {
			ClearedImages    int `json:"cleared_images"`
			ClearedFiles     int `json:"cleared_files"`
			ClearedDocuments int `json:"cleared_documents"`
		}{ClearedImages: images, ClearedFiles: files, ClearedDocuments: documents}, false, nil
	case "set_model":
		sw, err := s.app.SwitchModelWithEffort(req.Provider, req.Model, req.Effort)
		if err != nil {
			return nil, false, err
		}
		return setModelResponse{Provider: sw.Provider, Model: sw.Model, API: sw.API, effortState: s.currentEffort(), EffortFallback: sw.EffortFallback}, true, nil
	case "set_effort":
		if req.Effort == nil {
			return nil, false, errors.New(`set_effort needs {"effort": "low"|"medium"|"high"}, or "" for the model default`)
		}
		if err := s.app.SetSessionEffort(*req.Effort); err != nil {
			return nil, false, err
		}
		return s.currentEffort(), true, nil
	case "set_context_window":
		if req.ContextWindow == nil {
			return nil, false, errors.New(`set_context_window needs {"context_window": N} (positive tokens, or 0 to clear the override)`)
		}
		if err := s.app.SetContextLimit(*req.ContextWindow); err != nil {
			return nil, false, err
		}
		maxTokens := 0
		if s.app.Cfg.Client != nil {
			maxTokens = s.app.Cfg.Client.MaxTokens
		}
		contextTokens, estimated := s.app.Cfg.ContextTokens(s.app.History)
		return contextWindowResponse{
			ContextWindow:          s.app.ContextLimit,
			MaxTokens:              maxTokens,
			AutoCompactTokens:      s.app.Cfg.AutoCompactTokens(),
			ContextTokens:          contextTokens,
			ContextTokensEstimated: estimated,
		}, true, nil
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
	case "restore_trash":
		if req.TrashID == "" {
			return nil, false, fmt.Errorf(`restore_trash needs {"trash_id": id}`)
		}
		sid, err := session.RestoreTrash(req.TrashID)
		if err != nil {
			return nil, false, err
		}
		return restoreTrashResponse{Restored: true, ID: req.TrashID, Session: sid}, false, nil
	case "purge_trash":
		if req.TrashID == "" {
			return nil, false, fmt.Errorf(`purge_trash needs {"trash_id": id}`)
		}
		if err := session.PurgeTrash(req.TrashID); err != nil {
			return nil, false, err
		}
		return purgeTrashResponse{Purged: true, ID: req.TrashID}, false, nil
	case "purge_expired_trash":
		n, reclaimed, err := session.PurgeExpiredTrash(time.Now())
		if err != nil {
			return nil, false, err
		}
		return purgeExpiredTrashResponse{Purged: n, ReclaimedBytes: reclaimed}, false, nil
	case "set_tool_mode":
		if err := s.app.SetToolMode(agent.ToolMode(req.Mode)); err != nil {
			return nil, false, err
		}
		return toolModeResponse{ToolMode: string(s.app.ToolMode())}, true, nil
	case "set_team_mode":
		var enabled bool
		switch strings.ToLower(strings.TrimSpace(req.Mode)) {
		case "on", "true", "1", "enable", "enabled":
			enabled = true
		case "off", "false", "0", "disable", "disabled":
			enabled = false
		default:
			return nil, false, fmt.Errorf("set_team_mode requires mode on or off (got %q)", req.Mode)
		}
		s.app.SetTeamMode(enabled)
		return struct {
			TeamMode bool `json:"team_mode"`
		}{TeamMode: s.app.TeamMode()}, true, nil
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
	case "reload_plugins":
		errs := s.app.ReloadPlugins(ctx)
		s.mu.Lock()
		s.state.plugins = s.app.Plugins
		s.mu.Unlock()
		warnings := make([]string, 0, len(errs))
		for _, err := range errs {
			warnings = append(warnings, err.Error())
		}
		return struct {
			Plugins  []pluginRow `json:"plugins"`
			Warnings []string    `json:"warnings,omitempty"`
		}{Plugins: s.pluginsList(), Warnings: warnings}, true, nil
	default:
		return nil, false, fmt.Errorf("unknown control request %q", req.Type)
	}
}

func documentKind(path string) string {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".pdf":
		return "pdf"
	case ".docx":
		return "docx"
	case ".xlsx":
		return "xlsx"
	case ".pptx":
		return "pptx"
	default:
		return "text"
	}
}
