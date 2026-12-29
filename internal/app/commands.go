package app

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"nook/internal/approvalmode"
	"nook/internal/fileguard"
	"nook/internal/session"
)

type SlashCommandKind int

const (
	SlashReadOnly  SlashCommandKind = iota // safe to execute immediately without queuing behind a turn
	SlashControl                           // mutates session/state; runs serialized on agent/REPL thread
	SlashImmediate                         // immediate control (e.g., /permissions <mode> -> set_approval_mode)
)

// SlashCommandSpec declares one built-in slash command (single source of truth for
// help text generation, REPL dispatch, and RPC prompt->command routing).
type SlashCommandSpec struct {
	Name        string   // primary command including "/", e.g. "/model"
	Aliases     []string // e.g. ["/exit"] for "/quit", ["/todos"] for "/todo"
	Usage       string   // help column, e.g. "/model [prov/model]"
	Description string   // help description
	Subcommands []string // e.g. ["search"] for "/sessions", ["stop", "kill"] for "/jobs"
	TakesArg    bool     // true if an argument (optional or required) is accepted
	RPCType     string   // default RPC request type when parsed (may vary by arg presence)
	Kind        SlashCommandKind
}

// SlashCommand is the parsed representation of a built-in slash command line.
type SlashCommand struct {
	Name       string // canonical primary command name, e.g. "/model", "/sessions", "/skill"
	Subcommand string // e.g. "search", "stop" (normalized from "kill"), or ""
	Arg        string // trimmed argument (or skill name for /skill:<name>)
	RPCType    string // canonical RPC request type
	Kind       SlashCommandKind
	UsageErr   string // non-empty if the command matched syntactically but is missing/has invalid arg
}

var builtinSlashCommands = []SlashCommandSpec{
	{Name: "/help", Usage: "/help", Description: "Show this help message", RPCType: "help", Kind: SlashReadOnly},
	{Name: "/status", Usage: "/status", Description: "Show session, model, trust, sandbox, undo, and todo status", RPCType: "status", Kind: SlashReadOnly},
	{Name: "/model", Usage: "/model [prov/model]", Description: "List models or switch the active model", TakesArg: true, RPCType: "list_models", Kind: SlashReadOnly},
	{Name: "/permissions", Usage: "/permissions [mode]", Description: "Show or change approval mode", TakesArg: true, RPCType: "get_state", Kind: SlashReadOnly},
	{Name: "/attach", Usage: "/attach [path]", Description: "Attach a UTF-8 text file (or list pending attachments)", TakesArg: true, RPCType: "list_pending_files", Kind: SlashControl},
	{Name: "/image", Usage: "/image <path>", Description: "Attach an image to the next turn", TakesArg: true, RPCType: "list_pending_images", Kind: SlashControl},
	{Name: "/video", Usage: "/video <path>", Description: "Attach a video to the next turn", TakesArg: true, RPCType: "list_pending_videos", Kind: SlashControl},
	{Name: "/sessions", Usage: "/sessions [search <q>]", Description: "List saved sessions or search transcripts by keyword", Subcommands: []string{"search"}, TakesArg: true, RPCType: "list_sessions", Kind: SlashReadOnly},
	{Name: "/resume", Usage: "/resume <id>", Description: "Switch to an existing session", TakesArg: true, RPCType: "resume_session", Kind: SlashControl},
	{Name: "/rename", Usage: "/rename <old> <new>", Description: "Rename a session", TakesArg: true, RPCType: "rename_session", Kind: SlashControl},
	{Name: "/trash", Usage: "/trash [list|restore <id>|purge <id>|purge-expired]", Description: "List, restore, or purge deleted sessions in trash", Subcommands: []string{"list", "restore", "purge", "purge-expired"}, TakesArg: true, RPCType: "list_trash", Kind: SlashReadOnly},
	{Name: "/skill", Usage: "/skill:<name>", Description: "Load a discovered skill into the session", TakesArg: true, RPCType: "skill", Kind: SlashControl},
	{Name: "/plugins", Usage: "/plugins", Description: "List loaded JS plugins", RPCType: "list_plugins", Kind: SlashReadOnly},
	{Name: "/todo", Aliases: []string{"/todos"}, Usage: "/todo", Description: "Show the current session's task checklist", RPCType: "todos", Kind: SlashReadOnly},
	{Name: "/team", Usage: "/team [on|off|status]", Description: "Toggle opt-in team mode or inspect team health", Subcommands: []string{"on", "off", "status"}, TakesArg: true, RPCType: "team_status", Kind: SlashReadOnly},
	{Name: "/jobs", Usage: "/jobs [stop <id>]", Description: "List or stop background bash jobs", Subcommands: []string{"stop", "kill"}, TakesArg: true, RPCType: "jobs", Kind: SlashReadOnly},
	{Name: "/usage", Usage: "/usage", Description: "Show session and current-run token totals", RPCType: "usage", Kind: SlashReadOnly},
	{Name: "/undo", Usage: "/undo", Description: "Revert file edits made during the last turn", RPCType: "undo", Kind: SlashControl},
	{Name: "/rollback", Usage: "/rollback [N]", Description: "Drop the last N turns (default 1) with backup", TakesArg: true, RPCType: "rollback", Kind: SlashControl},
	{Name: "/export", Usage: "/export [path]", Description: "Export current session transcript to Markdown", TakesArg: true, RPCType: "export", Kind: SlashControl},
	{Name: "/compact", Usage: "/compact", Description: "Summarize conversation context into a checkpoint", RPCType: "compact", Kind: SlashControl},
	{Name: "/clear", Usage: "/clear", Description: "Drop conversation context from the prompt", RPCType: "clear", Kind: SlashControl},
	{Name: "/prune-artifacts", Usage: "/prune-artifacts", Description: "Remove unreferenced image blobs older than 7 days", RPCType: "prune_artifacts", Kind: SlashControl},
	{Name: "/quit", Aliases: []string{"/exit"}, Usage: "/quit, /exit", Description: "Close session jobs and exit", RPCType: "quit", Kind: SlashControl},
}

// BuiltinSlashCommands returns the ordered declarative table of all built-in slash commands.
func BuiltinSlashCommands() []SlashCommandSpec {
	out := make([]SlashCommandSpec, len(builtinSlashCommands))
	for i, s := range builtinSlashCommands {
		s.Aliases = slices.Clone(s.Aliases)
		s.Subcommands = slices.Clone(s.Subcommands)
		out[i] = s
	}
	return out
}

// ParseSlashCommand parses a trimmed REPL/RPC input line against the built-in command table.
// Returns (cmd, true) when the line matches a built-in slash command (even if UsageErr != "");
// returns (SlashCommand{}, false) when the line is not a built-in command.
func ParseSlashCommand(line string) (SlashCommand, bool) {
	line = strings.TrimSpace(line)
	if !strings.HasPrefix(line, "/") {
		return SlashCommand{}, false
	}
	if name, ok := strings.CutPrefix(line, "/skill:"); ok {
		return SlashCommand{Name: "/skill", Arg: name, RPCType: "skill", Kind: SlashControl}, true
	}
	rawCmd, rawArg, _ := strings.Cut(line, " ")
	arg := strings.TrimSpace(rawArg)
	switch rawCmd {
	case "/help":
		if arg != "" {
			return SlashCommand{}, false
		}
		return SlashCommand{Name: "/help", RPCType: "help", Kind: SlashReadOnly}, true
	case "/status":
		if arg != "" {
			return SlashCommand{}, false
		}
		return SlashCommand{Name: "/status", RPCType: "status", Kind: SlashReadOnly}, true
	case "/model":
		if arg == "" {
			return SlashCommand{Name: "/model", RPCType: "list_models", Kind: SlashReadOnly}, true
		}
		return SlashCommand{Name: "/model", Arg: arg, RPCType: "set_model", Kind: SlashControl}, true
	case "/permissions":
		if arg == "" {
			return SlashCommand{Name: "/permissions", RPCType: "get_state", Kind: SlashReadOnly}, true
		}
		return SlashCommand{Name: "/permissions", Arg: arg, RPCType: "set_approval_mode", Kind: SlashImmediate}, true
	case "/team":
		switch strings.ToLower(arg) {
		case "", "status":
			return SlashCommand{Name: "/team", Subcommand: "status", RPCType: "team_status", Kind: SlashReadOnly}, true
		case "on", "off":
			return SlashCommand{Name: "/team", Subcommand: strings.ToLower(arg), Arg: strings.ToLower(arg), RPCType: "set_team_mode", Kind: SlashControl}, true
		default:
			return SlashCommand{Name: "/team", RPCType: "team_status", Kind: SlashReadOnly, UsageErr: "Usage: /team [on|off|status]"}, true
		}
	case "/attach":
		if arg == "" {
			return SlashCommand{Name: "/attach", RPCType: "list_pending_files", Kind: SlashControl}, true
		}
		return SlashCommand{Name: "/attach", Arg: arg, RPCType: "attach_file", Kind: SlashControl}, true
	case "/image":
		if arg == "" {
			return SlashCommand{Name: "/image", RPCType: "list_pending_images", Kind: SlashControl}, true
		}
		return SlashCommand{Name: "/image", Arg: arg, RPCType: "attach_image", Kind: SlashControl}, true
	case "/video":
		if arg == "" {
			return SlashCommand{Name: "/video", RPCType: "list_pending_videos", Kind: SlashControl}, true
		}
		return SlashCommand{Name: "/video", Arg: arg, RPCType: "attach_video", Kind: SlashControl}, true
	case "/sessions":
		if arg == "" {
			return SlashCommand{Name: "/sessions", RPCType: "list_sessions", Kind: SlashReadOnly}, true
		}
		if arg == "search" {
			return SlashCommand{Name: "/sessions", Subcommand: "search", RPCType: "search_sessions", Kind: SlashReadOnly, UsageErr: "Usage: /sessions search <query>"}, true
		}
		if q, ok := strings.CutPrefix(arg, "search "); ok {
			q = strings.TrimSpace(q)
			if q == "" {
				return SlashCommand{Name: "/sessions", Subcommand: "search", RPCType: "search_sessions", Kind: SlashReadOnly, UsageErr: "Usage: /sessions search <query>"}, true
			}
			return SlashCommand{Name: "/sessions", Subcommand: "search", Arg: q, RPCType: "search_sessions", Kind: SlashReadOnly}, true
		}
		return SlashCommand{}, false
	case "/resume":
		if arg == "" {
			return SlashCommand{Name: "/resume", RPCType: "resume_session", Kind: SlashControl, UsageErr: "Usage: /resume <id> (see /sessions)."}, true
		}
		return SlashCommand{Name: "/resume", Arg: arg, RPCType: "resume_session", Kind: SlashControl}, true
	case "/rename":
		if len(strings.Fields(arg)) != 2 {
			return SlashCommand{Name: "/rename", Arg: arg, RPCType: "rename_session", Kind: SlashControl, UsageErr: "Usage: /rename <old> <new>."}, true
		}
		return SlashCommand{Name: "/rename", Arg: arg, RPCType: "rename_session", Kind: SlashControl}, true
	case "/trash":
		if arg == "" {
			return SlashCommand{Name: "/trash", RPCType: "list_trash", Kind: SlashReadOnly}, true
		}
		fields := strings.Fields(arg)
		switch fields[0] {
		case "list":
			if len(fields) != 1 {
				return SlashCommand{Name: "/trash", Subcommand: "list", RPCType: "list_trash", Kind: SlashReadOnly, UsageErr: "Usage: /trash [list|restore <id>|purge <id>|purge-expired]"}, true
			}
			return SlashCommand{Name: "/trash", Subcommand: "list", RPCType: "list_trash", Kind: SlashReadOnly}, true
		case "restore":
			if len(fields) != 2 {
				return SlashCommand{Name: "/trash", Subcommand: "restore", RPCType: "restore_trash", Kind: SlashControl, UsageErr: "Usage: /trash restore <id>"}, true
			}
			return SlashCommand{Name: "/trash", Subcommand: "restore", Arg: fields[1], RPCType: "restore_trash", Kind: SlashControl}, true
		case "purge":
			if len(fields) != 2 {
				return SlashCommand{Name: "/trash", Subcommand: "purge", RPCType: "purge_trash", Kind: SlashControl, UsageErr: "Usage: /trash purge <id>"}, true
			}
			return SlashCommand{Name: "/trash", Subcommand: "purge", Arg: fields[1], RPCType: "purge_trash", Kind: SlashControl}, true
		case "purge-expired":
			if len(fields) != 1 {
				return SlashCommand{Name: "/trash", Subcommand: "purge-expired", RPCType: "purge_expired_trash", Kind: SlashControl, UsageErr: "Usage: /trash purge-expired"}, true
			}
			return SlashCommand{Name: "/trash", Subcommand: "purge-expired", RPCType: "purge_expired_trash", Kind: SlashControl}, true
		default:
			return SlashCommand{}, false
		}
	case "/plugins":
		if arg != "" {
			return SlashCommand{}, false
		}
		return SlashCommand{Name: "/plugins", RPCType: "list_plugins", Kind: SlashReadOnly}, true
	case "/todo", "/todos":
		if arg != "" {
			return SlashCommand{}, false
		}
		return SlashCommand{Name: "/todo", RPCType: "todos", Kind: SlashReadOnly}, true
	case "/jobs":
		if arg == "" {
			return SlashCommand{Name: "/jobs", RPCType: "jobs", Kind: SlashReadOnly}, true
		}
		if jobArg, ok := ParseJobsStopArg(line); ok {
			cmd := SlashCommand{Name: "/jobs", Subcommand: "stop", Arg: jobArg, RPCType: "stop_job", Kind: SlashControl}
			if jobArg == "" {
				cmd.UsageErr = "Usage: /jobs stop <job-id>"
			}
			return cmd, true
		}
		return SlashCommand{}, false
	case "/usage":
		if arg != "" {
			return SlashCommand{}, false
		}
		return SlashCommand{Name: "/usage", RPCType: "usage", Kind: SlashReadOnly}, true
	case "/undo":
		if arg != "" {
			return SlashCommand{}, false
		}
		return SlashCommand{Name: "/undo", RPCType: "undo", Kind: SlashControl}, true
	case "/rollback":
		if arg != "" {
			v, err := strconv.Atoi(arg)
			if err != nil || v <= 0 {
				return SlashCommand{Name: "/rollback", Arg: arg, RPCType: "rollback", Kind: SlashControl, UsageErr: "Usage: /rollback [N] (drop the last N turns, default 1)."}, true
			}
		}
		return SlashCommand{Name: "/rollback", Arg: arg, RPCType: "rollback", Kind: SlashControl}, true
	case "/export":
		return SlashCommand{Name: "/export", Arg: arg, RPCType: "export", Kind: SlashControl}, true
	case "/compact":
		if arg != "" {
			return SlashCommand{}, false
		}
		return SlashCommand{Name: "/compact", RPCType: "compact", Kind: SlashControl}, true
	case "/clear":
		if arg != "" {
			return SlashCommand{}, false
		}
		return SlashCommand{Name: "/clear", RPCType: "clear", Kind: SlashControl}, true
	case "/prune-artifacts":
		if arg != "" {
			return SlashCommand{}, false
		}
		return SlashCommand{Name: "/prune-artifacts", RPCType: "prune_artifacts", Kind: SlashControl}, true
	case "/quit", "/exit":
		if arg != "" {
			return SlashCommand{}, false
		}
		return SlashCommand{Name: "/quit", RPCType: "quit", Kind: SlashControl}, true
	default:
		return SlashCommand{}, false
	}
}

// ParsePluginCommand splits a "/name" or "/name args" line into command name and args.
func ParsePluginCommand(line string) (name, args string, ok bool) {
	if !strings.HasPrefix(line, "/") {
		return "", "", false
	}
	rest := strings.TrimSpace(strings.TrimPrefix(line, "/"))
	if rest == "" {
		return "", "", false
	}
	name, args, _ = strings.Cut(rest, " ")
	return name, strings.TrimSpace(args), true
}

// ParseJobsStopArg parses interactive "/jobs stop [id]" or "/jobs kill [id]".
func ParseJobsStopArg(line string) (string, bool) {
	fields := strings.Fields(line)
	if len(fields) >= 2 && fields[0] == "/jobs" && (fields[1] == "stop" || fields[1] == "kill") {
		if len(fields) == 2 {
			return "", true
		}
		return strings.Join(fields[2:], " "), true
	}
	return "", false
}

func (r *Runner) handleJobsStop(ctx context.Context, arg string) {
	res, err := r.StopJob(ctx, arg)
	if err != nil {
		r.Print("[error] %v", err)
		if res.Text != "" {
			r.Print("%s", res.Text)
		}
		return
	}
	r.Print("%s", res.Text)
}

func (r *Runner) handleSlashCommand(ctx context.Context, line string) (quit, handled bool) {
	cmd, ok := ParseSlashCommand(line)
	if !ok {
		if name, args, ok := ParsePluginCommand(line); ok && r.App.Plugins != nil && r.App.Plugins.HasCommand(name) {
			if out, err := r.RunCommand(ctx, name, args); err != nil {
				r.Print("[error] %v", err)
			} else {
				r.Print("%s", out)
			}
			return false, true
		}
		return false, false
	}
	if cmd.UsageErr != "" {
		r.Print("%s", cmd.UsageErr)
		return false, true
	}
	switch cmd.Name {
	case "/attach":
		r.handleAttach(cmd.Arg)
	case "/image":
		r.handleImage(cmd.Arg)
	case "/video":
		r.handleVideo(cmd.Arg)
	case "/sessions":
		if cmd.Subcommand == "search" {
			r.printSessionSearch(cmd.Arg)
		} else {
			r.printSessions()
		}
	case "/plugins":
		r.printPlugins()
	case "/resume":
		if n, err := r.ResumeSession(cmd.Arg); err != nil {
			r.Print("[error] %v", err)
		} else {
			r.printResumed(cmd.Arg, n)
		}
	case "/rename":
		args := strings.Fields(cmd.Arg)
		if err := r.App.RenameSession(args[0], args[1]); err != nil {
			r.Print("[error] %v", err)
		} else {
			r.Print("Renamed session %s → %s.", args[0], args[1])
		}
	case "/trash":
		switch cmd.Subcommand {
		case "", "list":
			r.printTrash()
		case "restore":
			if sid, err := session.RestoreTrash(cmd.Arg); err != nil {
				r.Print("[error] %v", err)
			} else {
				r.Print("Restored session %s from trash %s.", sid, cmd.Arg)
			}
		case "purge":
			if err := session.PurgeTrash(cmd.Arg); err != nil {
				r.Print("[error] %v", err)
			} else {
				r.Print("Purged trash entry %s.", cmd.Arg)
			}
		case "purge-expired":
			if n, reclaimed, err := session.PurgeExpiredTrash(time.Now()); err != nil {
				r.Print("[error] %v", err)
			} else {
				r.Print("Purged %d expired trash entry(ies) (%d bytes reclaimed).", n, reclaimed)
			}
		}
	case "/export":
		if written, err := r.ExportMarkdown(cmd.Arg); err != nil {
			r.LastErr = err
			r.Print("[error] %v", err)
		} else {
			sessionID := "transcript"
			if r.App != nil && r.App.Store != nil && r.App.Store.ID != "" {
				sessionID = r.App.Store.ID
			}
			r.Print("Exported session %s to %s.", sessionID, written)
		}
	case "/undo":
		if paths, err := r.App.Undo.UndoLastTurn(); err != nil {
			r.Print("[error] %v", err)
		} else {
			r.Print("Undid last turn (%d file(s) restored):", len(paths))
			for _, p := range paths {
				r.Print("  %s", p)
			}
		}
	case "/rollback":
		n := 1
		if cmd.Arg != "" {
			n, _ = strconv.Atoi(cmd.Arg)
		}
		if dropped, archive, err := r.Rollback(n); err != nil {
			r.Print("[error] %v", err)
		} else {
			r.Print("Rolled back %d turn(s) (%d messages dropped). Pre-rollback transcript saved to %s.", n, dropped, archive)
		}
	case "/model":
		if cmd.Arg == "" {
			r.printModels()
		} else {
			provider, model := SplitModelArg(cmd.Arg)
			if provName, modelID, api, err := r.App.SwitchModel(provider, model); err != nil {
				r.Print("[error] %v", err)
			} else {
				r.Print("Switched to %s/%s (%s). Context window %d tokens; history replays through the new API.", provName, modelID, api, r.App.ContextLimit)
			}
		}
	case "/permissions":
		if cmd.Arg == "" {
			r.Print("Approval mode is %s. Use /permissions with %s.", r.App.Cfg.ApprovalMode(), approvalmode.Choices)
		} else if err := r.App.SetApprovalMode(cmd.Arg); err != nil {
			r.Print("[error] %v", err)
		} else {
			r.Print("Approval mode set to %s.", cmd.Arg)
		}
	case "/team":
		switch cmd.Subcommand {
		case "on":
			r.App.SetTeamMode(true)
			r.Print("Team mode enabled (tools: team_task, team_send, team_mailbox, team_status).")
		case "off":
			r.App.SetTeamMode(false)
			if report, err := r.App.Cfg.CheckTeamHealth(0); err == nil && len(report.PendingWorktrees) > 0 {
				r.Print("Team mode disabled. Warning: %d completed task(s) still have worktrees pending accept/discard: %s", len(report.PendingWorktrees), strings.Join(report.PendingWorktrees, ", "))
			} else {
				r.Print("Team mode disabled.")
			}
		default:
			report, err := r.App.Cfg.CheckTeamHealth(0)
			if err != nil {
				r.Print("[error] %v", err)
			} else {
				r.Print("Team mode: %v | tasks: pending=%d in_progress=%d completed=%d accepted=%d discarded=%d blocked=%d | stalled=%d orphaned=%d unattended=%d pending_worktrees=%d deadlock=%v",
					r.App.TeamMode(), report.Tasks.Pending, report.Tasks.InProgress, report.Tasks.Completed, report.Tasks.Accepted, report.Tasks.Discarded, report.Tasks.Blocked,
					len(report.StalledMembers), len(report.OrphanedMembers), len(report.UnattendedTasks), len(report.PendingWorktrees), report.BlockedDeadlock)
			}
		}
	case "/help":
		r.printHelp()
	case "/status":
		r.printStatus()
	case "/quit":
		if err := r.App.Close(); err != nil {
			r.Print("[error] close session jobs: %v", err)
			return false, true
		}
		return true, true
	case "/usage":
		r.Print("[usage] session: %s\n[usage] current run: %s", r.SessionUsage, r.RunUsage)
	case "/prune-artifacts":
		report, err := session.PruneArtifacts(ctx, time.Now())
		r.Print("[retention] removed %d unreferenced image blobs (%d bytes)", report.DeletedBlobs, report.ReclaimedBytes)
		if err != nil {
			r.LastErr = err
			r.Print("[error] %v", err)
		}
	case "/jobs":
		if cmd.Subcommand == "stop" {
			r.handleJobsStop(ctx, cmd.Arg)
		} else {
			r.printJobs()
		}
	case "/todo":
		if r.App.Cfg != nil && r.App.Cfg.Exec != nil {
			r.Print("%s", r.App.Cfg.Exec.FormatTodos())
		} else {
			r.Print("No todos in this session.")
		}
	case "/clear":
		if r.LastErr = r.ClearHistory(); r.LastErr != nil {
			r.Print("[error] %v", r.LastErr)
		} else {
			r.Print("Context cleared. Cleared messages stay in %s but won't reload on --resume (it starts from the clear point).", r.App.Store.Path)
		}
	case "/compact":
		r.doCompact(ctx)
	case "/skill":
		n, err := r.LoadSkill(cmd.Arg)
		r.LastErr = err
		if err != nil {
			r.Print("[error] %v", err)
		} else {
			r.Print("Loaded skill %s (%d bytes).", cmd.Arg, n)
		}
	}
	return false, true
}

// ExportMarkdown writes the current session transcript to a Markdown file
// inside the workspace root (jailed via fileguard). When relPath is empty,
// it defaults to session-<id>.md in the workspace root.
func (r *Runner) ExportMarkdown(relPath string) (string, error) {
	if r.App == nil || r.App.Root == "" {
		return "", fmt.Errorf("no workspace configured")
	}
	sessionID := "transcript"
	if r.App.Store != nil && r.App.Store.ID != "" {
		sessionID = r.App.Store.ID
	}
	if strings.TrimSpace(relPath) == "" {
		relPath = fmt.Sprintf("session-%s.md", sessionID)
	}
	target, err := fileguard.Prepare(r.App.Root, relPath)
	if err != nil {
		return "", fmt.Errorf("export path %q: %w", relPath, err)
	}
	defer target.Close()
	if err := target.CreateParents(); err != nil {
		return "", fmt.Errorf("export create parents: %w", err)
	}
	if err := target.Check(); err != nil {
		return "", fmt.Errorf("export path %q: %w", relPath, err)
	}
	md := session.FormatMarkdown(sessionID, r.App.History)
	f, err := target.Parent.OpenFile(target.Name, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0644)
	if err != nil {
		return "", fmt.Errorf("export write %q: %w", relPath, err)
	}
	_, werr := f.WriteString(md)
	cerr := f.Close()
	if werr != nil {
		return "", fmt.Errorf("export write %q: %w", relPath, werr)
	}
	if cerr != nil {
		return "", fmt.Errorf("export close %q: %w", relPath, cerr)
	}
	return filepath.Join(r.App.Root, target.Path), nil
}
