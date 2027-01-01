package app

import (
	"flag"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"time"

	"nook/internal/agent"
	"nook/internal/approvalmode"
	"nook/internal/config"
)

const maxDurationSeconds = int64(math.MaxInt64 / int64(time.Second))

// StringList is a repeatable flag.Value collecting string arguments.
type StringList []string

func (s *StringList) String() string { return strings.Join(*s, ",") }
func (s *StringList) Set(v string) error {
	*s = append(*s, v)
	return nil
}

// CommonFlags registers and holds the CLI flags for harness.
type CommonFlags struct {
	Root           *string
	WorkspaceTrust *string
	Mode           *string
	Model          *string
	API            *string
	Provider       *string
	Config         *string
	MaxSteps       *MaxStepsFlag
	Resume         *string
	RebindSession  *bool
	SessionID      *string
	CtxLimit       *int
	Deny           *bool
	Sandbox        *bool
	Team           *bool
	BashTO         *int
	BgThresh       *int
	BgMaxLifetime  *int
	Images         StringList
	Files          StringList
}

// RegisterCommonFlags binds all flags shared by harness on fs.
func RegisterCommonFlags(fs *flag.FlagSet) *CommonFlags {
	cf := &CommonFlags{
		Root:           fs.String("root", ".", "workspace root"),
		WorkspaceTrust: fs.String("workspace-trust", "", "save workspace trust: trust or untrust (default: saved decision)"),
		Mode:           fs.String("mode", "", approvalmode.Choices+" (default ask-for-approval; legacy: suggest or auto)"),
		Model:          fs.String("model", "", "model id (default OPENAI_MODEL or config defaultModel)"),
		API:            fs.String("api", "", "chat/openai-completions, responses/openai-responses, anthropic/anthropic-messages, or gemini/google-generative-ai (default OPENAI_API_MODE or config)"),
		Provider:       fs.String("provider", "", "provider from the config file (default config defaultProvider)"),
		Config:         fs.String("config", "", "config file (default: ~/.nook/config.json + <root>/.nook.json)"),
		MaxSteps:       RegisterMaxStepsFlag(fs),
		Resume:         fs.String("resume", "", "resume session id"),
		RebindSession:  fs.Bool("rebind-session", false, "explicitly bind resumed or legacy history to this workspace"),
		SessionID:      fs.String("session", "", "session id (default: timestamp)"),
		CtxLimit:       fs.Int("context-limit", 0, "context window in tokens for the compaction trigger (default: env OPENAI_CONTEXT_LIMIT, model contextWindow, config contextLimit, or 128000)"),
		Deny:           fs.Bool("deny-instead-of-prompt", false, "refuse tool calls that need approval (also env OPENAI_DENY_INSTEAD_OF_PROMPT=1)"),
		Sandbox:        fs.Bool("sandbox", false, "run bash calls under bwrap (bubblewrap): the workspace is the only writable directory (also env NOOK_SANDBOX=1 or config sandbox)"),
		Team:           fs.Bool("team", false, "enable opt-in team coordination tools (team_task, team_send, team_mailbox, team_status)"),
		BashTO:         fs.Int("bash-timeout", 0, "default bash timeout in seconds (default 120, or env OPENAI_BASH_TIMEOUT_SECONDS)"),
		BgThresh:       fs.Int("bg-threshold", -1, "seconds a bash call runs before it is backgrounded (-1 = env OPENAI_BG_THRESHOLD_SECONDS or 120s default, 0 = never)"),
		BgMaxLifetime:  fs.Int("bg-max-lifetime", -1, "max lifetime in seconds for background:true jobs without a per-call timeout (-1 = env OPENAI_BACKGROUND_MAX_LIFETIME_SECONDS, config, or 7200s default, 0 = unlimited)"),
	}
	fs.Var(&cf.Images, "image", "attach an image file to the first turn (repeatable; png, jpg, gif, webp; the model must declare image input)")
	fs.Var(&cf.Files, "attach", "attach a UTF-8 text file to the first turn (repeatable)")
	return cf
}

// Params builds an app.Params from the parsed shared flags.
func (cf *CommonFlags) Params() Params {
	return Params{
		Root:                         *cf.Root,
		WorkspaceTrust:               *cf.WorkspaceTrust,
		Mode:                         *cf.Mode,
		Model:                        *cf.Model,
		API:                          *cf.API,
		Provider:                     *cf.Provider,
		ConfigPath:                   *cf.Config,
		MaxSteps:                     cf.MaxSteps.Param(),
		ContextLimit:                 *cf.CtxLimit,
		Resume:                       *cf.Resume,
		RebindSession:                *cf.RebindSession,
		SessionID:                    *cf.SessionID,
		DenyInsteadOfPrompt:          *cf.Deny,
		Sandbox:                      *cf.Sandbox,
		Team:                         *cf.Team,
		BashTimeoutSeconds:           *cf.BashTO,
		BackgroundThresholdSeconds:   *cf.BgThresh,
		BackgroundMaxLifetimeSeconds: BackgroundMaxLifetimeSecondsFromFlag(*cf.BgMaxLifetime),
		Images:                       cf.Images,
		Files:                        cf.Files,
	}
}

type Params struct {
	// WorkspaceTrust records a direct user decision: trust, untrust, or empty
	// to use the saved decision. It never comes from a project config.
	WorkspaceTrust string
	Root           string
	Mode           string // approval mode, separate from the active tool set
	Model          string
	API            string // chat, responses or anthropic
	// MaxSteps bounds model steps per turn: 0 = unset (use config maxSteps
	// or agent.DefaultMaxSteps), >0 = positive cap, <0 = unlimited.
	MaxSteps      int
	ContextLimit  int
	Resume        string
	RebindSession bool // direct startup consent, only valid with Resume
	SessionID     string
	// Provider selects a provider entry from the config file
	// (defaultProvider when empty).
	Provider string
	// ConfigPath names one config file explicitly. Empty means
	// auto-discover: ~/.nook/config.json, then <root>/.nook.json on top of it.
	ConfigPath string
	// DenyInsteadOfPrompt refuses requests that need approval.
	DenyInsteadOfPrompt bool
	// Headless disables interactive approval prompts in -p mode.
	Headless bool
	// Sandbox runs bash calls under bwrap (opt-in): the workspace
	// root is the only writable directory.
	Sandbox bool
	// Team enables opt-in team coordination tools at startup (-team flag).
	Team bool
	// BashTimeoutSeconds overrides the default 120s bash timeout
	// (0 = default, or OPENAI_BASH_TIMEOUT_SECONDS).
	BashTimeoutSeconds int
	// BackgroundThresholdSeconds is how long a bash call runs before
	// the loop backgrounds it: -1 = unset, 0 = never background, >0 = seconds.
	BackgroundThresholdSeconds int
	// BackgroundMaxLifetimeSeconds caps background:true jobs when no per-call
	// timeout is given: 0 = unset, >0 = seconds, <0 = unlimited.
	BackgroundMaxLifetimeSeconds int
	// DisableBackground turns backgrounding off entirely (-p print mode).
	DisableBackground bool
	// Images are image files attached to the first turn (-image flag).
	Images []string
	// Files are UTF-8 text files attached to the first turn (-attach flag).
	Files []string
}

// BackgroundMaxLifetimeSecondsFromFlag converts the CLI -bg-max-lifetime flag
// (-1 = unset, 0 = unlimited, >0 = seconds) into Params.BackgroundMaxLifetimeSeconds.
func BackgroundMaxLifetimeSecondsFromFlag(flagVal int) int {
	if flagVal == 0 {
		return -1
	}
	if flagVal > 0 {
		return flagVal
	}
	return 0
}

// MaxStepsFlag implements flag.Value for -max-steps without advertising a
// rejected sentinel default in -h output.
type MaxStepsFlag struct {
	value int
	set   bool
}

// RegisterMaxStepsFlag registers -max-steps on fs using the shared help text and
// validation rules for omitted, zero, and negative step settings.
func RegisterMaxStepsFlag(fs *flag.FlagSet) *MaxStepsFlag {
	f := &MaxStepsFlag{}
	fs.Var(f, "max-steps", "max agent steps per turn (omit to use config maxSteps or default 50, 0 = unlimited, octal 050 = 40, hex 0x10 = 16)")
	return f
}

func (f *MaxStepsFlag) String() string {
	if f == nil || !f.set {
		return ""
	}
	return strconv.Itoa(f.value)
}

func (f *MaxStepsFlag) Set(s string) error {
	v, err := strconv.ParseInt(s, 0, strconv.IntSize)
	if err != nil {
		return err
	}
	if v < 0 {
		return fmt.Errorf("must be >= 0 (0 = unlimited)")
	}
	f.value = int(v)
	f.set = true
	return nil
}

// Param converts the flag state into Params.MaxSteps: 0 when omitted, -1 when 0
// (unlimited), or the positive step limit.
func (f *MaxStepsFlag) Param() int {
	if f == nil || !f.set {
		return 0
	}
	if f.value == 0 {
		return -1
	}
	return f.value
}

func resolveMaxSteps(param int, cfgVal *int) int {
	if param > 0 {
		return param
	}
	if param < 0 {
		return -1
	}
	if cfgVal != nil {
		if *cfgVal == 0 {
			return -1
		}
		if *cfgVal > 0 {
			return *cfgVal
		}
	}
	return agent.DefaultMaxSteps
}

func resolveMaxLLMAttempts(cfgVal *int) int {
	if cfgVal == nil || *cfgVal <= 0 {
		return 0
	}
	return *cfgVal
}

func resolveMaxFailedFixAttempts(cfgVal *int) int {
	if cfgVal == nil {
		return 0
	}
	return *cfgVal
}

func resolveSubtaskMaxSteps(cfgVal *config.SubtaskMaxSteps) agent.SubtaskSteps {
	if cfgVal == nil {
		return agent.SubtaskSteps{}
	}
	val := func(p *int) int {
		if p == nil {
			return 0
		}
		return *p
	}
	return agent.SubtaskSteps{Explore: val(cfgVal.Explore), Reviewer: val(cfgVal.Reviewer), Coder: val(cfgVal.Coder)}
}

func resolveSubtaskTimeout(cfgVal *int) time.Duration {
	if cfgVal == nil || *cfgVal <= 0 {
		return 0
	}
	return time.Duration(*cfgVal) * time.Second
}

func resolveMaxBackgroundSubtasks(cfgVal *int) int {
	if cfgVal == nil || *cfgVal <= 0 {
		return 0
	}
	return *cfgVal
}

func parseEnvInt(envName string) (int, bool) {
	v := strings.TrimSpace(os.Getenv(envName))
	if v == "" {
		return 0, false
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return 0, false
	}
	return n, true
}

func parsePositiveEnvInt(envName string) (int, bool) {
	n, ok := parseEnvInt(envName)
	if !ok || n <= 0 {
		return 0, false
	}
	return n, true
}

func resolveSecondsSetting(flagVal int, flagZeroDisables bool, envName string, cfgVal *int, defaultVal, disableVal time.Duration) time.Duration {
	parseNonNeg := func(secs int) (time.Duration, bool) {
		if secs == 0 {
			return disableVal, true
		}
		if secs > 0 && int64(secs) <= maxDurationSeconds {
			return time.Duration(secs) * time.Second, true
		}
		return 0, false
	}
	if flagZeroDisables {
		if d, ok := parseNonNeg(flagVal); ok {
			return d
		}
	} else {
		if flagVal < 0 {
			return disableVal
		}
		if flagVal > 0 && int64(flagVal) <= maxDurationSeconds {
			return time.Duration(flagVal) * time.Second
		}
	}
	if secs, ok := parseEnvInt(envName); ok {
		if d, ok := parseNonNeg(secs); ok {
			return d
		}
	}
	if cfgVal != nil {
		if d, ok := parseNonNeg(*cfgVal); ok {
			return d
		}
	}
	return defaultVal
}

// resolveBoolSetting enforces strict precedence: flag > env > file > default(false).
// Explicit env "0"/"false" overrides config file true.
func resolveBoolSetting(flagVal bool, envKey string, cfgVal *bool) bool {
	if flagVal {
		return true
	}
	if v, ok := os.LookupEnv(envKey); ok {
		switch strings.ToLower(strings.TrimSpace(v)) {
		case "1", "true":
			return true
		case "0", "false":
			return false
		}
	}
	if cfgVal != nil {
		return *cfgVal
	}
	return false
}

func resolvePromptCacheConfig(mdl config.Model, cfg *config.File) (retention string, disable bool) {
	retention = mdl.PromptCacheRetention
	if strings.TrimSpace(retention) == "" && cfg != nil {
		retention = cfg.PromptCacheRetention
	}
	if norm, err := config.NormalizePromptCacheRetention(retention); err == nil {
		retention = norm
	}
	if mdl.DisablePromptCache != nil {
		disable = *mdl.DisablePromptCache
	} else if cfg != nil && cfg.DisablePromptCache != nil {
		disable = *cfg.DisablePromptCache
	}
	return retention, disable
}

func resolveMaxTokens(mdl config.Model, cfg *config.File, contextLimit int) int {
	maxTokens := 0
	if v, ok := parsePositiveEnvInt("ANTHROPIC_MAX_TOKENS"); ok {
		maxTokens = v
	} else if mdl.MaxTokens != nil && *mdl.MaxTokens > 0 {
		maxTokens = *mdl.MaxTokens
	} else if cfg != nil && cfg.AnthropicMaxTokens != nil && *cfg.AnthropicMaxTokens > 0 {
		maxTokens = *cfg.AnthropicMaxTokens
	}
	if maxTokens <= 0 {
		maxTokens = config.DefaultMaxTokens
	}
	return agent.ClampOutputLimit(maxTokens, contextLimit)
}

func resolveContextLimit(flagLimit int, mdl config.Model, cfg *config.File) int {
	if flagLimit > 0 {
		return flagLimit
	}
	if v, ok := parsePositiveEnvInt("OPENAI_CONTEXT_LIMIT"); ok {
		return v
	}
	if mdl.ContextWindow != nil && *mdl.ContextWindow > 0 {
		return *mdl.ContextWindow
	}
	if cfg != nil && cfg.ContextLimit != nil && *cfg.ContextLimit > 0 {
		return *cfg.ContextLimit
	}
	return config.DefaultContextWindow
}

// clientTimeouts resolves a model's timeout settings into llm.Client durations:
// nil means "use the client's defaults" (total 600s, idle 60s).
func clientTimeouts(mdl config.Model) (timeout, idle time.Duration) {
	if mdl.TimeoutSeconds != nil {
		timeout = time.Duration(*mdl.TimeoutSeconds) * time.Second
	}
	if mdl.IdleTimeoutSeconds != nil {
		idle = time.Duration(*mdl.IdleTimeoutSeconds) * time.Second
	}
	return timeout, idle
}
