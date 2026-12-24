package tools

import (
	"os"
	"runtime"
	"strings"
)

var defaultBashEnv = []string{
	"PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TERM",
	"TMPDIR", "TMP", "TEMP", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT",
	"USERPROFILE", "APPDATA", "LOCALAPPDATA", "PROGRAMFILES",
}

// nonInteractiveBashDefaults prevents common CLI tools (git, pagers, apt) from
// blocking indefinitely waiting for interactive TTY input when using the default
// bash environment. Existing values inherited from the parent are preserved.
var nonInteractiveBashDefaults = [][2]string{
	{"PAGER", "cat"},
	{"GIT_PAGER", "cat"},
	{"GIT_TERMINAL_PROMPT", "0"},
	{"DEBIAN_FRONTEND", "noninteractive"},
}

func bashEnvironment(allow []string) []string {
	useDefaults := allow == nil
	if useDefaults {
		allow = defaultBashEnv
	}
	normalize := func(name string) string {
		if runtime.GOOS == "windows" {
			return strings.ToUpper(name)
		}
		return name
	}
	names := make(map[string]bool, len(allow))
	for _, name := range allow {
		names[normalize(name)] = true
	}
	// A non-nil empty slice is essential: nil would inherit the whole parent.
	result := make([]string, 0, len(allow)+len(nonInteractiveBashDefaults))
	seen := make(map[string]bool, len(allow))
	for _, entry := range os.Environ() {
		name, _, ok := strings.Cut(entry, "=")
		if ok && names[normalize(name)] {
			result = append(result, entry)
			seen[normalize(name)] = true
		}
	}
	if useDefaults {
		for _, kv := range nonInteractiveBashDefaults {
			if !seen[normalize(kv[0])] {
				result = append(result, kv[0]+"="+kv[1])
			}
		}
	}
	return result
}
