package agent

import (
	"sync"
	"testing"
)

func TestSessionEffortConcurrentLazyInitRace(t *testing.T) {
	t.Parallel()
	// Never call SetupContext here: each Config starts with sessionEffort == nil
	// so concurrent writers/readers exercise the lazy allocation path directly.
	for round := 0; round < 30; round++ {
		cfg := &Config{}
		var wg sync.WaitGroup
		start := make(chan struct{})
		for g := 0; g < 8; g++ {
			wg.Add(1)
			go func(g int) {
				defer wg.Done()
				<-start
				levels := []string{"high", "low", "", "medium"}
				for i := 0; i < 150; i++ {
					cfg.SetSessionEffort(levels[(g+i)%len(levels)])
					switch got := cfg.SessionEffort(); got {
					case "", "low", "medium", "high":
					default:
						t.Errorf("unexpected session effort %q", got)
						return
					}
				}
			}(g)
		}
		close(start)
		wg.Wait()
	}

	cfg := &Config{}
	cfg.SetSessionEffort("high")
	if got := cfg.SessionEffort(); got != "high" {
		t.Fatalf("SessionEffort() = %q, want high", got)
	}
	cfg.SetSessionEffort("")
	if got := cfg.SessionEffort(); got != "" {
		t.Fatalf("SessionEffort() after clear = %q, want empty", got)
	}
}
