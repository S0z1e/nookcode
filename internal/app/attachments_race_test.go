package app

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"nook/internal/llm"
	"nook/internal/session"
)

func setupPendingDocRaceApp(t *testing.T, sessionID string, openStore bool) (*App, *session.Store, string) {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USERPROFILE", t.TempDir())
	root := t.TempDir()
	store, err := session.Open(sessionID, session.OpenOptions{Workspace: root})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	if !openStore {
		if err := store.Close(); err != nil {
			t.Fatal(err)
		}
	}
	a := &App{Root: root, Store: store}
	return a, store, root
}

func TestPendingDocumentsConcurrentRunOnceReadAndAttach(t *testing.T) {
	a, _, root := setupPendingDocRaceApp(t, "race-runonce-read", false)
	txtPath := filepath.Join(root, "note.txt")
	if err := os.WriteFile(txtPath, []byte("small document body"), 0o600); err != nil {
		t.Fatal(err)
	}
	r := &Runner{App: a, Print: func(string, ...any) {}}

	// With a closed store, runOnce reads PendingDocuments to build userMsg and then
	// fails Store.Append(userMsg) before clearing queues. Pre-seeding confirms that
	// failed sends keep the queue intact (verified below after goroutines join).
	if _, err := a.AttachDocument(txtPath); err != nil {
		t.Fatal(err)
	}

	var wg sync.WaitGroup
	const iterations = 200
	wg.Add(3)
	go func() {
		defer wg.Done()
		for i := 0; i < iterations; i++ {
			r.runOnce(context.Background(), "task")
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < iterations; i++ {
			_, _ = a.AttachDocument(txtPath)
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < iterations; i++ {
			_ = a.PendingDocumentsInfo()
		}
	}()
	wg.Wait()

	if got := len(a.PendingDocumentsInfo()); got == 0 {
		t.Fatalf("pending documents cleared after failed Store.Append: got %d, want >0", got)
	}
	if r.LastErr == nil {
		t.Fatalf("expected runOnce store error on closed store")
	}
}

func TestPendingDocumentsConcurrentRunOnceClearAndInfo(t *testing.T) {
	a, _, root := setupPendingDocRaceApp(t, "race-runonce-clear", true)
	txtPath := filepath.Join(root, "note.txt")
	if err := os.WriteFile(txtPath, []byte("small document body"), 0o600); err != nil {
		t.Fatal(err)
	}
	// Force Store.Append(turnContext) to fail AFTER userMsg is persisted and queues
	// are cleared, stopping runOnce before RunTask without running an LLM call.
	a.pendingReminder = strings.Repeat("r", 4<<20)
	r := &Runner{App: a, Print: func(string, ...any) {}}
	if _, err := a.AttachDocument(txtPath); err != nil {
		t.Fatal(err)
	}

	var wg sync.WaitGroup
	const iterations = 100
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < iterations; i++ {
			a.History = nil
			r.runOnce(context.Background(), "task")
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < iterations; i++ {
			_ = a.PendingDocumentsInfo()
		}
	}()
	wg.Wait()

	if r.LastErr == nil || !strings.Contains(r.LastErr.Error(), "save turn context") {
		t.Fatalf("expected runOnce to exercise queue clear and fail on turn context append, LastErr = %v", r.LastErr)
	}
}

func TestPendingDocumentsConcurrentActivateSessionClear(t *testing.T) {
	a, store, _ := setupPendingDocRaceApp(t, "race-activate-clear", true)
	a.PendingDocuments = []llm.DocumentAttachment{{Path: "seed.txt", MediaType: "text/plain", Size: 4, Kind: "text", Text: "seed"}}
	var wg sync.WaitGroup
	const iterations = 400
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < iterations; i++ {
			// Pass old == store and Cfg == nil so session teardown paths stay inert;
			// activateSession resets queues directly.
			a.activateSession(store, store, nil, "", false)
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < iterations; i++ {
			_ = a.PendingDocumentsInfo()
		}
	}()
	wg.Wait()
}

func TestAttachDocumentConcurrentAttachAndInfo(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "note.txt")
	if err := os.WriteFile(path, []byte("concurrent document"), 0o600); err != nil {
		t.Fatal(err)
	}
	a := &App{Root: root}
	const attempts = 32
	results := make(chan error, attempts)
	var wg sync.WaitGroup
	for i := 0; i < attempts; i++ {
		wg.Add(2)
		go func() {
			defer wg.Done()
			_, err := a.AttachDocument(path)
			results <- err
		}()
		go func() {
			defer wg.Done()
			_ = a.PendingDocumentsInfo()
		}()
	}
	wg.Wait()
	close(results)
	succeeded := 0
	for err := range results {
		if err == nil {
			succeeded++
		} else if !strings.Contains(err.Error(), "at most 8 documents") {
			t.Fatalf("concurrent attach error = %v", err)
		}
	}
	if succeeded != llm.MaxDocumentsPerMessage || len(a.PendingDocumentsInfo()) != llm.MaxDocumentsPerMessage {
		t.Fatalf("concurrent attach succeeded=%d pending=%d, want %d", succeeded, len(a.PendingDocumentsInfo()), llm.MaxDocumentsPerMessage)
	}
}
