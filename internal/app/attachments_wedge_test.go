package app

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"nook/internal/agent"
	"nook/internal/llm"
	"nook/internal/tools"
)

// Switching to a model whose window cannot hold the pending documents must
// fail before anything changes, instead of wedging every later turn.
func TestSwitchModelRejectsPendingDocumentsOverBudget(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("KEY_A", "key-a")
	t.Setenv("KEY_B", "key-b")
	root := t.TempDir()
	writeSwitchConfig(t, root)
	a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Store.Close()
	a.PendingDocuments = []llm.DocumentAttachment{{
		Path: "big.txt", MediaType: "text/plain", Kind: "text",
		Text: strings.Repeat("x", 30000),
	}}
	if _, _, _, err := a.SwitchModel("", "a2"); err == nil ||
		!strings.Contains(err.Error(), "clear pending attachments") {
		t.Fatalf("SwitchModel with oversized pending document err = %v", err)
	}
	if a.Model.ID != "a1" {
		t.Fatalf("failed switch moved model to %q", a.Model.ID)
	}
	// The escape hatch: clear pending, then the switch succeeds.
	if _, _, documents := a.ClearPendingAttachments(); documents != 1 {
		t.Fatalf("cleared documents = %d, want 1", documents)
	}
	if _, model, _, err := a.SwitchModel("", "a2"); err != nil || model != "a2" {
		t.Fatalf("SwitchModel after clear = %q, %v", model, err)
	}
}

// AttachImage vets the whole pending set: an image queued on top of documents
// that already fill the budget is rejected at attach time, not at turn time.
func TestAttachImageBudgetIncludesPendingDocuments(t *testing.T) {
	root := t.TempDir()
	writeTestPNG(t, root, "pic.png")
	a := &App{
		Root: root,
		Cfg: &agent.Config{
			Exec:         &tools.Executor{Root: root, ImageInput: true},
			ContextLimit: 4000,
		},
		PendingDocuments: []llm.DocumentAttachment{{
			Path: "big.txt", MediaType: "text/plain", Kind: "text",
			Text: strings.Repeat("x", 30000),
		}},
	}
	if _, err := a.AttachImage("pic.png"); err == nil ||
		!strings.Contains(err.Error(), "input budget") {
		t.Fatalf("AttachImage over document-filled budget err = %v", err)
	}
	if len(a.PendingImages) != 0 {
		t.Fatalf("rejected image was queued: %d pending", len(a.PendingImages))
	}
	a.ClearPendingAttachments()
	if _, err := a.AttachImage("pic.png"); err != nil {
		t.Fatalf("AttachImage after clear: %v", err)
	}
}

func TestClearPendingAttachmentsCounts(t *testing.T) {
	a := &App{
		PendingImages:    []llm.Image{{Path: "a.png"}},
		PendingFiles:     []llm.TextAttachment{{Path: "a.txt"}, {Path: "b.txt"}},
		PendingDocuments: []llm.DocumentAttachment{{Path: "a.pdf"}},
	}
	images, files, documents := a.ClearPendingAttachments()
	if images != 1 || files != 2 || documents != 1 {
		t.Fatalf("cleared = %d/%d/%d, want 1/2/1", images, files, documents)
	}
	if len(a.PendingImages)+len(a.PendingFiles)+len(a.PendingDocuments) != 0 {
		t.Fatal("pending queues not empty after clear")
	}
}

// The switch precheck must use the target model's output reservation, not
// the current client's. Same context window both ways: switching to a
// larger-output model shrinks the input budget (must reject a document
// that only fit under the old reservation), and switching to a
// smaller-output model grows it (must not falsely reject).
func TestSwitchModelPrecheckUsesTargetOutputLimit(t *testing.T) {
	setup := func(t *testing.T, currentMax, targetMax int) *App {
		t.Helper()
		t.Setenv("HOME", t.TempDir())
		t.Setenv("KEY_A", "key-a")
		root := t.TempDir()
		cfg := `{
			"defaultProvider": "prov-a", "defaultModel": "a1",
			"providers": {"prov-a": {
				"baseUrl": "http://127.0.0.1:11/v1", "api": "chat", "apiKey": "$KEY_A",
				"models": [
					{"id": "a1", "contextWindow": 100000, "maxTokens": ` + strconv.Itoa(currentMax) + `, "input": ["text"]},
					{"id": "a2", "contextWindow": 100000, "maxTokens": ` + strconv.Itoa(targetMax) + `, "input": ["text"]}
				]
			}}
		}`
		if err := os.WriteFile(filepath.Join(root, ".nook.json"), []byte(cfg), 0o644); err != nil {
			t.Fatal(err)
		}
		a, err := Setup(Params{WorkspaceTrust: "trust", Root: root, MaxSteps: 5})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { a.Store.Close() })
		// ~15k estimated tokens: fits a 100k window with a small output
		// reservation, exceeds the 10k input budget left by a 90k one.
		a.PendingDocuments = []llm.DocumentAttachment{{
			Path: "big.txt", MediaType: "text/plain", Kind: "text",
			Text: strings.Repeat("x", 45000),
		}}
		return a
	}

	t.Run("larger output target rejects", func(t *testing.T) {
		a := setup(t, 100, 90000)
		if _, _, _, err := a.SwitchModel("", "a2"); err == nil ||
			!strings.Contains(err.Error(), "clear pending attachments") {
			t.Fatalf("switch to larger-output model err = %v, want budget rejection", err)
		}
		if a.Model.ID != "a1" {
			t.Fatalf("failed switch moved model to %q", a.Model.ID)
		}
	})

	t.Run("smaller output target allows", func(t *testing.T) {
		a := setup(t, 90000, 100)
		if _, model, _, err := a.SwitchModel("", "a2"); err != nil || model != "a2" {
			t.Fatalf("switch to smaller-output model = %q, %v, want success", model, err)
		}
	})
}
