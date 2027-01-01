package app

import (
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
