package llm

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestChatWireMessageWithImages(t *testing.T) {
	img := Image{Path: "pic.png", MediaType: "image/png", Data: "aGVsbG8=", Width: 2, Height: 2, Bytes: 5}
	m := Message{Role: "user", Content: "what is this?", Images: []Image{img}}
	b, err := json.Marshal(chatRequest{Model: "m", Messages: toChatWireMessages([]Message{m}), Stream: true})
	if err != nil {
		t.Fatal(err)
	}
	var req map[string]any
	if err := json.Unmarshal(b, &req); err != nil {
		t.Fatal(err)
	}
	msgs := req["messages"].([]any)
	content := msgs[0].(map[string]any)["content"].([]any)
	if len(content) != 2 {
		t.Fatalf("content parts = %d, want text + image", len(content))
	}
	if content[0].(map[string]any)["type"] != "text" || content[0].(map[string]any)["text"] != "what is this?" {
		t.Fatalf("text part = %v", content[0])
	}
	imagePart := content[1].(map[string]any)
	if imagePart["type"] != "image_url" {
		t.Fatalf("image part type = %v", imagePart["type"])
	}
	url := imagePart["image_url"].(map[string]any)["url"].(string)
	if url != "data:image/png;base64,aGVsbG8=" {
		t.Fatalf("image url = %q", url)
	}
	// Without images the content stays a plain string, exactly as before.
	plain := toChatWireMessage(Message{Role: "user", Content: "hi"})
	b, _ = json.Marshal(plain)
	if !strings.Contains(string(b), `"content":"hi"`) {
		t.Fatalf("plain message content = %s, want a string", b)
	}
	// Images with no bytes (e.g. a resumed session whose file is
	// gone) are skipped, never sent as empty data URIs.
	empty := toChatWireMessage(Message{Role: "user", Content: "hi", Images: []Image{{Path: "gone.png", MediaType: "image/png"}}})
	b, _ = json.Marshal(empty)
	if strings.Contains(string(b), "image_url") {
		t.Fatalf("empty-data image must be skipped: %s", b)
	}
}

func TestToAnthropicMessagesWithImages(t *testing.T) {
	img := Image{Path: "pic.png", MediaType: "image/png", Data: "aGVsbG8=", Width: 2, Height: 2, Bytes: 5}
	_, msgs := toAnthropicMessages([]Message{{Role: "user", Content: "what is this?", Images: []Image{img}}})
	if len(msgs) != 1 || len(msgs[0].Content) != 2 {
		t.Fatalf("messages = %+v", msgs)
	}
	blk := msgs[0].Content[0]
	if blk.Type != "image" || blk.Source == nil || blk.Source.Type != "base64" || blk.Source.MediaType != "image/png" || blk.Source.Data != "aGVsbG8=" {
		t.Fatalf("image block = %+v", blk)
	}
	if msgs[0].Content[1].Type != "text" || msgs[0].Content[1].Text != "what is this?" {
		t.Fatalf("text block = %+v", msgs[0].Content[1])
	}
}

func TestToResponsesInputWithImages(t *testing.T) {
	img := Image{Path: "pic.png", MediaType: "image/png", Data: "aGVsbG8="}
	_, input := toResponsesInput([]Message{{Role: "user", Content: "what is this?", Images: []Image{img}}})
	if len(input) != 1 {
		t.Fatalf("input = %v", input)
	}
	item := input[0].(responsesInputMessage)
	parts := item.Content
	if len(parts) != 2 {
		t.Fatalf("parts = %v", parts)
	}
	if p0, ok := parts[0].(responsesInputTextPart); !ok || p0.Type != "input_text" {
		t.Fatalf("part 0 = %v", parts[0])
	}
	if p1, ok := parts[1].(responsesInputImagePart); !ok || p1.Type != "input_image" || p1.ImageURL != "data:image/png;base64,aGVsbG8=" {
		t.Fatalf("part 1 = %v", parts[1])
	}
	// Text-only messages keep exactly one input_text part.
	_, input = toResponsesInput([]Message{{Role: "user", Content: "hi"}})
	parts = input[0].(responsesInputMessage).Content
	if len(parts) != 1 || parts[0].(responsesInputTextPart).Text != "hi" {
		t.Fatalf("text-only parts = %v", parts)
	}
}

func TestImageDescribeAndDataURL(t *testing.T) {
	img := Image{Path: "a/b.png", MediaType: "image/png", Data: "xyz", Width: 400, Height: 300, Bytes: 2899}
	if img.Describe() != "a/b.png (400x300, 2899 bytes)" {
		t.Fatalf("describe = %q", img.Describe())
	}
	if img.DataURL() != "data:image/png;base64,xyz" {
		t.Fatalf("data URL = %q", img.DataURL())
	}
	nodims := Image{Path: "w.webp", MediaType: "image/webp", Bytes: 100}
	if nodims.Describe() != "w.webp (100 bytes)" {
		t.Fatalf("describe without dims = %q", nodims.Describe())
	}
	// Data never reaches the session file: it is json:"-".
	b, err := json.Marshal(img)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(b), "xyz") {
		t.Fatalf("session JSON must not carry image bytes: %s", b)
	}
	if !strings.Contains(string(b), `"path":"a/b.png"`) {
		t.Fatalf("session JSON must carry the path: %s", b)
	}
}

func TestUnavailableImagesAreExplicitInEveryWireFormat(t *testing.T) {
	m := Message{Role: "user", Images: []Image{{Path: "lost.png", Digest: strings.Repeat("a", 64), MediaType: "image/png", Unavailable: "saved blob is missing"}}}
	_, responses := toResponsesInput([]Message{m})
	_, anthropic := toAnthropicMessages([]Message{m})
	for _, wire := range []any{toChatWireMessage(m), responses, anthropic} {
		b, err := json.Marshal(wire)
		if err != nil || !strings.Contains(string(b), "Image unavailable") || !strings.Contains(string(b), "lost.png") || strings.Contains(string(b), "base64") {
			t.Fatalf("missing unavailable observation: %s %v", b, err)
		}
	}
}

func TestChatWireMessagesDropEmptyAssistantTurns(t *testing.T) {
	history := []Message{
		{Role: "user", Content: "task"},
		{Role: "assistant", Content: ""},
		{Role: "assistant", Content: "  \n"},
		{Role: "user", Content: "Your previous response was empty."},
		{Role: "assistant", Content: "", ToolCalls: []ToolCall{{ID: "c1", Type: "function", Function: FunctionCall{Name: "read", Arguments: `{"path":"a.go"}`}}}},
		{Role: "tool", ToolCallID: "c1", Content: "ok"},
		{Role: "assistant", Content: "done"},
	}
	wire := toChatWireMessages(history)
	if len(wire) != 4 {
		t.Fatalf("wire messages = %d, want 4 (empty assistant turns dropped, user turns merged): %+v", len(wire), wire)
	}
	if wire[0].Role != "user" || wire[0].Content != "task\n\nYour previous response was empty." {
		t.Fatalf("consecutive user turns not merged: %+v", wire[0])
	}
	for _, m := range wire {
		if m.Role == "assistant" && len(m.ToolCalls) == 0 {
			if s, ok := m.Content.(string); ok && strings.TrimSpace(s) == "" {
				t.Fatalf("empty assistant turn on wire: %+v", wire)
			}
		}
	}
	// Tool-call pairing survives: the call and its result stay adjacent.
	if len(wire[1].ToolCalls) != 1 || wire[2].ToolCallID != "c1" {
		t.Fatalf("tool pairing broken: %+v", wire)
	}
}

// Whitespace-only assistant turns (manufactured by empty-reply retries)
// must not reach any provider wire, matching the Chat conversion.
func TestWhitespaceAssistantDroppedOnAllWires(t *testing.T) {
	msgs := []Message{{Role: "user", Content: "task"}, {Role: "assistant", Content: "   "}, {Role: "user", Content: "continue"}}
	_, anthropic := toAnthropicMessages(msgs)
	for _, m := range anthropic {
		if m.Role == "assistant" {
			t.Fatalf("anthropic kept whitespace assistant: %+v", anthropic)
		}
	}
	_, gemini := toGeminiContents(msgs)
	for _, c := range gemini {
		if c.Role == "model" {
			t.Fatalf("gemini kept whitespace assistant: %+v", gemini)
		}
	}
	_, responses := toResponsesInput(msgs)
	for _, item := range responses {
		if m, ok := item.(responsesInputMessage); ok && m.Role == "assistant" {
			t.Fatalf("responses kept whitespace assistant: %v", responses)
		}
	}
}

// Consecutive user turns merge into one Chat message, preserving text,
// file and image parts in order (dropping an empty assistant turn between
// a task and its re-prompt must not leave back-to-back user roles).
func TestChatWireMessagesMergeConsecutiveUserTurns(t *testing.T) {
	history := []Message{
		{Role: "user", Content: "task", Files: []TextAttachment{{Path: "notes.txt", Content: "file body"}}},
		{Role: "assistant", Content: ""},
		{Role: "user", Content: "re-prompt", Images: []Image{{Path: "a.png", MediaType: "image/png", Data: "aGk="}}},
		{Role: "user", Content: "steer"},
		{Role: "assistant", Content: "done"},
	}
	wire := toChatWireMessages(history)
	if len(wire) != 2 || wire[0].Role != "user" || wire[1].Role != "assistant" {
		t.Fatalf("wire = %+v, want one merged user turn + assistant", wire)
	}
	b, err := json.Marshal(wire[0])
	if err != nil {
		t.Fatal(err)
	}
	body := string(b)
	order := []string{"task", "file body", "re-prompt", "image_url", "steer"}
	pos := -1
	for _, want := range order {
		i := strings.Index(body, want)
		if i < 0 || i < pos {
			t.Fatalf("merged user content missing/out of order %q: %s", want, body)
		}
		pos = i
	}
}
