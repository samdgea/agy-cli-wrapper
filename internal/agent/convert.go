package agent

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strings"

	"github.com/samdgea/agy-cli-wrapper/internal/acp"
)

// hashMessage is a stable fingerprint of one message, used to detect
// when an incoming conversation strictly extends a live ACP session.
func hashMessage(m Message) string {
	h := sha256.New()
	h.Write([]byte(m.Role))
	h.Write([]byte{0})
	h.Write([]byte(m.Text))
	h.Write([]byte{0})
	for _, tc := range m.ToolCalls {
		h.Write([]byte(tc.Name))
		h.Write([]byte{0})
		h.Write([]byte(tc.Arguments))
		h.Write([]byte{0})
	}
	h.Write([]byte(m.ToolName))
	for _, im := range m.Images {
		ih := sha256.Sum256([]byte(im.Data))
		h.Write(ih[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}

func hashMessages(msgs []Message) []string {
	out := make([]string, len(msgs))
	for i, m := range msgs {
		out[i] = hashMessage(m)
	}
	return out
}

// flatten renders messages as a single transcript prompt. ACP sessions
// are stateful conversations with an agent, not stateless chat calls,
// so history has to be spelled out when a fresh session is created.
// Images from user messages are returned as separate ACP blocks.
func flatten(msgs []Message) (string, []acp.ContentBlock) {
	// Fast path: a single plain user message goes through verbatim.
	if len(msgs) == 1 && msgs[0].Role == "user" && len(msgs[0].ToolCalls) == 0 {
		return msgs[0].Text, imageBlocks(msgs[0])
	}
	var sys []string
	var parts []string
	var images []acp.ContentBlock
	for _, m := range msgs {
		switch m.Role {
		case "system":
			if m.Text != "" {
				sys = append(sys, m.Text)
			}
		case "user":
			parts = append(parts, "User: "+m.Text)
			images = append(images, imageBlocks(m)...)
		case "assistant":
			var b strings.Builder
			b.WriteString("Assistant:")
			if m.Text != "" {
				b.WriteString(" " + m.Text)
			}
			for _, tc := range m.ToolCalls {
				b.WriteString("\n[called function " + tc.Name + " with arguments: " + tc.Arguments + "]")
			}
			parts = append(parts, b.String())
		case "tool":
			name := m.ToolName
			if name == "" {
				name = "function"
			}
			parts = append(parts, "Tool result ("+name+"): "+m.Text)
		default:
			if m.Text != "" {
				parts = append(parts, m.Text)
			}
		}
	}
	body := strings.Join(parts, "\n\n")
	if len(sys) > 0 {
		body = "[System instruction]\n" + strings.Join(sys, "\n") + "\n\n" + body
	}
	return body, images
}

func imageBlocks(m Message) []acp.ContentBlock {
	var out []acp.ContentBlock
	for _, im := range m.Images {
		if im.Data != "" {
			out = append(out, acp.ImageBlock(im.Data, im.MimeType))
		}
	}
	return out
}

// --- function calling -------------------------------------------------

// toolContract is the prompt suffix that teaches the model the
// function-calling format. ACP has no native client-tools channel, so
// the schemas travel in the prompt and calls come back as tagged JSON
// blocks that parseToolCalls extracts.
func toolContract(tools []ToolDef, toolChoice string) string {
	var b strings.Builder
	b.WriteString("\n\n[Function calling]\n")
	b.WriteString("You have access to the functions below. Call them when they help answer the user.\n\n<functions>\n")
	for _, t := range tools {
		params := t.Parameters
		if len(params) == 0 {
			params = json.RawMessage(`{"type":"object"}`)
		}
		fn := map[string]any{"name": t.Name, "parameters": json.RawMessage(params)}
		if t.Description != "" {
			fn["description"] = t.Description
		}
		raw, _ := json.Marshal(fn)
		b.Write(raw)
		b.WriteString("\n")
	}
	b.WriteString("</functions>\n\n")
	b.WriteString("To call a function, reply with ONLY one or more blocks in exactly this format, containing valid JSON and no markdown fences or extra text:\n")
	b.WriteString(`<tool_call>{"name": "function_name", "arguments": {"arg": "value"}}</tool_call>`)
	b.WriteString("\nEmit several <tool_call> blocks in a row for parallel calls. If no function is needed, answer in plain text.")
	switch {
	case toolChoice == "none":
		b.WriteString("\nDo NOT call any function in your next reply; answer in plain text.")
	case toolChoice == "required":
		b.WriteString("\nYou MUST call at least one function in your next reply.")
	case strings.HasPrefix(toolChoice, "name:"):
		b.WriteString("\nYou MUST call the function \"" + strings.TrimPrefix(toolChoice, "name:") + "\" in your next reply.")
	}
	return b.String()
}

// toolCallPattern finds tagged blocks and fenced variants.
var toolCallRes = []struct {
	open, close string
}{
	{"<tool_call>", "</tool_call>"},
	{"```tool_call", "```"},
}

// parseToolCalls extracts client function calls from raw model output.
// It returns the calls (validated against the declared tools) and the
// remaining text with every consumed block removed.
func parseToolCalls(raw string, tools []ToolDef) ([]ToolCall, string) {
	declared := make(map[string]bool, len(tools))
	for _, t := range tools {
		declared[t.Name] = true
	}
	var calls []ToolCall
	text := raw
	for _, p := range toolCallRes {
		for {
			i := strings.Index(text, p.open)
			if i < 0 {
				break
			}
			rest := text[i+len(p.open):]
			j := strings.Index(rest, p.close)
			if j < 0 {
				break
			}
			payload := strings.TrimSpace(rest[:j])
			end := i + len(p.open) + j + len(p.close)
			if call, ok := parseOneToolCall(payload, declared); ok {
				calls = append(calls, call)
				text = text[:i] + text[end:]
			} else {
				// Not a valid call: leave the text, stop scanning this span.
				break
			}
		}
	}
	return calls, strings.TrimSpace(text)
}

func parseOneToolCall(payload string, declared map[string]bool) (ToolCall, bool) {
	var v struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := json.Unmarshal([]byte(payload), &v); err != nil || v.Name == "" {
		return ToolCall{}, false
	}
	if len(declared) > 0 && !declared[v.Name] {
		return ToolCall{}, false
	}
	args := "{}"
	if len(v.Arguments) > 0 && string(v.Arguments) != "null" {
		// Arguments may arrive as an object (preferred) or as a string
		// containing JSON (some models double-encode).
		var s string
		if err := json.Unmarshal(v.Arguments, &s); err == nil {
			if json.Valid([]byte(s)) {
				args = s
			} else {
				b, _ := json.Marshal(s)
				args = string(b)
			}
		} else {
			args = string(v.Arguments)
		}
	}
	return ToolCall{Name: v.Name, Arguments: args}, true
}
