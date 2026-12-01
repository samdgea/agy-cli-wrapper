// Package agent turns OpenAI-style chat requests into Antigravity ACP
// turns. It owns conversation flattening, live-session reuse, the
// function-calling prompt contract, and model listing.
package agent

import "encoding/json"

// Image is a base64 image attached to a user message.
type Image struct {
	Data     string // base64, no data: prefix
	MimeType string
}

// ToolCall is one function call made by the model (or recorded in an
// assistant message's history).
type ToolCall struct {
	ID        string
	Name      string
	Arguments string // JSON object as a string, OpenAI style
}

// Message is one normalized chat message.
type Message struct {
	Role       string // system | user | assistant | tool
	Text       string
	Images     []Image
	ToolCalls  []ToolCall // assistant messages only
	ToolName   string     // tool messages only: the function that returned
	ToolCallID string     // tool messages only
}

// ToolDef is one client-declared function.
type ToolDef struct {
	Name        string
	Description string
	Parameters  json.RawMessage // JSON schema; nil means {"type":"object"}
}

// Result is the outcome of one chat turn.
type Result struct {
	Text         string     // assistant text, tool-call blocks stripped
	ToolCalls    []ToolCall // parsed client function calls, if any
	StopReason   string     // ACP stop reason: end_turn, max_tokens, ...
	PromptChars  int        // size of the prompt actually sent (for usage estimates)
	OutputChars  int        // size of the raw model output
	SessionReuse bool       // the turn continued a live ACP session
}
