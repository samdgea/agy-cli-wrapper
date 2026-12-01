package server

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/samdgea/agy-cli-wrapper/internal/agent"
)

// chatRequest is the subset of the OpenAI Chat Completions request this
// wrapper can honor. Sampling knobs (temperature, top_p, max_tokens,
// ...) are accepted and ignored: ACP exposes no way to express them.
type chatRequest struct {
	Model         string          `json:"model"`
	Messages      []rawMessage    `json:"messages"`
	Stream        bool            `json:"stream"`
	StreamOptions *streamOptions  `json:"stream_options"`
	Tools         []rawTool       `json:"tools"`
	ToolChoice    json.RawMessage `json:"tool_choice"`
}

type streamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

func (r *chatRequest) wantUsage() bool {
	return r.StreamOptions != nil && r.StreamOptions.IncludeUsage
}

type rawMessage struct {
	Role       string          `json:"role"`
	Content    json.RawMessage `json:"content"`
	ToolCalls  []rawToolCall   `json:"tool_calls"`
	ToolCallID string          `json:"tool_call_id"`
	Name       string          `json:"name"`
}

type rawToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type rawTool struct {
	Type     string `json:"type"`
	Function struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters"`
	} `json:"function"`
}

type contentPart struct {
	Type     string `json:"type"`
	Text     string `json:"text"`
	ImageURL *struct {
		URL string `json:"url"`
	} `json:"image_url"`
}

// convertMessages normalizes OpenAI messages into agent messages.
// Content may be a plain string or an array of parts; data-URI images
// become ACP image blocks, remote image URLs are noted as text (the
// wrapper never fetches arbitrary URLs on the client's behalf).
func convertMessages(raw []rawMessage) ([]agent.Message, error) {
	out := make([]agent.Message, 0, len(raw))
	for i, rm := range raw {
		m := agent.Message{Role: rm.Role, ToolCallID: rm.ToolCallID}
		if rm.Role == "tool" {
			m.ToolName = rm.Name
			// OpenAI tool messages usually omit the function name; the
			// matching assistant tool_call carries it. Resolve by id.
			if m.ToolName == "" && rm.ToolCallID != "" {
				for _, prev := range raw[:i] {
					for _, tc := range prev.ToolCalls {
						if tc.ID == rm.ToolCallID {
							m.ToolName = tc.Function.Name
						}
					}
				}
			}
		}
		text, images, err := convertContent(rm.Content)
		if err != nil {
			return nil, fmt.Errorf("messages[%d]: %w", i, err)
		}
		m.Text = text
		m.Images = images
		for _, tc := range rm.ToolCalls {
			m.ToolCalls = append(m.ToolCalls, agent.ToolCall{
				ID: tc.ID, Name: tc.Function.Name, Arguments: tc.Function.Arguments,
			})
		}
		out = append(out, m)
	}
	return out, nil
}

func convertContent(raw json.RawMessage) (string, []agent.Image, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return "", nil, nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s, nil, nil
	}
	var parts []contentPart
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", nil, fmt.Errorf("unsupported content format")
	}
	var texts []string
	var images []agent.Image
	for _, p := range parts {
		switch p.Type {
		case "text":
			texts = append(texts, p.Text)
		case "image_url":
			if p.ImageURL == nil {
				continue
			}
			url := p.ImageURL.URL
			if strings.HasPrefix(url, "data:") {
				// data:<mime>;base64,<data>
				rest := strings.TrimPrefix(url, "data:")
				if idx := strings.Index(rest, ";base64,"); idx >= 0 {
					images = append(images, agent.Image{
						MimeType: rest[:idx],
						Data:     rest[idx+len(";base64,"):],
					})
					continue
				}
			}
			texts = append(texts, "[image: "+url+"]")
		default:
			// Unknown part types are noted, not fatal.
			texts = append(texts, "[unsupported content part: "+p.Type+"]")
		}
	}
	return strings.Join(texts, "\n"), images, nil
}

func convertTools(raw []rawTool) []agent.ToolDef {
	var out []agent.ToolDef
	for _, t := range raw {
		if t.Function.Name == "" {
			continue
		}
		out = append(out, agent.ToolDef{
			Name:        t.Function.Name,
			Description: t.Function.Description,
			Parameters:  t.Function.Parameters,
		})
	}
	return out
}

// parseToolChoice normalizes OpenAI's tool_choice into "", "auto",
// "none", "required", or "name:<function>".
func parseToolChoice(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s // auto | none | required
	}
	var obj struct {
		Type     string `json:"type"`
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
		Name string `json:"name"`
	}
	if err := json.Unmarshal(raw, &obj); err == nil {
		name := obj.Function.Name
		if name == "" {
			name = obj.Name
		}
		if name != "" {
			return "name:" + name
		}
	}
	return ""
}
