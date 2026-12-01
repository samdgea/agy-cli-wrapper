package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/samdgea/agy-cli-wrapper/internal/agent"
)

type fakeBackend struct{}

func (fakeBackend) Chat(ctx context.Context, model string, msgs []agent.Message, tools []agent.ToolDef, toolChoice string, onChunk func(string)) (*agent.Result, error) {
	if len(tools) > 0 {
		return &agent.Result{
			Text:        "",
			ToolCalls:   []agent.ToolCall{{ID: "call_1", Name: tools[0].Name, Arguments: `{"city":"Jakarta"}`}},
			PromptChars: 40, OutputChars: 20,
		}, nil
	}
	if onChunk != nil {
		onChunk("Hello ")
		onChunk("world")
	}
	return &agent.Result{Text: "Hello world", StopReason: "end_turn", PromptChars: 8, OutputChars: 44}, nil
}

func (fakeBackend) ListModels(ctx context.Context) []string {
	return []string{"model-a", "model-b"}
}

func newTestServer(apiKey string) *Server {
	return New(fakeBackend{}, Config{
		APIKey: apiKey, TurnTimeout: 5 * time.Second, Version: "test",
	})
}

func post(t *testing.T, s *Server, path, body, key string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)
	return rec
}

func TestChatCompletionNonStream(t *testing.T) {
	s := newTestServer("")
	rec := post(t, s, "/v1/chat/completions", `{"model":"model-a","messages":[{"role":"user","content":"hi"}]}`, "")
	if rec.Code != http.StatusOK {
		t.Fatalf("status %d: %s", rec.Code, rec.Body)
	}
	var resp struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage map[string]int `json:"usage"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if resp.Choices[0].Message.Content != "Hello world" || resp.Choices[0].FinishReason != "stop" {
		t.Fatalf("resp: %s", rec.Body)
	}
	if resp.Usage["total_tokens"] == 0 {
		t.Fatalf("usage missing: %s", rec.Body)
	}
}

func TestChatCompletionStream(t *testing.T) {
	s := newTestServer("")
	rec := post(t, s, "/v1/chat/completions", `{"model":"model-a","stream":true,"messages":[{"role":"user","content":"hi"}]}`, "")
	body := rec.Body.String()
	if !strings.Contains(body, "Hello ") || !strings.Contains(body, "world") || !strings.Contains(body, "[DONE]") {
		t.Fatalf("sse body: %s", body)
	}
	if !strings.Contains(body, `"finish_reason":"stop"`) {
		t.Fatalf("missing finish reason: %s", body)
	}
}

func TestChatCompletionToolCalls(t *testing.T) {
	s := newTestServer("")
	body := `{"model":"model-a","messages":[{"role":"user","content":"weather?"}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}]}`
	rec := post(t, s, "/v1/chat/completions", body, "")
	if rec.Code != http.StatusOK {
		t.Fatalf("status %d: %s", rec.Code, rec.Body)
	}
	var resp struct {
		Choices []struct {
			Message struct {
				ToolCalls []struct {
					ID       string `json:"id"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if resp.Choices[0].FinishReason != "tool_calls" {
		t.Fatalf("finish: %s", rec.Body)
	}
	tc := resp.Choices[0].Message.ToolCalls[0]
	if tc.Function.Name != "get_weather" || tc.ID != "call_1" {
		t.Fatalf("tool call: %s", rec.Body)
	}
}

func TestAuthRequired(t *testing.T) {
	s := newTestServer("secret")
	rec := post(t, s, "/v1/chat/completions", `{"messages":[{"role":"user","content":"hi"}]}`, "")
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("status %d", rec.Code)
	}
	rec = post(t, s, "/v1/chat/completions", `{"messages":[{"role":"user","content":"hi"}]}`, "secret")
	if rec.Code != http.StatusOK {
		t.Fatalf("status %d: %s", rec.Code, rec.Body)
	}
}

func TestModelsEndpoint(t *testing.T) {
	s := newTestServer("")
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "model-a") {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
}

func TestConvertContentImageDataURI(t *testing.T) {
	msgs, err := convertMessages([]rawMessage{{
		Role:    "user",
		Content: json.RawMessage(`[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":"data:image/png;base64,QUJD"}}]`),
	}})
	if err != nil {
		t.Fatal(err)
	}
	if msgs[0].Text != "look" || len(msgs[0].Images) != 1 || msgs[0].Images[0].Data != "QUJD" || msgs[0].Images[0].MimeType != "image/png" {
		t.Fatalf("msgs: %+v", msgs[0])
	}
}

func TestParseToolChoiceForced(t *testing.T) {
	got := parseToolChoice(json.RawMessage(`{"type":"function","function":{"name":"get_weather"}}`))
	if got != "name:get_weather" {
		t.Fatalf("got %q", got)
	}
}
