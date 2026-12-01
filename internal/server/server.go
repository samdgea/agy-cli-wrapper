// Package server exposes the OpenAI-compatible HTTP API.
package server

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/samdgea/agy-cli-wrapper/internal/agent"
)

// Backend is what the HTTP layer needs from the agent worker.
type Backend interface {
	Chat(ctx context.Context, model string, msgs []agent.Message, tools []agent.ToolDef, toolChoice string, onChunk func(string)) (*agent.Result, error)
	ListModels(ctx context.Context) []string
}

// Config configures the HTTP server.
type Config struct {
	APIKey       string // if set, required as Bearer token on /v1/*
	DefaultModel string
	TurnTimeout  time.Duration
	AgyBin       string // for /health reporting
	Version      string
}

// Server is the HTTP front end.
type Server struct {
	backend Backend
	cfg     Config
	mux     *http.ServeMux
}

// New builds the routes.
func New(backend Backend, cfg Config) *Server {
	s := &Server{backend: backend, cfg: cfg}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", s.handleHealth)
	mux.HandleFunc("GET /", s.handleRoot)
	mux.Handle("POST /v1/chat/completions", s.auth(http.HandlerFunc(s.handleChat)))
	mux.Handle("GET /v1/models", s.auth(http.HandlerFunc(s.handleModels)))
	mux.Handle("GET /v1/models/{id}", s.auth(http.HandlerFunc(s.handleModel)))
	s.mux = mux
	return s
}

// Handler returns the root handler.
func (s *Server) Handler() http.Handler { return s.mux }

func (s *Server) auth(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if s.cfg.APIKey != "" {
			got := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
			if got != s.cfg.APIKey {
				writeError(w, http.StatusUnauthorized, "invalid API key", "authentication_error", "invalid_api_key")
				return
			}
		}
		next.ServeHTTP(w, r)
	})
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	agyOK := false
	if s.cfg.AgyBin != "" {
		if _, err := os.Stat(s.cfg.AgyBin); err == nil {
			agyOK = true
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"status":        "ok",
		"version":       s.cfg.Version,
		"agy_available": agyOK,
		"agy_bin":       s.cfg.AgyBin,
	})
}

func (s *Server) handleRoot(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		writeError(w, http.StatusNotFound, "not found", "invalid_request_error", "")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"name":    "agy-cli-wrapper",
		"version": s.cfg.Version,
		"endpoints": []string{
			"POST /v1/chat/completions",
			"GET /v1/models",
			"GET /health",
		},
	})
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	models := s.backend.ListModels(r.Context())
	data := make([]map[string]any, 0, len(models))
	for _, m := range models {
		data = append(data, modelObject(m))
	}
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": data})
}

func (s *Server) handleModel(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	for _, m := range s.backend.ListModels(r.Context()) {
		if m == id {
			writeJSON(w, http.StatusOK, modelObject(m))
			return
		}
	}
	writeError(w, http.StatusNotFound, "model not found: "+id, "invalid_request_error", "model_not_found")
}

func modelObject(id string) map[string]any {
	return map[string]any{"id": id, "object": "model", "created": 0, "owned_by": "antigravity"}
}

// --- chat completions -------------------------------------------------

func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	var req chatRequest
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 32<<20))
	if err := dec.Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON body: "+err.Error(), "invalid_request_error", "")
		return
	}
	if len(req.Messages) == 0 {
		writeError(w, http.StatusBadRequest, "messages must not be empty", "invalid_request_error", "")
		return
	}
	msgs, err := convertMessages(req.Messages)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error(), "invalid_request_error", "")
		return
	}
	tools := convertTools(req.Tools)
	toolChoice := parseToolChoice(req.ToolChoice)
	model := req.Model
	if model == "" {
		model = s.cfg.DefaultModel
	}

	ctx, cancel := context.WithTimeout(r.Context(), s.cfg.TurnTimeout)
	defer cancel()

	if req.Stream && len(tools) == 0 {
		s.streamChat(w, r, ctx, model, msgs)
		return
	}

	res, err := s.backend.Chat(ctx, model, msgs, tools, toolChoice, nil)
	if err != nil {
		writeBackendError(w, err)
		return
	}
	if req.Stream {
		s.streamBuffered(w, model, res, req.wantUsage())
		return
	}
	writeJSON(w, http.StatusOK, completionResponse(model, res))
}

// streamChat relays ACP chunks as OpenAI SSE deltas in real time. Only
// used when no client tools are declared: tool-call blocks must be
// parsed from the complete output, so tool requests are buffered.
func (s *Server) streamChat(w http.ResponseWriter, r *http.Request, ctx context.Context, model string, msgs []agent.Message) {
	fl, ok := w.(http.Flusher)
	if !ok {
		writeError(w, http.StatusInternalServerError, "streaming unsupported", "server_error", "")
		return
	}
	chunkCh := make(chan string, 128)
	type doneT struct {
		res *agent.Result
		err error
	}
	doneCh := make(chan doneT, 1)
	go func() {
		res, err := s.backend.Chat(ctx, model, msgs, nil, "", func(s string) {
			select {
			case chunkCh <- s:
			case <-ctx.Done():
			}
		})
		doneCh <- doneT{res, err}
	}()

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	id := newCompletionID()
	created := time.Now().Unix()
	sseChunk(w, fl, chunkJSON(id, created, model, map[string]any{"role": "assistant", "content": ""}, ""))

	var final *doneT
loop:
	for {
		select {
		case c := <-chunkCh:
			sseChunk(w, fl, chunkJSON(id, created, model, map[string]any{"content": c}, ""))
		case d := <-doneCh:
			final = &d
			break loop
		case <-r.Context().Done():
			return
		}
	}
	// Drain any chunks that arrived with completion.
	for {
		select {
		case c := <-chunkCh:
			sseChunk(w, fl, chunkJSON(id, created, model, map[string]any{"content": c}, ""))
		default:
			goto drained
		}
	}
drained:
	if final.err != nil {
		errJSON, _ := json.Marshal(map[string]any{"error": errorObject(final.err)})
		fmt.Fprintf(w, "data: %s\n\n", errJSON)
		fl.Flush()
		return
	}
	sseChunk(w, fl, chunkJSON(id, created, model, map[string]any{}, finishReason(final.res)))
	fmt.Fprint(w, "data: [DONE]\n\n")
	fl.Flush()
}

// streamBuffered emits a completed (tool-capable) result as SSE.
func (s *Server) streamBuffered(w http.ResponseWriter, model string, res *agent.Result, wantUsage bool) {
	fl, ok := w.(http.Flusher)
	if !ok {
		writeError(w, http.StatusInternalServerError, "streaming unsupported", "server_error", "")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	id := newCompletionID()
	created := time.Now().Unix()
	sseChunk(w, fl, chunkJSON(id, created, model, map[string]any{"role": "assistant", "content": ""}, ""))
	if res.Text != "" {
		sseChunk(w, fl, chunkJSON(id, created, model, map[string]any{"content": res.Text}, ""))
	}
	if len(res.ToolCalls) > 0 {
		var tcs []map[string]any
		for i, tc := range res.ToolCalls {
			tcs = append(tcs, map[string]any{
				"index": i,
				"id":    tc.ID,
				"type":  "function",
				"function": map[string]any{
					"name":      tc.Name,
					"arguments": tc.Arguments,
				},
			})
		}
		sseChunk(w, fl, chunkJSON(id, created, model, map[string]any{"tool_calls": tcs}, ""))
	}
	sseChunk(w, fl, chunkJSON(id, created, model, map[string]any{}, finishReason(res)))
	if wantUsage {
		u := usageObject(res)
		raw, _ := json.Marshal(map[string]any{
			"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
			"choices": []any{}, "usage": u,
		})
		fmt.Fprintf(w, "data: %s\n\n", raw)
	}
	fmt.Fprint(w, "data: [DONE]\n\n")
	fl.Flush()
}

func completionResponse(model string, res *agent.Result) map[string]any {
	msg := map[string]any{"role": "assistant", "content": res.Text}
	if len(res.ToolCalls) > 0 {
		var tcs []map[string]any
		for _, tc := range res.ToolCalls {
			tcs = append(tcs, map[string]any{
				"id":   tc.ID,
				"type": "function",
				"function": map[string]any{
					"name":      tc.Name,
					"arguments": tc.Arguments,
				},
			})
		}
		msg["tool_calls"] = tcs
	}
	return map[string]any{
		"id":      newCompletionID(),
		"object":  "chat.completion",
		"created": time.Now().Unix(),
		"model":   model,
		"choices": []map[string]any{
			{"index": 0, "message": msg, "finish_reason": finishReason(res)},
		},
		"usage": usageObject(res),
	}
}

func finishReason(res *agent.Result) string {
	if len(res.ToolCalls) > 0 {
		return "tool_calls"
	}
	if res.StopReason == "max_tokens" {
		return "length"
	}
	return "stop"
}

// usageObject estimates tokens at ~4 chars/token. ACP does not expose
// exact token counts to clients, so these numbers are approximations.
func usageObject(res *agent.Result) map[string]any {
	p := res.PromptChars / 4
	c := res.OutputChars / 4
	return map[string]any{"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}
}

func chunkJSON(id string, created int64, model string, delta map[string]any, finish string) []byte {
	choice := map[string]any{"index": 0, "delta": delta}
	if finish != "" {
		choice["finish_reason"] = finish
	} else {
		choice["finish_reason"] = nil
	}
	raw, _ := json.Marshal(map[string]any{
		"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
		"choices": []map[string]any{choice},
	})
	return raw
}

func sseChunk(w http.ResponseWriter, fl http.Flusher, raw []byte) {
	fmt.Fprintf(w, "data: %s\n\n", raw)
	fl.Flush()
}

func newCompletionID() string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return "chatcmpl-" + hex.EncodeToString(b[:])
}

// --- errors -----------------------------------------------------------

func errorObject(err error) map[string]any {
	msg := err.Error()
	if strings.Contains(msg, "Authentication required") {
		return map[string]any{
			"message": "Antigravity CLI is not signed in on the host. Run `agy acp --login` (or start `agy` once and sign in), then retry.",
			"type":    "authentication_error",
			"code":    "agy_auth_required",
		}
	}
	return map[string]any{"message": msg, "type": "upstream_error", "code": ""}
}

func writeBackendError(w http.ResponseWriter, err error) {
	obj := errorObject(err)
	status := http.StatusBadGateway
	if obj["type"] == "authentication_error" {
		status = http.StatusUnauthorized
	}
	if err == context.DeadlineExceeded {
		status = http.StatusGatewayTimeout
		obj = map[string]any{"message": "the agent turn timed out", "type": "upstream_error", "code": "timeout"}
	}
	writeJSON(w, status, map[string]any{"error": obj})
}

func writeError(w http.ResponseWriter, status int, message, typ, code string) {
	writeJSON(w, status, map[string]any{"error": map[string]any{
		"message": message, "type": typ, "code": code,
	}})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
