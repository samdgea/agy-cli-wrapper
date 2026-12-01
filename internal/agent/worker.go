package agent

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"os"
	"os/exec"
	"strings"
	"sync"
	"time"

	"github.com/samdgea/agy-cli-wrapper/internal/acp"
)

const (
	sessionIdleTTL = 30 * time.Minute
	sessionMax     = 64
	modelsCacheTTL = 5 * time.Minute
)

// FallbackModels is returned when `agy models` cannot be read (for
// example before sign-in). Real availability depends on the account.
var FallbackModels = []string{
	"gemini-3.8-flash-high",
	"gemini-3.8-flash-medium",
	"gemini-3.8-flash-low",
	"claude-sonnet-4-6",
	"claude-opus-4-6-thinking",
}

type sessionEntry struct {
	sid    string
	model  string
	hashes []string
	last   time.Time
}

// Worker owns one ACP client and its live sessions. Turns are
// serialized: one ACP agent turn at a time per wrapper process.
type Worker struct {
	client *acp.Client
	bin    string

	turnSem chan struct{}

	mu       sync.Mutex
	sessions map[string]*sessionEntry

	modelsMu     sync.Mutex
	modelsCache  []string
	modelsCached time.Time
}

// NewWorker builds a Worker around an ACP client for the agy binary.
func NewWorker(bin, workDir string, extraArgs []string) *Worker {
	return &Worker{
		client:   acp.New(bin, workDir, extraArgs),
		bin:      bin,
		turnSem:  make(chan struct{}, 1),
		sessions: make(map[string]*sessionEntry),
	}
}

// Close terminates the underlying agy process.
func (w *Worker) Close() { w.client.Close() }

// Chat runs one chat completion turn.
func (w *Worker) Chat(ctx context.Context, model string, msgs []Message, tools []ToolDef, toolChoice string, onChunk func(string)) (*Result, error) {
	select {
	case w.turnSem <- struct{}{}:
		defer func() { <-w.turnSem }()
	case <-ctx.Done():
		return nil, ctx.Err()
	}

	res, err := w.chatOnce(ctx, model, msgs, tools, toolChoice, onChunk)
	if err != nil && errors.Is(err, acp.ErrProcessExited) {
		// The agy process died mid-turn: drop every session (they died
		// with it), restart, and retry the whole turn exactly once.
		w.mu.Lock()
		w.sessions = make(map[string]*sessionEntry)
		w.mu.Unlock()
		w.client.Close()
		if serr := w.client.Start(ctx); serr == nil {
			res, err = w.chatOnce(ctx, model, msgs, tools, toolChoice, onChunk)
		}
	}
	return res, err
}

func (w *Worker) chatOnce(ctx context.Context, model string, msgs []Message, tools []ToolDef, toolChoice string, onChunk func(string)) (*Result, error) {
	if err := w.client.Start(ctx); err != nil {
		return nil, err
	}
	hashes := hashMessages(msgs)

	w.mu.Lock()
	w.cleanupLocked()
	var entry *sessionEntry
	cut := 0
	for _, e := range w.sessions {
		if e.model != model || len(e.hashes) == 0 || len(hashes) <= len(e.hashes) {
			continue
		}
		if equalStrings(hashes[:len(e.hashes)], e.hashes) {
			entry, cut = e, len(e.hashes)
			break
		}
	}
	w.mu.Unlock()

	reused := entry != nil
	sid := ""
	if reused {
		sid = entry.sid
	} else {
		var err error
		sid, err = w.client.NewSession(ctx)
		if err != nil {
			return nil, err
		}
		if model != "" {
			if err := w.client.SetModel(ctx, sid, model); err != nil {
				w.client.CloseSession(ctx, sid)
				return nil, err
			}
		}
	}

	promptText, images := flatten(msgs[cut:])
	if len(tools) > 0 {
		promptText += toolContract(tools, toolChoice)
	}
	blocks := append([]acp.ContentBlock{acp.TextBlock(promptText)}, images...)

	var raw strings.Builder
	cb := func(s string) {
		raw.WriteString(s)
		if onChunk != nil {
			onChunk(s)
		}
	}
	stats, err := w.client.Prompt(ctx, sid, blocks, cb)
	if err != nil {
		w.dropSession(sid)
		return nil, err
	}

	// One correction retry: with client tools declared, the agent
	// sometimes reaches for its own built-in tools instead of the
	// function format. Built-in tools are permission-rejected by this
	// wrapper, so the turn ends empty; nudge it once in the same
	// session, where the context is already loaded.
	if len(tools) > 0 && stats.BuiltinToolSeen && !stats.TextEmitted {
		raw.Reset()
		nudge := "You tried to use a built-in tool, which is disabled here. " +
			"Answer again using the function-calling format from the instructions: " +
			"reply with ONLY <tool_call> blocks, or with plain text if no function is needed."
		stats, err = w.client.Prompt(ctx, sid, []acp.ContentBlock{acp.TextBlock(nudge)}, cb)
		if err != nil {
			w.dropSession(sid)
			return nil, err
		}
	}

	res := &Result{
		StopReason:   stats.StopReason,
		PromptChars:  len(promptText),
		OutputChars:  raw.Len(),
		SessionReuse: reused,
	}
	out := raw.String()
	if len(tools) > 0 {
		calls, stripped := parseToolCalls(out, tools)
		for i := range calls {
			calls[i].ID = newCallID()
		}
		res.ToolCalls = calls
		res.Text = stripped
	} else {
		res.Text = out
	}

	// Remember the session keyed by the full conversation so the next
	// request that extends it can skip replaying history.
	w.mu.Lock()
	if entry == nil {
		entry = &sessionEntry{sid: sid, model: model}
		w.sessions[sid] = entry
	}
	entry.hashes = hashes
	entry.last = time.Now()
	w.mu.Unlock()

	return res, nil
}

func (w *Worker) dropSession(sid string) {
	w.mu.Lock()
	delete(w.sessions, sid)
	w.mu.Unlock()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	w.client.CloseSession(ctx, sid)
}

func (w *Worker) cleanupLocked() {
	now := time.Now()
	for k, e := range w.sessions {
		if now.Sub(e.last) > sessionIdleTTL {
			delete(w.sessions, k)
		}
	}
	for len(w.sessions) > sessionMax {
		var oldestK string
		var oldest time.Time
		for k, e := range w.sessions {
			if oldestK == "" || e.last.Before(oldest) {
				oldestK, oldest = k, e.last
			}
		}
		delete(w.sessions, oldestK)
	}
}

func newCallID() string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return "call_" + hex.EncodeToString(b[:])
}

func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// ListModels returns the models the local agy reports, cached briefly.
func (w *Worker) ListModels(ctx context.Context) []string {
	w.modelsMu.Lock()
	defer w.modelsMu.Unlock()
	if w.modelsCache != nil && time.Since(w.modelsCached) < modelsCacheTTL {
		return w.modelsCache
	}
	models := listModels(ctx, w.bin)
	if len(models) == 0 {
		models = FallbackModels
	}
	w.modelsCache = models
	w.modelsCached = time.Now()
	return models
}

func listModels(ctx context.Context, bin string) []string {
	ctx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, bin, "models")
	cmd.Env = append(os.Environ(), "NO_COLOR=1", "TERM=dumb")
	out, err := cmd.Output()
	if err != nil {
		return nil
	}
	var models []string
	seen := make(map[string]bool)
	for _, line := range strings.Split(string(out), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		lower := strings.ToLower(line)
		if strings.HasPrefix(lower, "fetching") || strings.HasPrefix(lower, "error") {
			continue
		}
		tok := strings.FieldsFunc(line, func(r rune) bool { return r == '\t' || r == ' ' })[0]
		if tok != "" && !seen[tok] {
			seen[tok] = true
			models = append(models, tok)
		}
	}
	return models
}
