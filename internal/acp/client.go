// Package acp is a minimal client for the Agent Client Protocol (ACP)
// server built into the official Antigravity CLI (`agy acp`).
//
// It speaks JSON-RPC 2.0 over the child process's stdin/stdout, which is
// the same transport editors such as Zed and JetBrains use. Requests are
// executed by Google's own binary with its own credentials and harness;
// no OAuth token is ever read or replayed by this package.
package acp

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"sync"
)

// ErrProcessExited is returned when the `agy acp` child process dies.
var ErrProcessExited = errors.New("agy acp process exited")

// ContentBlock is one block of an ACP prompt.
type ContentBlock struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	Data     string `json:"data,omitempty"`
	MimeType string `json:"mimeType,omitempty"`
}

// TextBlock builds a text content block.
func TextBlock(s string) ContentBlock { return ContentBlock{Type: "text", Text: s} }

// ImageBlock builds an image content block from base64 data.
func ImageBlock(data, mime string) ContentBlock {
	return ContentBlock{Type: "image", Data: data, MimeType: mime}
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

func (e *rpcError) Error() string { return fmt.Sprintf("acp error %d: %s", e.Code, e.Message) }

type wireMessage struct {
	JSONRPC string          `json:"jsonrpc,omitempty"`
	ID      *int64          `json:"id,omitempty"`
	Method  string          `json:"method,omitempty"`
	Params  json.RawMessage `json:"params,omitempty"`
	Result  json.RawMessage `json:"result,omitempty"`
	Error   *rpcError       `json:"error,omitempty"`
}

type sessionUpdate struct {
	SessionID string `json:"sessionId"`
	Update    struct {
		SessionUpdate string `json:"sessionUpdate"`
		Content       *struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
	} `json:"update"`
}

type permissionParams struct {
	Options []struct {
		OptionID string `json:"optionId"`
		Kind     string `json:"kind"`
	} `json:"options"`
}

// PromptStats reports what happened during a prompt turn.
type PromptStats struct {
	TextEmitted     bool // the agent produced message text
	BuiltinToolSeen bool // the agent tried to use one of its own built-in tools
	StopReason      string
}

// Client drives one `agy acp` child process. It is safe for concurrent
// use; individual prompt turns are dispatched by session id.
type Client struct {
	Bin       string   // path to the agy binary
	WorkDir   string   // cwd for the child process and its sessions
	ExtraArgs []string // extra flags appended after `acp`

	mu      sync.Mutex // guards lifecycle + writes
	cmd     *exec.Cmd
	stdin   *bufio.Writer
	done    chan struct{}
	nextID  int64
	pending map[int64]chan *wireMessage
	updates map[string]chan sessionUpdate
}

// New creates a client. Call Start before use.
func New(bin, workDir string, extraArgs []string) *Client {
	return &Client{
		Bin:       bin,
		WorkDir:   workDir,
		ExtraArgs: extraArgs,
		pending:   make(map[int64]chan *wireMessage),
		updates:   make(map[string]chan sessionUpdate),
	}
}

func (c *Client) aliveLocked() bool {
	return c.cmd != nil && c.cmd.Process != nil && c.done != nil && !isClosed(c.done)
}

func isClosed(ch chan struct{}) bool {
	select {
	case <-ch:
		return true
	default:
		return false
	}
}

// Start spawns `agy acp` (sandboxed, telemetry off) and performs the ACP
// initialize handshake. It is a no-op if the process is already running.
func (c *Client) Start(ctx context.Context) error {
	c.mu.Lock()
	if c.aliveLocked() {
		c.mu.Unlock()
		return nil
	}
	args := []string{"acp", "--sandbox", "--disable-telemetry"}
	args = append(args, c.ExtraArgs...)
	cmd := exec.Command(c.Bin, args...)
	cmd.Dir = c.WorkDir
	cmd.Env = append(os.Environ(), "NO_COLOR=1", "TERM=dumb")
	stdin, err := cmd.StdinPipe()
	if err != nil {
		c.mu.Unlock()
		return err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		c.mu.Unlock()
		return err
	}
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		c.mu.Unlock()
		return fmt.Errorf("start agy acp: %w", err)
	}
	c.cmd = cmd
	c.stdin = bufio.NewWriter(stdin)
	c.done = make(chan struct{})
	done := c.done
	go c.readLoop(stdout, done)
	go func() { _ = cmd.Wait(); close(done) }()
	c.mu.Unlock()

	_, err = c.rpc(ctx, "initialize", map[string]any{
		"protocolVersion": 1,
		"clientCapabilities": map[string]any{
			"fs":       map[string]any{"readTextFile": false, "writeTextFile": false},
			"terminal": false,
		},
		"clientInfo": map[string]any{"name": "agy-cli-wrapper", "version": "0.1.0"},
	})
	if err != nil {
		c.Close()
		return fmt.Errorf("acp initialize: %w", err)
	}
	return nil
}

// Close terminates the child process.
func (c *Client) Close() {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.cmd != nil && c.cmd.Process != nil {
		_ = c.cmd.Process.Kill()
	}
	c.cmd = nil
	c.stdin = nil
}

func (c *Client) readLoop(stdout interface{ Read([]byte) (int, error) }, done chan struct{}) {
	sc := bufio.NewScanner(stdout)
	sc.Buffer(make([]byte, 0, 64*1024), 16*1024*1024)
	for sc.Scan() {
		line := sc.Bytes()
		if len(line) == 0 {
			continue
		}
		var msg wireMessage
		if err := json.Unmarshal(line, &msg); err != nil {
			continue
		}
		c.dispatch(&msg)
	}
	// Process stdout closed: fail every pending call.
	c.mu.Lock()
	for id, ch := range c.pending {
		ch <- &wireMessage{ID: &id, Error: &rpcError{Code: -32099, Message: ErrProcessExited.Error()}}
		delete(c.pending, id)
	}
	c.mu.Unlock()
	_ = done
}

func (c *Client) dispatch(msg *wireMessage) {
	// Server -> client request (has both method and id).
	if msg.Method != "" && msg.ID != nil {
		c.handleServerRequest(msg)
		return
	}
	// Notification.
	if msg.Method != "" {
		if msg.Method == "session/update" {
			var u sessionUpdate
			if err := json.Unmarshal(msg.Params, &u); err == nil {
				c.mu.Lock()
				ch := c.updates[u.SessionID]
				c.mu.Unlock()
				if ch != nil {
					select {
					case ch <- u:
					default: // never stall the reader on a slow consumer
					}
				}
			}
		}
		return
	}
	// Response to one of our requests.
	if msg.ID != nil {
		c.mu.Lock()
		ch := c.pending[*msg.ID]
		delete(c.pending, *msg.ID)
		c.mu.Unlock()
		if ch != nil {
			ch <- msg
		}
	}
}

// handleServerRequest answers requests the agent sends to the client.
// This wrapper is a chat endpoint, not an editor: it grants no file or
// terminal access and rejects every tool permission request, so the
// agent can talk but cannot act on the host.
func (c *Client) handleServerRequest(msg *wireMessage) {
	if msg.Method == "session/request_permission" {
		var p permissionParams
		_ = json.Unmarshal(msg.Params, &p)
		reject := ""
		for _, o := range p.Options {
			if len(o.Kind) >= 6 && o.Kind[:6] == "reject" {
				reject = o.OptionID
				break
			}
		}
		var result any
		if reject != "" {
			result = map[string]any{"outcome": map[string]any{"outcome": "selected", "optionId": reject}}
		} else {
			result = map[string]any{"outcome": map[string]any{"outcome": "cancelled"}}
		}
		c.respond(msg.ID, result)
		return
	}
	c.respond(msg.ID, map[string]any{})
}

func (c *Client) respond(id *int64, result any) {
	raw, _ := json.Marshal(result)
	c.mu.Lock()
	defer c.mu.Unlock()
	c.writeLocked(&wireMessage{JSONRPC: "2.0", ID: id, Result: raw})
}

func (c *Client) writeLocked(msg *wireMessage) error {
	if c.stdin == nil {
		return ErrProcessExited
	}
	b, err := json.Marshal(msg)
	if err != nil {
		return err
	}
	if _, err := c.stdin.Write(append(b, '\n')); err != nil {
		return fmt.Errorf("%w: %v", ErrProcessExited, err)
	}
	return c.stdin.Flush()
}

func (c *Client) rpc(ctx context.Context, method string, params any) (json.RawMessage, error) {
	raw, err := json.Marshal(params)
	if err != nil {
		return nil, err
	}
	c.mu.Lock()
	if !c.aliveLocked() {
		c.mu.Unlock()
		return nil, ErrProcessExited
	}
	c.nextID++
	id := c.nextID
	ch := make(chan *wireMessage, 1)
	c.pending[id] = ch
	err = c.writeLocked(&wireMessage{JSONRPC: "2.0", ID: &id, Method: method, Params: raw})
	c.mu.Unlock()
	if err != nil {
		c.mu.Lock()
		delete(c.pending, id)
		c.mu.Unlock()
		return nil, err
	}
	select {
	case <-ctx.Done():
		c.mu.Lock()
		delete(c.pending, id)
		c.mu.Unlock()
		return nil, ctx.Err()
	case resp := <-ch:
		if resp.Error != nil {
			return nil, resp.Error
		}
		return resp.Result, nil
	}
}

func (c *Client) notify(method string, params any) {
	raw, _ := json.Marshal(params)
	c.mu.Lock()
	defer c.mu.Unlock()
	_ = c.writeLocked(&wireMessage{JSONRPC: "2.0", Method: method, Params: raw})
}

// NewSession opens an ACP session rooted at the wrapper work directory.
func (c *Client) NewSession(ctx context.Context) (string, error) {
	res, err := c.rpc(ctx, "session/new", map[string]any{
		"cwd":        c.WorkDir,
		"mcpServers": []any{},
	})
	if err != nil {
		return "", err
	}
	var out struct {
		SessionID string `json:"sessionId"`
	}
	if err := json.Unmarshal(res, &out); err != nil || out.SessionID == "" {
		return "", fmt.Errorf("acp session/new: no sessionId in response")
	}
	return out.SessionID, nil
}

// SetModel selects the model for a session (Antigravity ACP extension
// method). An error means the model id was rejected.
func (c *Client) SetModel(ctx context.Context, sessionID, model string) error {
	_, err := c.rpc(ctx, "session/set_model", map[string]any{
		"sessionId": sessionID,
		"modelId":   model,
	})
	return err
}

// CloseSession closes a session, ignoring errors.
func (c *Client) CloseSession(ctx context.Context, sessionID string) {
	_, _ = c.rpc(ctx, "session/close", map[string]any{"sessionId": sessionID})
}

// Cancel aborts the in-flight turn of a session.
func (c *Client) Cancel(sessionID string) {
	c.notify("session/cancel", map[string]any{"sessionId": sessionID})
}

// Prompt runs one turn. Text chunks are delivered to onChunk as they
// arrive (may be nil). The turn ends when the prompt request responds.
func (c *Client) Prompt(ctx context.Context, sessionID string, blocks []ContentBlock, onChunk func(string)) (*PromptStats, error) {
	upd := make(chan sessionUpdate, 512)
	c.mu.Lock()
	c.updates[sessionID] = upd
	c.mu.Unlock()
	defer func() {
		c.mu.Lock()
		delete(c.updates, sessionID)
		c.mu.Unlock()
	}()

	type outcome struct {
		res json.RawMessage
		err error
	}
	resCh := make(chan outcome, 1)
	go func() {
		res, err := c.rpc(ctx, "session/prompt", map[string]any{
			"sessionId": sessionID,
			"prompt":    blocks,
		})
		resCh <- outcome{res, err}
	}()

	stats := &PromptStats{}
	process := func(u sessionUpdate) {
		switch u.Update.SessionUpdate {
		case "agent_message_chunk":
			if u.Update.Content != nil && u.Update.Content.Type == "text" && u.Update.Content.Text != "" {
				stats.TextEmitted = true
				if onChunk != nil {
					onChunk(u.Update.Content.Text)
				}
			}
		case "tool_call", "tool_call_update":
			stats.BuiltinToolSeen = true
		}
	}
	for {
		select {
		case <-ctx.Done():
			c.Cancel(sessionID)
			return stats, ctx.Err()
		case u := <-upd:
			process(u)
		case o := <-resCh:
			// The agent sends every session/update for this turn before
			// the prompt response on the wire, and the reader dispatches
			// them in order — so by now all chunks are queued in upd.
			// Drain them before returning: without this, a fast response
			// can win the select race and silently drop trailing chunks.
		drain:
			for {
				select {
				case u := <-upd:
					process(u)
				default:
					break drain
				}
			}
			if o.err != nil {
				return stats, o.err
			}
			var out struct {
				StopReason string `json:"stopReason"`
			}
			_ = json.Unmarshal(o.res, &out)
			stats.StopReason = out.StopReason
			return stats, nil
		}
	}
}
