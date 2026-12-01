# agy-cli-wrapper

An **OpenAI-compatible HTTP wrapper** for the official **Antigravity CLI** (`agy`).

Point any OpenAI client — the OpenAI SDK, Continue, Aider, a gateway like 9Router, your own scripts — at this server, and requests are executed by Google's own `agy` binary through its official **Agent Client Protocol (ACP)** interface.

```
OpenAI client ──HTTP──> agy-wrapper ──ACP / JSON-RPC (stdio)──> agy acp ──> Google
```

Why ACP and not token replay: the wrapper never reads, stores, or replays OAuth tokens through a foreign HTTP stack. Every request leaves through the genuine `agy` binary, with its own credentials and harness — the same path editors like Zed and JetBrains use.

## Features

- `POST /v1/chat/completions` — streaming (SSE) and non-streaming
- `GET /v1/models`, `GET /v1/models/{id}` — sourced live from `agy models`
- **Function/tool calling** — client `tools` are translated into a prompt contract and model replies are parsed back into OpenAI `tool_calls` (see [Tool calling](#tool-calling))
- **Vision** — `image_url` content parts with `data:` URIs are forwarded as ACP image blocks
- **Live session reuse** — a request whose message history extends a previous one continues the same ACP session instead of replaying the whole transcript
- **Zero dependencies** — pure Go standard library, one static binary
- Bearer API-key auth, loopback-first defaults

## Requirements

- The Antigravity CLI, installed and **signed in** on the same machine:

  ```bash
  curl -fsSL https://antigravity.google/cli/install.sh | bash   # installs ~/.local/bin/agy
  agy                       # sign in once interactively…
  # …or, on a headless box / over SSH:
  agy acp --login
  ```

- Go 1.23+ to build from source.

## Install

Download a prebuilt binary from the [Releases](https://github.com/samdgea/agy-cli-wrapper/releases) page — Linux (including Ubuntu) and macOS, amd64 + arm64, with `checksums.txt`. On macOS, if Gatekeeper blocks the downloaded binary, clear the quarantine flag once: `xattr -d com.apple.quarantine ./agy-wrapper`. Or build from source:

```bash
git clone https://github.com/samdgea/agy-cli-wrapper
cd agy-cli-wrapper
go build -o agy-wrapper ./cmd/agy-wrapper
```

## Quick start

```bash
./agy-wrapper            # listens on http://127.0.0.1:8080
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "gemini-3.8-flash-high",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'

# streaming
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "gemini-3.8-flash-high", "stream": true,
       "messages": [{"role": "user", "content": "Write a haiku about Go"}]}'
```

With the OpenAI SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="anything")
resp = client.chat.completions.create(
    model="gemini-3.8-flash-high",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)
```

## Configuration

Environment variables (flags of the same name take precedence):

| Variable | Default | Meaning |
|---|---|---|
| `AGY_WRAPPER_HOST` | `127.0.0.1` | Bind host. Non-loopback requires `AGY_WRAPPER_API_KEY`. |
| `AGY_WRAPPER_PORT` | `8080` | Bind port. |
| `AGY_WRAPPER_API_KEY` | _(unset)_ | If set, required as `Authorization: Bearer <key>` on `/v1/*`. |
| `AGY_BIN` | auto-detected | Path to the `agy` binary (`PATH`, then `~/.local/bin/agy`). |
| `AGY_WRAPPER_WORKDIR` | `~/.agy-wrapper/work` | Working directory for `agy` sessions. Keep it dedicated/empty. |
| `AGY_DEFAULT_MODEL` | _(unset)_ | Model used when a request omits `model`. |
| `AGY_WRAPPER_TIMEOUT_SECONDS` | `600` | Per-turn timeout. |
| `AGY_WRAPPER_ALLOW_UNSAFE_BIND` | _(unset)_ | `1` allows binding a non-loopback host without an API key. Not recommended. |

Run it as a service with the included systemd unit:

```bash
sudo install -m 644 agy-wrapper.service /etc/systemd/system/
# edit the unit: set your user, paths, and AGY_WRAPPER_API_KEY
sudo systemctl daemon-reload && sudo systemctl enable --now agy-wrapper
curl -s http://127.0.0.1:8080/health
```

## Tool calling

ACP has no native client-tools channel, so the wrapper uses a prompt contract:

1. Your `tools` schemas are appended to the prompt with an exact output format: the model answers with `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` blocks.
2. The wrapper extracts those blocks, validates the names against your declared functions, strips them from the visible text, and returns proper OpenAI `tool_calls` with `finish_reason: "tool_calls"`.
3. `tool_choice` is honored: `"none"`, `"required"`, and forced `{"type":"function","function":{"name": "..."}}`.
4. If the agent reaches for one of its own built-in tools instead (they are disabled here — see Safety), the wrapper corrects it once inside the same session.

Streaming note: when `tools` are declared, the response is **buffered** and emitted once the turn completes, because a tool-call block can only be parsed whole. Without tools, streaming is fully incremental.

## Safety model

This wrapper is a *chat endpoint*, not an agent host:

- `agy acp` is started with `--sandbox`.
- The wrapper advertises **no** filesystem or terminal capabilities to the agent and **rejects every permission request**, so the agent can talk but cannot read, write, or execute anything on the host.
- Sessions run in a dedicated work directory.
- Default bind is loopback; exposing it further requires an API key.

## Limitations (by design of the upstream protocol)

- **Sampling parameters are ignored.** `temperature`, `top_p`, `max_tokens`, etc. are accepted for compatibility but ACP cannot express them.
- **Usage numbers are estimates** (~4 chars/token). ACP does not expose exact token counts.
- **Turns are serialized** — one agent turn at a time per wrapper process. Run several instances behind your gateway if you need concurrency.
- Model availability depends on your Antigravity account/plan; `GET /v1/models` shows what your local `agy` reports.
- A request that doesn't extend any previous conversation starts a fresh ACP session and replays the history as a transcript prompt.

## Terms note

This tool automates *your own* Antigravity CLI with *your own* sign-in, for your own use. You are responsible for complying with Google's terms for your account. Don't expose the endpoint to third parties or resell access through it.

## Development

```bash
go vet ./...
go test ./...     # uses a fake `agy` stub — no account needed
go build ./...
```

Layout:

```
cmd/agy-wrapper/   entrypoint, configuration
internal/acp/      ACP (JSON-RPC over stdio) client for `agy acp`
internal/agent/    transcript flattening, session reuse, tool-call contract, model listing
internal/server/   OpenAI-compatible HTTP API
```

## License

MIT — see [LICENSE](LICENSE).
