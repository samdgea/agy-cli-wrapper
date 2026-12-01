#!/usr/bin/env python3
"""Fake `agy` binary for tests: speaks just enough ACP over stdio.

Behavior:
- argv contains "models" (and not "acp"): print a model list, exit.
- initialize / session/new / session/set_model / session/close: canned replies.
- session/prompt: stream two agent_message_chunk updates, then reply.
  If the prompt mentions "[Function calling]", the reply text is a
  <tool_call> block for get_weather instead of plain text.
"""
import sys, json

def main():
    if "models" in sys.argv and "acp" not in sys.argv:
        print("gemini-test-1")
        print("claude-test-2")
        return
    out = sys.stdout
    def send(obj):
        out.write(json.dumps(obj) + "\n")
        out.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        method = msg.get("method")
        mid = msg.get("id")
        if method == "initialize":
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "fake-agy", "version": "0.0.0"}}})
        elif method == "session/new":
            send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "sess-1"}})
        elif method in ("session/set_model", "session/close"):
            send({"jsonrpc": "2.0", "id": mid, "result": {}})
        elif method == "session/prompt":
            sid = msg.get("params", {}).get("sessionId", "sess-1")
            blocks = msg.get("params", {}).get("prompt", [])
            text = " ".join(b.get("text", "") for b in blocks)
            if "[Function calling]" in text:
                chunks = ['<tool_call>{"name":"get_weather","arguments":{"city":"Jakarta"}}</tool_call>']
            else:
                chunks = ["Hello ", "world"]
            for c in chunks:
                send({"jsonrpc": "2.0", "method": "session/update", "params": {
                    "sessionId": sid,
                    "update": {"sessionUpdate": "agent_message_chunk",
                               "content": {"type": "text", "text": c}}}})
            send({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}})
        elif mid is not None:
            send({"jsonrpc": "2.0", "id": mid, "result": {}})

if __name__ == "__main__":
    main()
