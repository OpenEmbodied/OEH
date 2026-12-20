"""The stdio MCP server a DSH review teacher runs (oeh_policy.dsh_teacher): the live episode's packets as two tools.

  robodojo_start()             -> the first observation packet (packet JSON, then the camera views as images)
  robodojo_execute(<decision>) -> the decision goes to the episode's runtime; the result is the next packet, or the
                                  runtime's error text for an invalid decision (nothing was executed), or the end text

The server's instructions are the frozen prompt byte for byte (they join DSH's system prompt); robodojo_execute's
description and parameter schema are the runtime's decision tool. Nothing here decides anything: every call is one line
to the client's Unix socket (OEH_DSH_SOCKET) and its answer is one line back. Standard library only.

env: OEH_DSH_SOCKET, OEH_DSH_PROMPT (path of the prompt), OEH_DSH_TOOL (path of the tool's JSON)
"""
from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path

START = {"name": "robodojo_start",
         "description": "Start the rollout: returns the first observation packet (packet JSON, then the camera views). "
                        "Call it exactly once.",
         "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}}


def tools(tool: dict) -> list[dict]:
    return [START, {"name": "robodojo_execute", "description": tool["description"], "inputSchema": tool["parameters"]}]


class Client:
    def __init__(self, path: str):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(path)
        self.reader = self.sock.makefile("r", encoding="utf-8")

    def call(self, op: str, arguments: dict) -> list:
        self.sock.sendall((json.dumps({"op": op, "arguments": arguments}) + "\n").encode())
        line = self.reader.readline()
        if not line:
            raise ConnectionError("the episode's runtime closed the bridge")
        return json.loads(line)["content"]


def reply(msg_id, result=None, error=None):
    out = {"jsonrpc": "2.0", "id": msg_id, **({"error": error} if error is not None else {"result": result})}
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()


def main():
    prompt = Path(os.environ["OEH_DSH_PROMPT"]).read_text(encoding="utf-8")
    tool = json.loads(Path(os.environ["OEH_DSH_TOOL"]).read_text(encoding="utf-8"))
    client = Client(os.environ["OEH_DSH_SOCKET"])
    for line in sys.stdin:
        if not line.strip():
            continue
        msg = json.loads(line)
        method, msg_id = msg.get("method"), msg.get("id")
        if msg_id is None:
            continue  # notifications
        if method == "initialize":
            reply(msg_id, {"protocolVersion": msg["params"].get("protocolVersion", "2025-06-18"),
                           "capabilities": {"tools": {"listChanged": False}},
                           "serverInfo": {"name": "oeh-robodojo", "version": "1"}, "instructions": prompt})
        elif method == "tools/list":
            reply(msg_id, {"tools": tools(tool)})
        elif method == "tools/call":
            params = msg.get("params") or {}
            name = params.get("name")
            if name == "robodojo_start":
                reply(msg_id, {"content": client.call("start", {})})
            elif name == "robodojo_execute":
                reply(msg_id, {"content": client.call("execute", params.get("arguments") or {})})
            else:
                reply(msg_id, {"isError": True, "content": [{"type": "text", "text": f"unknown tool {name}"}]})
        elif method == "ping":
            reply(msg_id, {})
        else:
            reply(msg_id, error={"code": -32601, "message": f"method not found: {method}"})


if __name__ == "__main__":
    main()
