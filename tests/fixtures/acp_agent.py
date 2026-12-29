"""A tiny Agent Client Protocol agent, for testing the runner without a real CLI.

It speaks newline-delimited JSON-RPC 2.0 on stdin/stdout, answers `initialize`,
`session/new` and `session/prompt`, streams a thought, one tool call and an answer,
and — when the prompt contains ASK — asks for permission and reports what came back.
"""

import json
import sys


def send(message: dict) -> None:
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def notify(session_id: str, update: dict) -> None:
    send({"jsonrpc": "2.0", "method": "session/update",
          "params": {"sessionId": session_id, "update": update}})


def text_chunk(kind: str, text: str) -> dict:
    return {"sessionUpdate": kind, "content": {"type": "text", "text": text}}


def ask_permission(request_id: int, session_id: str) -> str:
    """Ask for permission and wait for the runner's answer, skipping anything else."""
    send({"jsonrpc": "2.0", "id": request_id, "method": "session/request_permission", "params": {
        "sessionId": session_id,
        "toolCall": {"toolCallId": "call-1", "title": "Run the test suite", "kind": "execute"},
        "options": [
            {"optionId": "allow_once", "name": "Allow once", "kind": "allow_once"},
            {"optionId": "reject_once", "name": "Deny", "kind": "reject_once"},
        ],
    }})
    for line in sys.stdin:
        message = json.loads(line)
        if message.get("id") == request_id:
            outcome = (message.get("result") or {}).get("outcome") or {}
            return outcome.get("optionId") or "cancelled"
    return "cancelled"


def main() -> int:
    session_id = "stub-session"
    next_id = 1000
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        message = json.loads(line)
        method = message.get("method")
        request_id = message.get("id")

        if method == "initialize":
            send({"jsonrpc": "2.0", "id": request_id, "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "acp-agent", "title": "Stub ACP Agent", "version": "0.1"},
                "agentCapabilities": {"loadSession": False},
            }})
        elif method == "session/new":
            send({"jsonrpc": "2.0", "id": request_id, "result": {
                "sessionId": session_id,
                "modes": {"currentModeId": "ask",
                          "availableModes": [{"id": "ask", "name": "Ask"},
                                             {"id": "auto-approve", "name": "Auto"}]},
            }})
        elif method == "session/set_mode":
            send({"jsonrpc": "2.0", "id": request_id, "result": {}})
        elif method == "session/prompt":
            prompt = "".join(part.get("text", "") for part in message["params"]["prompt"])
            notify(session_id, text_chunk("agent_thought_chunk", "Thinking about the request.\n"))
            notify(session_id, {"sessionUpdate": "tool_call", "toolCallId": "call-1", "title": "Read a file",
                                "kind": "read_file", "status": "in_progress",
                                "rawInput": {"file_path": "README.md"}})
            chosen = ""
            if "ASK" in prompt:
                next_id += 1
                chosen = ask_permission(next_id, session_id)
            notify(session_id, {"sessionUpdate": "tool_call_update", "toolCallId": "call-1",
                                "status": "completed"})
            answer = f"the stub answered: {prompt.splitlines()[-1].strip()}"
            if chosen:
                answer += f" (permission: {chosen})"
            notify(session_id, text_chunk("agent_message_chunk", answer))
            notify(session_id, {"sessionUpdate": "usage_update", "used": 42, "size": 1000,
                                "_meta": {"promptTokens": 30, "completionTokens": 12}})
            send({"jsonrpc": "2.0", "id": request_id,
                  "result": {"stopReason": "end_turn",
                             "usage": {"inputTokens": 30, "outputTokens": 12, "totalTokens": 42}}})
        elif request_id is not None:
            send({"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": "unsupported"}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
