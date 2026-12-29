"""Driver for Claude Code, which has no ACP server: it streams JSON over stdio.

    claude -p --input-format stream-json --output-format stream-json --verbose
           --include-partial-messages [--resume <session>] --permission-mode <mode>

We write one `{"type": "user"}` line per turn and read until `{"type": "result"}`.
Claude prints nothing until the first message arrives, so the session id is picked
up from whichever event carries it rather than from a startup handshake.
"""

import json
import re
import threading
from concurrent.futures import Future

from .acp import summarize
from .base import Driver, PermissionOption, PermissionPrompt, StderrPump, ToolCall, TurnEvents, TurnResult, kill_tree, spawn

UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)


class ClaudeDriver(Driver):
    kind = "claude-json"

    def __init__(self, command: list[str], cwd: str, context, *, auto_approve: bool = False,
                 session_id: str | None = None, env: dict[str, str] | None = None):
        self.command = command
        self.cwd = cwd
        self.context = context
        self.auto_approve = auto_approve
        self.resume_id = session_id
        self.env = env
        self.proc = None
        self.session_id: str | None = None
        self.model = ""
        self.resumed = False
        self._events: TurnEvents | None = None
        self._turn: Future | None = None
        self._tools: dict[str, ToolCall] = {}
        self._agent_text: list[str] = []
        self._saw_text_delta = False
        self._saw_thought_delta = False
        self._exited = True
        self._lock = threading.Lock()

    # ------------------------------------------------------------- lifecycle

    def _claude_args(self) -> list[str]:
        args = ["-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                "--include-partial-messages", "--permission-mode",
                "bypassPermissions" if self.auto_approve else "manual"]
        if self.auto_approve:
            args.append("--allow-dangerously-skip-permissions")
        else:
            # Without this Claude answers permission prompts itself in `--print`
            # mode and lets the tool through; with it the question comes back as
            # a `can_use_tool` control request, which a person can answer.
            args.extend(["--permission-prompts", "host"])
        return args

    def start(self) -> None:
        wanted = self.resume_id if self.resume_id and UUID.match(self.resume_id) else None
        self._boot(wanted)
        self.resumed = bool(wanted)
        self.session_id = wanted

    def _boot(self, resume_id: str | None) -> None:
        cmd = self.command[0]
        args = [*self.command[1:], *self._claude_args()]
        if resume_id:
            args.extend(["--resume", resume_id])
        try:
            self.proc = spawn([cmd, *args], self.cwd, self.env)
        except OSError as exc:
            raise RuntimeError(f"cannot start {cmd}: {exc}") from None
        self._exited = False
        threading.Thread(target=self._read_stdout, daemon=True).start()
        StderrPump(self.proc.stderr, self.context.log).start()
        threading.Thread(target=self._watch_exit, daemon=True).start()

    def _watch_exit(self) -> None:
        proc = self.proc
        code = proc.wait() if proc is not None else None
        self._exited = True
        exit_info = f"{self.command[0]} exited with code {code}"
        self.context.log("warn", exit_info)
        self._fail_turn(exit_info)

    def _fail_turn(self, message: str) -> None:
        with self._lock:
            future, self._turn = self._turn, None
        if future is not None and not future.done():
            future.set_result({"type": "result", "is_error": True, "result": message, "stop_reason": None})

    def details(self) -> str:
        return " · ".join(part for part in ("Claude Code", self.model or None,
                                            "bypassPermissions" if self.auto_approve else "manual") if part)

    def stop(self) -> None:
        self._exited = True
        kill_tree(self.proc)
        self.proc = None

    def interrupt(self) -> None:
        self._write({"type": "control_request", "request_id": "interrupt-1",
                     "request": {"subtype": "interrupt"}})

    # ------------------------------------------------------------- transport

    def _write(self, message: dict) -> None:
        proc = self.proc
        if proc is None or self._exited or proc.stdin is None:
            return
        try:
            proc.stdin.write(json.dumps(message) + "\n")
            proc.stdin.flush()
        except (OSError, ValueError):
            pass

    def _read_stdout(self) -> None:
        try:
            for line in self.proc.stdout:
                text = line.strip()
                if not text:
                    continue
                try:
                    event = json.loads(text)
                except json.JSONDecodeError:
                    self.context.log("info", f"non-JSON stdout: {text[:200]}")
                    continue
                self._route(event)
        except (OSError, ValueError):
            pass

    def _route(self, event: dict) -> None:
        session_id = event.get("session_id")
        if session_id and session_id != self.session_id:
            self.session_id = session_id
            self.context.log("info", f"session {session_id}")
        kind = event.get("type")
        if kind == "control_request":
            self._on_control_request(event)
        elif kind == "stream_event":
            self._on_stream_event(event)
        elif kind == "assistant":
            self._on_assistant(event)
        elif kind == "user":
            self._on_tool_results(event)
        elif kind == "result":
            with self._lock:
                future, self._turn = self._turn, None
            if future is not None and not future.done():
                future.set_result(event)

    # ------------------------------------------------------------- events

    def _on_stream_event(self, event: dict) -> None:
        inner = event.get("event") or {}
        delta = inner.get("delta") or {}
        events = self._events
        if inner.get("type") == "content_block_delta":
            if delta.get("type") == "text_delta" and delta.get("text"):
                self._saw_text_delta = True
                self._agent_text.append(delta["text"])
                if events is not None:
                    events.text(delta["text"])
            elif delta.get("type") == "thinking_delta" and delta.get("thinking"):
                self._saw_thought_delta = True
                if events is not None:
                    events.thought(delta["thinking"])
        elif inner.get("type") == "content_block_start":
            block = inner.get("content_block") or {}
            if block.get("type") == "tool_use":
                call = ToolCall(id=str(block.get("id") or f"tool-{len(self._tools)}"),
                                name=str(block.get("name") or "tool"), title=block.get("name"),
                                status="in_progress")
                self._tools[call.id] = call
                if events is not None:
                    events.tool(call)

    def _on_assistant(self, event: dict) -> None:
        message = event.get("message") or {}
        if message.get("model"):
            self.model = message["model"]
        events = self._events
        for block in message.get("content") or []:
            kind = block.get("type")
            if kind == "text" and block.get("text") and not self._saw_text_delta:
                self._agent_text.append(block["text"])
                if events is not None:
                    events.text(block["text"])
            elif kind == "thinking" and block.get("thinking") and not self._saw_thought_delta:
                if events is not None:
                    events.thought(block["thinking"])
            elif kind == "tool_use":
                call_id = str(block.get("id") or f"tool-{len(self._tools)}")
                if call_id in self._tools:
                    continue
                call = ToolCall(id=call_id, name=str(block.get("name") or "tool"), title=block.get("name"),
                                status="in_progress", detail=summarize(block.get("input")))
                self._tools[call_id] = call
                if events is not None:
                    events.tool(call)

    def _on_tool_results(self, event: dict) -> None:
        message = event.get("message") or {}
        events = self._events
        for block in message.get("content") or []:
            if block.get("type") != "tool_result" or not block.get("tool_use_id"):
                continue
            previous = self._tools.get(block["tool_use_id"])
            if previous is None:
                continue
            call = ToolCall(id=previous.id, name=previous.name, title=previous.title,
                            status="failed" if block.get("is_error") else "completed", detail=previous.detail)
            self._tools[call.id] = call
            if events is not None:
                events.tool(call)

    def _on_control_request(self, event: dict) -> None:
        request_id = event.get("request_id")
        if not request_id:
            return
        request = event.get("request") or {}
        if request.get("subtype") == "can_use_tool":
            tool_name = str(request.get("tool_name") or "tool")
            allow = self.auto_approve
            if not allow:
                options = [PermissionOption("allow", "Allow", "allow_once"),
                           PermissionOption("deny", "Deny", "reject_once")]
                choice = self.context.request_permission(PermissionPrompt(
                    tool_name=tool_name, tool_title=tool_name, detail=summarize(request.get("input")),
                    options=options))
                allow = choice == "allow"
            self._write({"type": "control_response", "response": {
                "subtype": "success", "request_id": request_id,
                "response": {"behavior": "allow", "updatedInput": request.get("input") or {}} if allow
                else {"behavior": "deny", "message": "Denied on the board"}}})
            return
        self._write({"type": "control_response",
                     "response": {"subtype": "success", "request_id": request_id, "response": {}}})

    # ------------------------------------------------------------- turn

    def _run_turn(self, text: str) -> Future:
        future: Future = Future()
        with self._lock:
            self._turn = future
        self._write({"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": text}]},
                     "parent_tool_use_id": None})
        return future

    def _await(self, future: Future) -> dict:
        while not future.done():
            try:
                return future.result(timeout=0.5)
            except TimeoutError:
                continue
        return future.result()

    def prompt(self, text: str, events: TurnEvents) -> TurnResult:
        self._events = events
        self._saw_text_delta = False
        self._saw_thought_delta = False
        self._tools = {}
        self._agent_text = []
        if self._exited:
            return TurnResult(ok=False, error="claude is not running")

        result = self._settle(self._await(self._run_turn(text)))
        if not result.ok and self.resumed:
            # A resume Claude no longer has shows up as an error on the first
            # turn: start a clean session and try the same message once more.
            self.context.log("warn", "could not resume the previous session; starting a fresh one")
            self.resumed = False
            self.stop()
            self._boot(None)
            self.session_id = None
            result = self._settle(self._await(self._run_turn(text)))
        self._events = None
        return result

    def _settle(self, event: dict) -> TurnResult:
        failed = bool(event.get("is_error"))
        message = event.get("result") if isinstance(event.get("result"), str) else ""
        if message and not failed and not self._saw_text_delta:
            self._agent_text.append(message)
        usage = event.get("usage") or {}
        return TurnResult(
            ok=not failed,
            text="".join(self._agent_text).strip(),
            stop_reason=event.get("stop_reason"),
            error=(message or "turn failed") if failed else None,
            usage={k: v for k, v in (("input_tokens", usage.get("input_tokens")),
                                     ("output_tokens", usage.get("output_tokens"))) if v is not None},
            tools=list(self._tools.values()),
        )
