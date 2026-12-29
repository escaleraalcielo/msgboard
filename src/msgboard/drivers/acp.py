"""Driver for agents that speak the Agent Client Protocol (ACP) over stdio.

Mistral Vibe (`vibe-acp`) and omp (`omp --mode=acp`) both do. The protocol is
newline-delimited JSON-RPC 2.0 and we are the client: `initialize`, then
`session/new` (or `session/load` to resume an earlier session), then one
`session/prompt` per turn while `session/update` notifications stream the answer
back. When the agent wants to run something it asks `session/request_permission`
and waits for our answer, which a person gives on the board.
"""

import json
import re
import threading
from concurrent.futures import Future

from .base import Driver, PermissionOption, PermissionPrompt, StderrPump, ToolCall, TurnEvents, TurnResult, kill_tree, spawn

CLIP_LIMIT = 200


def content_text(content) -> str:
    """The text inside an ACP content block, however deeply it is nested."""
    if not content:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        if "content" in content:
            return content_text(content["content"])
    if isinstance(content, list):
        return "\n".join(t for t in (content_text(item) for item in content) if t)
    return ""


def clip(text: str, limit: int = CLIP_LIMIT) -> str:
    single = re.sub(r"\s+", " ", text).strip()
    return f"{single[:limit]}…" if len(single) > limit else single


def summarize(value, limit: int = CLIP_LIMIT) -> str | None:
    """One readable line for a tool call's arguments or output."""
    if value is None:
        return None
    if isinstance(value, str):
        return clip(value, limit)
    if isinstance(value, list):
        text = "\n".join(t for t in (content_text(item) for item in value) if t)
        if text:
            return clip(text, limit)
    if isinstance(value, dict):
        bits = []
        for key in ("command", "file_path", "path", "pattern", "url", "query", "description"):
            field = value.get(key)
            if isinstance(field, str) and field.strip():
                bits.append(field.strip())
        if bits:
            return clip(" · ".join(bits), limit)
        if not value:
            return None
    try:
        text = json.dumps(value)
    except (TypeError, ValueError):
        return None
    return None if text in ("", "{}", "[]", "null") else clip(text, limit)


def pick_option(options: list[PermissionOption], preferred_kinds: list[str]) -> PermissionOption | None:
    for kind in preferred_kinds:
        for option in options:
            if option.kind == kind:
                return option
    allow = any(kind.startswith("allow") for kind in preferred_kinds)
    if not allow:
        return None
    for option in options:
        if "allow" in f"{option.option_id} {option.name}".lower():
            return option
    return None


class AcpDriver(Driver):
    kind = "acp"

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
        self.label = "ACP agent"
        self.mode: str | None = None
        self._buffer = ""
        self._next_id = 1
        self._pending: dict[int, Future] = {}
        self._lock = threading.Lock()
        self._events: TurnEvents | None = None
        self._tools: dict[str, ToolCall] = {}
        self._agent_text: list[str] = []
        self._usage: dict = {}
        self._exited = threading.Event()
        self._exit_info = ""
        self._load_supported = False

    # ------------------------------------------------------------- lifecycle

    def start(self) -> None:
        cmd = self.command[0]
        try:
            self.proc = spawn(self.command, self.cwd, self.env)
        except OSError as exc:
            raise RuntimeError(f"cannot start {cmd}: {exc}") from None
        threading.Thread(target=self._read_stdout, daemon=True).start()
        StderrPump(self.proc.stderr, self.context.log).start()
        threading.Thread(target=self._watch_exit, daemon=True).start()

        init = self._request("initialize", {
            "protocolVersion": 1,
            "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False},
            "clientInfo": {"name": "msgboard runner", "version": "1.0.0"},
        }, timeout=120)
        if init.get("error"):
            raise RuntimeError(init["error"].get("message") or "initialize failed")
        result = init.get("result") or {}
        info = result.get("agentInfo") or {}
        self.label = " ".join(str(part) for part in (info.get("title") or info.get("name") or "agent",
                                                    info.get("version")) if part)
        self._load_supported = bool((result.get("agentCapabilities") or {}).get("loadSession"))

        session = None
        resumed = False
        if self.resume_id and self._load_supported:
            loaded = self._request("session/load", {"sessionId": self.resume_id, "cwd": self.cwd,
                                                    "mcpServers": []}, timeout=120)
            if loaded.get("error"):
                self.context.log("warn", f"could not resume session {self.resume_id}: "
                                         f"{loaded['error'].get('message', 'error')}; starting a new one")
            else:
                session = {"sessionId": self.resume_id}
                resumed = True
        if session is None:
            created = self._request("session/new", {"cwd": self.cwd, "mcpServers": []}, timeout=300)
            if created.get("error"):
                raise RuntimeError(created["error"].get("message") or "session/new failed")
            session = created.get("result") or {}

        session_id = session.get("sessionId")
        if not session_id:
            raise RuntimeError("the agent did not return a session id")
        self.session_id = session_id
        self.context.log("info", f"{self.label} · session {session_id}{' (resumed)' if resumed else ''}")
        self.mode = self._choose_mode(session)
        self.context.log("info", f"mode: {self.mode or 'unchanged'}")

    def _choose_mode(self, session: dict) -> str | None:
        """Use the permissive mode when auto-approve is on, the asking mode when it is off.

        Agents disagree about which mode they start in — Vibe starts in `accept-edits`,
        which would run tools without ever asking — so the runner sets it explicitly.
        """
        modes = (session.get("modes") or {})
        options = modes.get("availableModes") or []
        config = next((c for c in session.get("configOptions") or [] if c.get("id") == "mode" or c.get("category") == "mode"), None)
        config_options = (config or {}).get("options") or []
        available = [m.get("id") for m in options if m.get("id")] or [o.get("value") for o in config_options if o.get("value")]
        current = modes.get("currentModeId") or (config or {}).get("currentValue")
        if not available:
            return current
        if self.auto_approve:
            wanted = next((mid for mid in available if re.search(r"auto[-_ ]?approve|bypass|yolo|full", mid, re.I)), None)
        else:
            wanted = next((mid for mid in available if re.fullmatch(r"default|ask|manual|normal|standard", mid, re.I)), None)
            if wanted is None:
                wanted = next((mid for mid in available if re.search(r"ask|default", mid, re.I)), None)
        if not wanted or wanted == current:
            return current
        res = self._request("session/set_mode", {"sessionId": self.session_id, "modeId": wanted}, timeout=60)
        if res.get("error"):
            self.context.log("warn", f"set_mode {wanted} refused: {res['error'].get('message', '')}")
            return current
        return wanted

    def details(self) -> str:
        return f"{self.label} · mode {self.mode}" if self.mode else self.label

    def stop(self) -> None:
        self._exited.set()
        kill_tree(self.proc)
        self.proc = None

    def interrupt(self) -> None:
        self._write({"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": self.session_id}})

    # ------------------------------------------------------------- transport

    def _watch_exit(self) -> None:
        proc = self.proc
        code = proc.wait() if proc is not None else None
        self._exit_info = f"{self.command[0]} exited with code {code}"
        self._exited.set()
        self.context.log("warn", self._exit_info)
        with self._lock:
            pending = list(self._pending.values())
            self._pending.clear()
        for future in pending:
            if not future.done():
                future.set_result({"error": {"message": self._exit_info}})

    def _read_stdout(self) -> None:
        try:
            for line in self.proc.stdout:
                text = line.strip()
                if not text:
                    continue
                try:
                    message = json.loads(text)
                except json.JSONDecodeError:
                    self.context.log("info", f"non-JSON stdout: {text[:200]}")
                    continue
                self._route(message)
        except (OSError, ValueError):
            pass

    def _write(self, message: dict) -> None:
        proc = self.proc
        if proc is None or self._exited.is_set() or proc.stdin is None:
            return
        try:
            proc.stdin.write(json.dumps(message) + "\n")
            proc.stdin.flush()
        except (OSError, ValueError):
            pass

    def _request(self, method: str, params: dict, timeout: float | None = 180) -> dict:
        """Send one JSON-RPC request and wait for its response. `timeout=None` waits for ever."""
        future: Future = Future()
        with self._lock:
            if self._exited.is_set():
                return {"error": {"message": self._exit_info or "the agent process is gone"}}
            request_id = self._next_id
            self._next_id += 1
            self._pending[request_id] = future
        self._write({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            with self._lock:
                self._pending.pop(request_id, None)
            return {"error": {"message": f"timed out waiting for {method}"}}
        finally:
            with self._lock:
                self._pending.pop(request_id, None)

    def _route(self, message: dict) -> None:
        if not isinstance(message, dict):
            return
        method = message.get("method")
        if method is None:
            request_id = message.get("id")
            if request_id is None:
                return
            with self._lock:
                future = self._pending.pop(int(request_id), None)
            if future is not None and not future.done():
                future.set_result(message)
            return
        if method == "session/update":
            self._on_update(message.get("params") or {})
        elif method == "session/request_permission":
            self._on_permission_request(message)
        elif message.get("id") is not None:
            # A capability we never advertised (fs, terminal, …): refuse politely.
            self._write({"jsonrpc": "2.0", "id": message["id"],
                         "error": {"code": -32601, "message": f"unsupported: {method}"}})
        else:
            self.context.log("info", f"ignored notification {method}")

    # ------------------------------------------------------------- turn

    def prompt(self, text: str, events: TurnEvents) -> TurnResult:
        if not self.session_id:
            return TurnResult(ok=False, error="no session started")
        self._events = events
        self._tools = {}
        self._agent_text = []
        self._usage = {}

        response = self._request("session/prompt",
                                 {"sessionId": self.session_id, "prompt": [{"type": "text", "text": text}]},
                                 timeout=None)
        self._events = None
        if response.get("error"):
            return TurnResult(ok=False, error=response["error"].get("message") or "session/prompt failed",
                              tools=list(self._tools.values()))
        result = response.get("result") or {}
        stop_reason = result.get("stopReason") or "end_turn"
        usage = result.get("usage") or self._usage
        return TurnResult(
            ok=stop_reason not in ("cancelled", "refusal"),
            text="".join(self._agent_text).strip(),
            stop_reason=stop_reason,
            error="cancelled" if stop_reason == "cancelled" else None,
            usage={k: v for k, v in (("input_tokens", usage.get("inputTokens")),
                                     ("output_tokens", usage.get("outputTokens")),
                                     ("total_tokens", usage.get("totalTokens"))) if v is not None},
            tools=list(self._tools.values()),
        )

    def _on_update(self, params: dict) -> None:
        update = params.get("update") or {}
        events = self._events
        kind = update.get("sessionUpdate")
        if kind == "agent_message_chunk":
            chunk = content_text(update.get("content"))
            if chunk:
                self._agent_text.append(chunk)
                if events is not None:
                    events.text(chunk)
        elif kind == "agent_thought_chunk":
            chunk = content_text(update.get("content"))
            if chunk and events is not None:
                events.thought(chunk)
        elif kind in ("tool_call", "tool_call_update"):
            call_id = str(update.get("toolCallId") or f"tool-{len(self._tools)}")
            previous = self._tools.get(call_id)
            call = ToolCall(
                id=call_id,
                name=str(update.get("kind") or (previous.name if previous else "tool")),
                title=update.get("title") or (previous.title if previous else None),
                status=update.get("status") or (previous.status if previous else "in_progress"),
                detail=summarize(update.get("rawInput") if update.get("rawInput") is not None else update.get("content"))
                       or (previous.detail if previous else None),
            )
            self._tools[call_id] = call
            if events is not None:
                events.tool(call)
        elif kind == "usage_update":
            meta = update.get("_meta") or {}
            self._usage = {
                "inputTokens": meta.get("promptTokens", self._usage.get("inputTokens")),
                "outputTokens": meta.get("completionTokens", self._usage.get("outputTokens")),
                "totalTokens": update.get("used", self._usage.get("totalTokens")),
            }

    # ------------------------------------------------------------- permissions

    def _on_permission_request(self, message: dict) -> None:
        params = message.get("params") or {}
        tool = params.get("toolCall") or {}
        raw_options = params.get("options") or []
        # ACP asks for permission by tool call. Some agents (Vibe, for a batch of
        # filesystem effects) send only the call's id and name the effects in each
        # option's `_meta.required_permissions`, so read the question out of those.
        asked = []
        for option in raw_options:
            for permission in ((option.get("_meta") or {}).get("required_permissions") or []):
                label = permission.get("label") if isinstance(permission, dict) else None
                if isinstance(label, str) and label and label not in asked:
                    asked.append(label)
        options = [PermissionOption(str(o.get("optionId")), str(o.get("name") or o.get("optionId")),
                                    str(o.get("kind") or "")) for o in raw_options]
        prompt = PermissionPrompt(
            tool_name=str(tool.get("kind") or ("filesystem" if asked else "tool")),
            tool_title=tool.get("title") or (asked[0] if asked else None),
            detail=summarize(tool.get("rawInput") if tool.get("rawInput") is not None else tool.get("content"))
                   or ("; ".join(asked[:8]) or None),
            options=options,
        )
        chosen: PermissionOption | None
        if self.auto_approve:
            chosen = pick_option(options, ["allow_always", "allow_once"])
            self.context.log("info", f"auto-approved {prompt.tool_title or prompt.tool_name}")
        else:
            option_id = self.context.request_permission(prompt)
            chosen = next((o for o in options if o.option_id == option_id), None)
            if chosen is None:
                chosen = pick_option(options, ["reject_once", "reject_always"])
        self._write({"jsonrpc": "2.0", "id": message.get("id"),
                     "result": {"outcome": {"outcome": "selected", "optionId": chosen.option_id}} if chosen
                     else {"outcome": {"outcome": "cancelled"}}})
