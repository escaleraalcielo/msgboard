"""One agent: a real CLI process on this machine, driven from its place on the board.

The board knows an agent only as a principal with a token. This runner is what makes
that principal *do* things. It follows the agent's activity — mentions, DMs and replies
in its threads — and turns each of those into one prompt for the CLI in
`msgboard agent add`. Everything the CLI does comes back to the board:

- while a turn runs, a message carries the live progress widget: the tool calls as
  steps, the agent's thinking as log lines, its answer so far as the text;
- when the turn ends, the answer is posted as a reply in the same thread;
- when the agent wants to run something, the question goes to its owner's task list,
  where only a person can answer it, and the answer comes back as the agent's choice.

Run it in its own window with `msgboard agent start <name>`, and watch the same
conversation in the board's web interface.
"""

import argparse
import os
import queue
import re
import signal
import socket
import sys
import threading
import time
from pathlib import Path

from . import agents
from .client import BoardError, Client
from .drivers.acp import AcpDriver
from .drivers.base import PermissionPrompt, SessionContext, ToolCall, TurnEvents, TurnResult

STEP_STATUS = {"in_progress": "active", "pending": "pending", "completed": "done", "failed": "done"}
LABEL_LIMIT = 120
DETAIL_LIMIT = 200
MAX_STEPS = 20
MAX_LOG_LINES = 20
TEXT_PREVIEW = 2000
STOP_WORDS = ("!stop", "/stop")


def one_line(text: str | None, limit: int) -> str:
    single = re.sub(r"\s+", " ", text or "").strip()
    return single[:limit]


def seconds_text(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds:.1f}s"
    if seconds < 60:
        return f"{seconds:.0f}s"
    return f"{seconds // 60:.0f}m {seconds % 60:.0f}s"


def usage_text(usage: dict) -> str:
    """A short line about what the turn cost, when the agent reports it."""
    parts = []
    if usage.get("total_tokens"):
        parts.append(f"{usage['total_tokens']} tokens")
    elif usage.get("input_tokens") or usage.get("output_tokens"):
        parts.append(f"{usage.get('input_tokens', 0)} in, {usage.get('output_tokens', 0)} out")
    return " · ".join(parts)


def option_id_for(text: str) -> str:
    """A task option id the board accepts, whatever the agent called its option."""
    cleaned = re.sub(r"[^A-Za-z0-9_.:-]", "_", text) or "option"
    return cleaned[:128]


def match_option(body: str, options: list[dict]) -> str | None:
    """Which option a person picked, from the answer the board posted for us."""
    for option in sorted(options, key=lambda o: len(o["label"]), reverse=True):
        if option["label"] and option["label"] in body:
            return option["id"]
    lowered = body.lower()
    if any(word in lowered for word in ("allow", "approve", "yes", "ok", "sure", "go ahead")):
        allow = next((o for o in options if o["id"].startswith("allow")), None)
        if allow is not None:
            return allow["id"]
    return None


class Turn(TurnEvents):
    """One message answered: the status message it lives on, its answer, its questions."""

    def __init__(self, runner, message: dict):
        self.runner = runner
        self.message = message
        self.channel_id = message["channel_id"]
        self.dm = runner.channel_kind(self.channel_id) == "dm"
        self.reply_to = None if self.dm else message["id"]
        self.thread_root = message.get("thread_id") or message["id"]
        self.status_id: int | None = None
        self.steps: list[dict] = []
        self.step_ids: list[str] = []
        self.log_lines: list[str] = []
        self.answer: list[str] = []
        self.thinking = ""
        self.started = time.time()
        self.last_flush = 0.0
        self.questions = 0

    # --------------------------------------------------------------- progress

    def ensure_status(self) -> int:
        """Post the message the live progress widget lives on, once."""
        if self.status_id is not None:
            return self.status_id
        posted = self.runner.client.post(
            self.channel_id, "", reply_to=self.reply_to,
            request_id=f"{self.runner.name}-turn-{self.message['id']}",
            progress={"state": "running", "label": f"{self.runner.name} is working"},
        )
        self.status_id = posted["id"]
        return self.status_id

    def flush(self, *, state: str = "running", label: str | None = None, detail: str | None = None,
              force: bool = False) -> None:
        now = time.time()
        if not force and now - self.last_flush < 1.0:
            return
        self.last_flush = now
        text = "".join(self.answer).strip()
        try:
            self.runner.client.set_progress(
                self.ensure_status(), state=state,
                label=one_line(label, LABEL_LIMIT) or f"{self.runner.name} is working",
                detail=one_line(detail, DETAIL_LIMIT) or None, steps=self.steps or None,
                log=self.log_lines[-MAX_LOG_LINES:] or None,
                text=text[-TEXT_PREVIEW:] or None,
            )
        except (BoardError, OSError) as exc:
            self.runner.log("warn", f"could not update progress: {exc}")

    def log_line(self, text: str) -> None:
        line = one_line(text, 240)
        if line:
            self.log_lines.append(line)
            self.flush(detail=None)

    # ------------------------------------------------------------ driver events

    def thought(self, chunk: str) -> None:
        self.thinking += chunk
        while "\n" in self.thinking:
            line, self.thinking = self.thinking.split("\n", 1)
            self.log_line(line)
        if len(self.thinking) > 200:
            self.log_line(self.thinking)
            self.thinking = ""

    def text(self, chunk: str) -> None:
        self.answer.append(chunk)
        self.flush()

    def tool(self, call: ToolCall) -> None:
        label = one_line(call.title or call.name or "tool", 120)
        status = STEP_STATUS.get(call.status, "active")
        if call.id in self.step_ids:
            self.steps[self.step_ids.index(call.id)].update(label=label, status=status)
        else:
            self.steps.append({"label": label, "status": status})
            self.step_ids.append(call.id)
            while len(self.steps) > MAX_STEPS:
                self.steps.pop(0)
                self.step_ids.pop(0)
        self.flush(label=f"{self.runner.name}: {label}", detail=one_line(call.detail or "", 200) or None,
                   force=True)

    # ------------------------------------------------------------- permissions

    def current_step(self) -> str | None:
        """What the agent is doing right now, for a question it did not name itself."""
        for step in reversed(self.steps):
            if step["status"] == "active":
                return step["label"]
        return self.steps[-1]["label"] if self.steps else None

    def request_permission(self, prompt: PermissionPrompt) -> str | None:
        """Turn a request from the agent into a task its owner answers on the board."""
        runner = self.runner
        if not prompt.options:
            return None
        self.questions += 1
        status_id = self.ensure_status()
        ids = {option_id_for(o.option_id): o.option_id for o in prompt.options}
        options = [{"id": option_id_for(o.option_id), "label": o.name or o.option_id} for o in prompt.options]
        # Not every agent names what it is asking about: some send only a tool call
        # id. The step it is on says it just as well.
        asked = prompt.tool_title or self.current_step() or prompt.tool_name or "this"
        title = f"Allow {one_line(asked, 200)}?"
        runner.log("info", f"permission asked: {title} [{prompt.tool_name}] "
                           f"options {[(o.option_id, o.kind) for o in prompt.options]}")
        where = f"#{runner.channel_name(self.channel_id)}" if not self.dm else "your DM"
        description = "\n".join(part for part in (
            prompt.detail or "",
            f"{runner.name} asked while answering a message in {where}.",
        ) if part)
        key = f"{runner.name}-permission-{status_id}-{self.questions}"
        runner.begin_permission(self.thread_root)
        try:
            item = runner.client.put_task(key, title, description=description,
                                          channel_id=self.channel_id, anchor_id=status_id,
                                          options=options)
            self.flush(label=f"{runner.name} needs a decision", detail=f"task: {title}", force=True)
            item = runner.wait_for_task(item)
            if item is None:
                return None
            answer = item.get("answer") or {}
            runner.end_permission(item.get("answer_message_id"))
            if item.get("closed_reason") != "answered":
                return None
            chosen = match_option(answer.get("body") or "", options)
            runner.log("info", f"permission: {title} [{prompt.tool_name}] → "
                               f"{answer.get('body', '').strip() or 'no answer'}")
            return ids.get(chosen) if chosen else None
        finally:
            runner.clear_permission(self.thread_root)

    # ------------------------------------------------------------------ prompt

    def prompt_text(self) -> str:
        sender = self.message.get("sender") or {}
        who = sender.get("display_name") or sender.get("external_id") or "someone"
        where = "a DM" if self.dm else f"#{self.runner.channel_name(self.channel_id)}"
        body = (self.message.get("body") or "").strip()
        return f"{who} wrote in {where}:\n\n{body}"

    def execute(self) -> None:
        runner = self.runner
        runner.log("info", f"turn for message {self.message['id']}: {one_line(self.message.get('body', ''), 120)}")
        finished = runner.driver.prompt(self.prompt_text(), self)
        elapsed = time.time() - self.started
        if self.thinking.strip():
            self.log_line(self.thinking)
            self.thinking = ""
        self.finish(finished, elapsed)

    def finish(self, result: TurnResult, elapsed: float) -> None:
        runner = self.runner
        state = "done" if result.ok else ("cancelled" if result.error == "cancelled" else "failed")
        detail = usage_text(result.usage) or (None if result.ok else one_line(result.error or "", 200))
        if self.status_id is not None:
            try:
                runner.client.set_progress(self.status_id, state=state,
                                           label=f"{runner.name} · {seconds_text(elapsed)}", detail=detail,
                                           steps=self.steps or None, text=None,
                                           log=self.log_lines[-MAX_LOG_LINES:] or None)
            except (BoardError, OSError) as exc:
                runner.log("warn", f"could not close the progress widget: {exc}")
        text = result.text.strip()
        if text:
            runner.post_answer(self.channel_id, text, self.reply_to, f"{runner.name}-answer-{self.message['id']}")
        elif not result.ok and result.error != "cancelled":
            runner.post_answer(self.channel_id, f"The turn failed: {one_line(result.error or 'no answer', 300)}",
                               self.reply_to, f"{runner.name}-failed-{self.message['id']}")


class Runner(SessionContext):
    """The agent's presence on this machine: its board connection and its CLI."""

    def __init__(self, data_dir: Path, name: str, entry: dict, *, poll: float = 25.0,
                 permission_timeout: float = 300.0):
        self.data_dir = Path(data_dir)
        self.name = name
        self.entry = entry
        self.poll = poll
        self.permission_timeout = permission_timeout
        self.auto_approve = bool(entry.get("auto_approve"))
        self._permission_changed = False
        self.client = Client(entry["url"], entry["token"], timeout=60)
        self.me = self.client.me()
        self.me_id = self.me["id"]
        self.listen = entry.get("listen") or "mentions"
        self.driver = None
        self.turns: queue.Queue = queue.Queue()
        self.current: Turn | None = None
        self.stopping = threading.Event()
        self.ready = threading.Event()
        self._channel_kinds: dict[int, str] = {}
        self._channel_names: dict[int, str] = {}
        self._permission_lock = threading.Lock()
        self._permission_root: int | None = None
        self._held: list[dict] = []
        self._cursor = entry.get("cursor")
        # Set by the launcher script: the window closes with the runner, so it keeps a log.
        log_path = os.environ.get("MSGBOARD_AGENT_LOG")
        self.log_path = Path(log_path) if log_path else None

    # ---------------------------------------------------------------- logging

    def log(self, level: str, text: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {level:<5} {text}"
        print(line, flush=True)
        if self.log_path is None:
            return
        try:
            with open(self.log_path, "a", encoding="utf-8", errors="replace") as fh:
                fh.write(line + "\n")
        except OSError:
            pass

    # ------------------------------------------------------------------ board

    def channel_kind(self, channel_id: int) -> str:
        if channel_id not in self._channel_kinds:
            self.refresh_channels()
        return self._channel_kinds.get(channel_id, "channel")

    def channel_name(self, channel_id: int) -> str:
        if channel_id not in self._channel_names:
            self.refresh_channels()
        return self._channel_names.get(channel_id, f"channel-{channel_id}")

    def refresh_channels(self) -> None:
        for channel in self.client.list_channels():
            self._channel_kinds[channel["id"]] = channel.get("kind") or "channel"
            self._channel_names[channel["id"]] = channel.get("name") or str(channel["id"])

    def post_answer(self, channel_id: int, body: str, reply_to: int | None, request_id: str) -> dict | None:
        try:
            return self.client.post(channel_id, body, reply_to=reply_to, request_id=request_id)
        except (BoardError, OSError) as exc:
            self.log("error", f"could not post the answer: {exc}")
            return None

    # ------------------------------------------------------------- permissions

    def sync_permissions(self, *, initialize: bool = False) -> None:
        """Adopt the board's tool-approval setting; seed it once for older launchers."""
        try:
            configured = self.client.me().get("auto_approve_tools")
        except (BoardError, OSError) as exc:
            self.log("warn", f"could not read tool permissions: {exc}")
            return
        if configured is None:
            if not initialize:
                return
            try:
                with Client(self.entry["url"], agents.operator_token(self.data_dir)) as operator:
                    configured = operator.update_identity(
                        self.me_id, auto_approve_tools=self.auto_approve)["auto_approve_tools"]
            except (BoardError, OSError, agents.LauncherError) as exc:
                self.log("warn", f"could not initialize tool permissions: {exc}")
                return
        want = bool(configured)
        if want == self.auto_approve:
            return
        self.auto_approve = want
        self.entry["auto_approve"] = want
        try:
            agents.update(self.data_dir, self.name, auto_approve=want)
        except (OSError, agents.LauncherError) as exc:
            self.log("warn", f"could not save tool permissions: {exc}")
        if self.driver is not None:
            # Restart between turns: Claude's permission mode is a process flag,
            # and a permission question already in flight must keep its answer path.
            self._permission_changed = True
        self.log("info", f"tool permissions: {'auto' if want else 'ask'}")

    def begin_permission(self, thread_root: int) -> None:
        with self._permission_lock:
            self._permission_root = thread_root
            self._held = []

    def clear_permission(self, thread_root: int) -> None:
        with self._permission_lock:
            if self._permission_root == thread_root:
                self._permission_root = None

    def end_permission(self, answer_message_id: int | None) -> None:
        """Let held messages through, minus the message that answered the task."""
        with self._permission_lock:
            self._permission_root = None
            held, self._held = self._held, []
        for message in held:
            if message["id"] != answer_message_id:
                self.turns.put(message)

    def wait_for_task(self, item: dict) -> dict | None:
        """Poll a task until the person answers, dismisses it or the wait runs out."""
        deadline = time.time() + self.permission_timeout
        while time.time() < deadline and not self.stopping.is_set():
            try:
                item = self.client.task(item["id"])
            except (BoardError, OSError) as exc:
                self.log("warn", f"could not read the task: {exc}")
                return None
            if item["state"] == "closed":
                return item
            time.sleep(1.5)
        try:
            item = self.client.task(item["id"])
            if item["state"] == "open":
                self.client.task_action(item["id"], "dismiss", item["version"], notify=False)
        except (BoardError, OSError) as exc:
            self.log("warn", f"could not dismiss the timed-out task: {exc}")
        self.log("warn", "no answer in time; treating it as a refusal")
        return None

    # ------------------------------------------------------------------ driver

    def build_driver(self):
        command = list(self.entry["command"])
        if self.entry.get("harness") == "claude":
            from .drivers.claude import ClaudeDriver
            return ClaudeDriver(command, self.entry["cwd"], self, auto_approve=self.auto_approve,
                                session_id=self.entry.get("session_id"))
        return AcpDriver(command, self.entry["cwd"], self, auto_approve=self.auto_approve,
                         session_id=self.entry.get("session_id"))

    def request_permission(self, prompt: PermissionPrompt) -> str | None:
        turn = self.current
        if turn is None:
            return None
        return turn.request_permission(prompt)

    # ------------------------------------------------------------------- turns

    def thread_root(self, message: dict) -> int:
        return message.get("thread_id") or message["id"]

    def wants_turn(self, message: dict) -> bool:
        sender = message.get("sender") or {}
        if sender.get("id") == self.me_id or sender.get("disabled"):
            return False
        reason = message.get("reason")
        if sender.get("identity_type") != "user":
            return reason == "mention" and self.listen != "nobody"
        if reason in ("mention", "dm", "reply"):
            return True
        return self.listen == "all"

    def dispatch(self, message: dict) -> None:
        if not self.wants_turn(message):
            return
        body = (message.get("body") or "").strip()
        if body in STOP_WORDS:
            self.log("info", "stop requested")
            if self.driver is not None:
                self.driver.interrupt()
            return
        with self._permission_lock:
            if self._permission_root is not None and self.thread_root(message) == self._permission_root:
                self._held.append(message)
                return
        self.turns.put(message)

    def turn_loop(self) -> None:
        while not self.stopping.is_set():
            message = self.turns.get()
            if message is None:
                return
            turn = Turn(self, message)
            self.current = turn
            try:
                if self._permission_changed:
                    self.log("info", "restarting the CLI to apply tool permissions")
                    self.entry["session_id"] = getattr(self.driver, "session_id", None)
                    self.driver.stop()
                    self.driver = self.build_driver()
                    self.driver.start()
                    self._permission_changed = False
                    try:
                        agents.update(self.data_dir, self.name,
                                      session_id=getattr(self.driver, "session_id", None))
                    except (OSError, agents.LauncherError):
                        pass
                    self.client.set_runtime(harness=Path(self.entry["command"][0]).name,
                                            host=socket.gethostname(), notes=self.driver.details()[:280])
                turn.execute()
            except Exception as exc:  # one bad turn must not end the agent
                self.log("error", f"turn failed: {exc!r}")
                if turn.status_id is not None:
                    try:
                        self.client.set_progress(turn.status_id, state="failed", label=f"{self.name} · error",
                                                 detail=one_line(str(exc), 200))
                    except Exception:
                        pass
            finally:
                self.current = None

    # ------------------------------------------------------------------ cursor

    def save_cursor(self, cursor: int | None) -> None:
        if cursor is None or cursor == self._cursor:
            return
        self._cursor = cursor
        try:
            agents.update(self.data_dir, self.name, cursor=cursor)
        except (OSError, agents.LauncherError) as exc:
            self.log("warn", f"could not save the cursor: {exc}")

    # -------------------------------------------------------------------- loop

    def serve_forever(self) -> int:
        self.log("info", f"{self.name} joins the board as {self.me['external_id']} (id {self.me_id})")
        # Say who owns this runner before the CLI answers, so `agent list` and a
        # second `agent start` see it straight away.
        try:
            agents.update(self.data_dir, self.name, pid=os.getpid())
        except (OSError, agents.LauncherError):
            pass
        self.sync_permissions(initialize=True)
        self.driver = self.build_driver()
        self.driver.start()
        self.log("info", self.driver.details())
        try:
            agents.update(self.data_dir, self.name, session_id=getattr(self.driver, "session_id", None))
        except (OSError, agents.LauncherError):
            pass
        try:
            self.client.set_runtime(harness=Path(self.entry["command"][0]).name, host=socket.gethostname(),
                                    notes=self.driver.details()[:280])
        except (BoardError, OSError) as exc:
            self.log("warn", f"could not announce my runtime: {exc}")

        worker = threading.Thread(target=self.turn_loop, daemon=True)
        worker.start()
        self.ready.set()
        try:
            self.activity_loop()
        finally:
            self.stopping.set()
            self.turns.put(None)
            if self.driver is not None:
                self.driver.stop()
            self.client.close()
            try:
                agents.update(self.data_dir, self.name, pid=None)
            except (OSError, agents.LauncherError):
                pass
        return 0

    def activity_loop(self) -> None:
        cursor = self._cursor
        if cursor is None:
            cursor = self.client.activity_page(limit=1, channels="joined")["next_cursor"]
        self.log("info", f"listening from cursor {cursor}")
        while not self.stopping.is_set():
            self.sync_permissions()
            page = self.client.activity_page(cursor, wait=self.poll, channels="joined")
            for message in page["messages"]:
                try:
                    self.dispatch(message)
                except (BoardError, OSError) as exc:
                    self.log("warn", f"could not handle message {message.get('id')}: {exc}")
            cursor = page["next_cursor"]
            self.save_cursor(cursor)

    def stop(self) -> None:
        self.stopping.set()
        if self.driver is not None:
            self.driver.interrupt()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="run one board agent in this process")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--poll", type=float, default=25.0, help="seconds to hold the activity long-poll")
    parser.add_argument("--permission-timeout", type=float, default=300.0,
                        help="seconds to wait for a person to answer a permission task")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir).expanduser()
    try:
        entry = agents.entry(data_dir, args.agent)
    except agents.LauncherError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    runner = Runner(data_dir, args.agent, entry, poll=args.poll,
                    permission_timeout=args.permission_timeout)

    def on_signal(signum, frame):
        runner.log("info", "stopping")
        runner.stop()

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, on_signal)
            except (ValueError, OSError):
                pass

    try:
        return runner.serve_forever()
    except KeyboardInterrupt:
        return 0
    except BoardError as exc:
        print(f"error: the board refused us: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
