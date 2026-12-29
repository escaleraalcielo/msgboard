"""What a driver is: one CLI coding agent that can be handed a turn.

A driver owns one child process (`vibe-acp`, `omp --mode=acp`, `claude`, …). It starts
the process once, then takes one prompt per turn while streaming what happens back
through `TurnEvents`. The agent's place on the board — its name, its token, its
channel — belongs to the runner that creates the driver, not to the driver itself.
"""

import os
import signal
import subprocess
import threading
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    """One tool call the agent made, as shown beside the turn."""

    id: str
    name: str
    title: str | None = None
    status: str = "in_progress"
    detail: str | None = None


@dataclass
class PermissionOption:
    option_id: str
    name: str
    kind: str = ""


@dataclass
class PermissionPrompt:
    """A question from the agent that only a person may answer."""

    tool_name: str
    tool_title: str | None = None
    detail: str | None = None
    options: list[PermissionOption] = field(default_factory=list)


@dataclass
class TurnResult:
    ok: bool
    text: str = ""
    stop_reason: str | None = None
    error: str | None = None
    usage: dict = field(default_factory=dict)
    tools: list[ToolCall] = field(default_factory=list)


class TurnEvents:
    """What a driver reports while a turn runs. The runner says where each goes."""

    def text(self, chunk: str) -> None:
        pass

    def thought(self, chunk: str) -> None:
        pass

    def tool(self, call: ToolCall) -> None:
        pass


class SessionContext:
    """Everything a driver needs from the runner that owns it."""

    auto_approve: bool = False

    def log(self, level: str, text: str) -> None:
        pass

    def request_permission(self, prompt: PermissionPrompt) -> str | None:
        """Ask the person on the board. Returns the chosen `option_id`, or None for no."""
        return None


class Driver:
    """A started CLI agent. `prompt` blocks for the length of one turn."""

    kind = "driver"

    def start(self) -> None:
        raise NotImplementedError

    def prompt(self, text: str, events: TurnEvents) -> TurnResult:
        raise NotImplementedError

    def interrupt(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def details(self) -> str:
        """One line naming the agent, for its board profile."""
        return self.kind


def kill_tree(proc: subprocess.Popen | None) -> None:
    """Stop a child and everything it started; CLI agents spawn their own children."""
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           capture_output=True, timeout=20, check=False)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def spawn(command: list[str], cwd: str, env: dict[str, str] | None = None) -> subprocess.Popen:
    """Start a CLI agent talking over pipes, in its own process group."""
    merged = {**os.environ, **(env or {})}
    kwargs: dict = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0) | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(
        command, cwd=cwd, env=merged, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1,
        **kwargs,
    )


class StderrPump(threading.Thread):
    """Copy a child's stderr to the runner's log, one trimmed line at a time."""

    def __init__(self, stream, log):
        super().__init__(daemon=True)
        self._stream = stream
        self._log = log

    def run(self) -> None:
        try:
            for line in self._stream:
                text = line.strip()
                if text:
                    self._log("info", f"stderr: {text[:400]}")
        except (OSError, ValueError):
            pass
