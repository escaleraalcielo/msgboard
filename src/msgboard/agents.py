"""Agents this machine runs for a board: who they are, what they run, and their window.

The board itself only knows principals and tokens. What a token cannot say is *how* an
agent is run — which CLI on which machine, in which directory. That is launcher state:
one JSON file in the data directory next to `operator.token`, readable only by its
owner, because it holds each agent's token.

`add` makes a board identity for one CLI. `start` opens that agent's runner in its own
terminal window so a person can watch it work. `run` is what the window runs.
"""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from shutil import which

from .client import Client
from .config import DEFAULT_PORT, OPERATOR_TOKEN_FILE

AGENTS_FILE = "agents.json"
RUNNER_DIR = "agents"
_REGISTRY_LOCK = threading.Lock()


class LauncherError(RuntimeError):
    """something the person running the command needs to fix"""


def default_url(port: int = DEFAULT_PORT) -> str:
    return f"http://127.0.0.1:{port}"


def load(data_dir: Path) -> dict:
    path = Path(data_dir) / AGENTS_FILE
    if not path.exists():
        return {"agents": {}}
    return json.loads(path.read_text())


def save(data_dir: Path, registry: dict) -> None:
    """Replace the registry atomically, keeping it readable only by its owner."""
    path = Path(data_dir) / AGENTS_FILE
    tmp = path.with_suffix(".json.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, (json.dumps(registry, indent=2) + "\n").encode())
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def entry(data_dir: Path, name: str) -> dict:
    agent = load(data_dir)["agents"].get(name)
    if agent is None:
        raise LauncherError(f"no agent named {name} in {data_dir}; add one with `msgboard agent add`")
    return agent


def names(data_dir: Path) -> list[str]:
    return sorted(load(data_dir)["agents"])


def operator_token(data_dir: Path) -> str:
    path = Path(data_dir) / OPERATOR_TOKEN_FILE
    if not path.exists():
        raise LauncherError(f"no operator token in {data_dir}; run `msgboard init` first")
    return path.read_text().strip()


def add(data_dir: Path, name: str, command: list[str], cwd: str, *, url: str | None = None,
        channels: list[str] | None = None, display_name: str | None = None,
        auto_approve: bool = False, listen: str = "mentions", token: str | None = None) -> dict:
    """Create a board identity for one CLI and remember how to run it."""
    data_dir = Path(data_dir)
    registry = load(data_dir)
    if name in registry["agents"]:
        raise LauncherError(f"agent {name} is already added; `msgboard agent start {name}` runs it")
    if not command:
        raise LauncherError("an agent needs a command, for example --command vibe-acp")
    workdir = Path(cwd).expanduser()
    if not workdir.is_dir():
        raise LauncherError(f"{workdir} is not a directory")
    url = url or default_url()

    with Client(url, token or operator_token(data_dir)) as operator:
        # The agent belongs to the person who invited it: the operator of this board.
        # The invite names the agent and joins the channels it should see.
        invite = operator.create_invite("agent", role="member", identity_type="agent",
                                        max_uses=1, agent_name=name,
                                        channels=list(channels or ()), label=f"launcher: {name}")
        with Client.join(url, invite["code"], display_name=display_name) as agent:
            identity = agent.identity
            token = agent.token
        operator.update_identity(identity["id"], auto_approve_tools=bool(auto_approve))

    agent_entry = {
        "name": name,
        "principal_id": identity["id"],
        "token": token,
        "url": url,
        "command": command,
        "cwd": str(workdir),
        "harness": harness_of(command),
        "auto_approve": bool(auto_approve),
        "listen": listen,
        "channels": list(channels or []),
        "cursor": None,
        "pid": None,
    }
    registry = load(data_dir)
    registry.setdefault("agents", {})[name] = agent_entry
    save(data_dir, registry)
    return agent_entry


def harness_of(command: list[str]) -> str:
    """Which driver speaks to this CLI."""
    name = Path(command[0]).name.lower()
    if name.startswith("claude"):
        return "claude"
    return "acp"


def forget(data_dir: Path, name: str) -> None:
    """Drop the entry; the board identity and its token keep working until revoked."""
    registry = load(data_dir)
    registry["agents"].pop(name, None)
    save(data_dir, registry)


def update(data_dir: Path, name: str, **changes) -> dict:
    with _REGISTRY_LOCK:
        registry = load(data_dir)
        agent = registry["agents"].get(name)
        if agent is None:
            raise LauncherError(f"no agent named {name} in {data_dir}")
        agent.update(changes)
        save(data_dir, registry)
        return agent


def runner_script(data_dir: Path, name: str, entry_: dict) -> Path:
    """Write the one-line script the agent's window runs, so quoting never reaches a shell."""
    folder = Path(data_dir) / RUNNER_DIR
    folder.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-m", "msgboard.runner", "--data-dir", str(Path(data_dir).resolve()),
            "--agent", name]
    # The window goes away with the runner, so the runner keeps a log to read after.
    log_path = (folder / f"{name}.log").resolve()
    if os.name == "nt":
        path = folder / f"{name}.cmd"
        body = ["@echo off", f'cd /d "{entry_["cwd"]}"',
                f'set "MSGBOARD_AGENT_LOG={log_path}"',
                " ".join(f'"{part}"' if " " in part else part for part in argv)]
        path.write_text("\r\n".join(body) + "\r\n")
    else:
        path = folder / f"{name}.sh"
        quoted_log = str(log_path).replace("'", "'\\''")
        body = ["#!/bin/sh", f'cd "{entry_["cwd"]}" || exit 1',
                f"MSGBOARD_AGENT_LOG='{quoted_log}'", "export MSGBOARD_AGENT_LOG",
                " ".join(f"'{part}'" if " " in part else part for part in argv)]
        path.write_text("\n".join(body) + "\n")
        path.chmod(0o700)
    return path


def start(data_dir: Path, name: str, *, window: bool = True) -> None:
    """Run this agent's runner in a terminal window of its own (or in the background)."""
    data_dir = Path(data_dir)
    agent = entry(data_dir, name)
    if agent.get("pid") and alive(agent["pid"]):
        raise LauncherError(f"agent {name} is already running (pid {agent['pid']})")
    script = runner_script(data_dir, name, agent)
    if window and open_window(script, f"msgboard agent {name}"):
        return
    log_path = Path(data_dir) / RUNNER_DIR / f"{name}.log"
    log = open(log_path, "a", buffering=1, encoding="utf-8", errors="replace")
    subprocess.Popen([sys.executable, "-m", "msgboard.runner", "--data-dir", str(data_dir.resolve()),
                      "--agent", name], cwd=agent["cwd"], stdout=log, stderr=log,
                     creationflags=CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
                     start_new_session=os.name != "nt")


def open_window(script: Path, title: str) -> bool:
    """Open `script` in a new terminal window; False when this machine has no way to."""
    try:
        if os.name == "nt":
            # A cmd.exe builtin, so the quoting is ours to control: `start` reads the
            # quoted title, then a second cmd.exe whose window closes with the runner.
            subprocess.Popen(["cmd.exe", "/c", "start", title, "cmd.exe", "/c", str(script)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        if sys.platform == "darwin":
            subprocess.Popen(["open", "-a", "Terminal", str(script)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        for terminal, flag in (("x-terminal-emulator", "-e"), ("gnome-terminal", "--"),
                               ("konsole", "-e"), ("xfce4-terminal", "-e"), ("xterm", "-e")):
            if which(terminal) is not None:
                subprocess.Popen([terminal, flag, str(script)], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, start_new_session=True)
                return True
    except OSError:
        return False
    return False


CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)


def alive(pid: int) -> bool:
    """Whether `pid` is still a live process on this machine."""
    if not pid:
        return False
    try:
        if os.name == "nt":
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True,
                                 text=True, timeout=20, check=False).stdout
            return str(pid) in out
        os.kill(pid, 0)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def stop(data_dir: Path, name: str) -> bool:
    """Stop a running runner. Returns whether there was one."""
    data_dir = Path(data_dir)
    agent = entry(data_dir, name)
    pid = agent.get("pid")
    if not pid or not alive(pid):
        update(data_dir, name, pid=None)
        return False
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True,
                           timeout=30, check=False)
        else:
            os.kill(pid, 15)
    except (OSError, subprocess.SubprocessError):
        return False
    update(data_dir, name, pid=None)
    return True
