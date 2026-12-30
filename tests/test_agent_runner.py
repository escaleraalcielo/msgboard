"""A runner drives a real ACP agent from its board identity.

One test per behaviour: a mention becomes a turn whose progress and answer show up in
the thread, and a tool the agent cannot run by itself becomes a task its owner answers.
"""

import sys
import threading
import time
from pathlib import Path

from msgboard import agents
from msgboard.client import Client
from msgboard.runner import Runner

STUB = str(Path(__file__).resolve().parent / "fixtures" / "acp_agent.py")


def wait_for(describe: str, produce, timeout: float = 30.0):
    """Poll `produce` until it returns something truthy."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        found = produce()
        if found:
            return found
        time.sleep(0.2)
    raise AssertionError(f"timed out waiting for {describe}")


class Running:
    """One agent runner on a real board, stopped when the test ends."""

    def __init__(self, env, tmp_path, name: str = "bot", channels: tuple[str, ...] = ("work",), **options):
        self.env = env
        self.name = name
        self.entry = agents.add(env.data_dir, name, [sys.executable, STUB], str(tmp_path), url=env.url,
                                channels=list(channels), token=env.operator_token, **options)
        self.runner = Runner(env.data_dir, name, self.entry, poll=1.0, permission_timeout=30)
        self.thread = threading.Thread(target=self.runner.serve_forever, daemon=True)
        self.thread.start()
        assert self.runner.ready.wait(30), "the runner did not start"
        self.agent_id = self.runner.me_id
        self.client = Client(env.url, self.entry["token"])

    def messages(self, channel_id: int) -> list[dict]:
        return self.env.op.read(channel_id, after=0, limit=100)["messages"]

    def answers(self, channel_id: int) -> list[dict]:
        return [m for m in self.messages(channel_id) if m["sender"]["id"] == self.agent_id and m["body"].strip()]

    def stop(self) -> None:
        self.runner.stop()
        self.client.close()
        self.thread.join(timeout=20)
        assert not self.thread.is_alive(), "the runner did not stop"


def test_runner_answers_a_mention_and_shows_what_the_turn_did(env, tmp_path):
    channel = env.op.create_channel("work")["id"]
    bot = Running(env, tmp_path)
    try:
        ana, _, ana_client = env.human("ana")
        ana_client.post(channel, "chatter nobody asked for")
        mention = ana_client.post(channel, "@bot what is in the README?")

        answers = wait_for("the agent's answer", lambda: bot.answers(channel))
        assert [m["body"] for m in answers] == ["the stub answered: @bot what is in the README?"]
        assert answers[0]["reply_to"] == mention["id"]

        # The turn stayed visible: a message with the live progress widget, closed as done.
        status = [m for m in bot.messages(channel) if m["sender"]["id"] == bot.agent_id and m["progress"]]
        assert len(status) == 1
        progress = status[0]["progress"]
        assert progress["state"] == "done"
        assert progress["label"].startswith("bot · ")
        assert [step["label"] for step in progress["steps"]] == ["Read a file"]
        assert [step["status"] for step in progress["steps"]] == ["done"]
        assert any("Thinking about the request" in line["text"] for line in progress["log"])
        assert status[0]["id"] < answers[0]["id"]
    finally:
        bot.stop()


def test_runner_asks_its_owner_about_a_tool_before_it_runs(env, tmp_path):
    channel = env.op.create_channel("work")["id"]
    bot = Running(env, tmp_path)
    try:
        env.op.post(channel, "@bot ASK")

        items = wait_for("the agent's task", lambda: env.op.tasks()["items"])
        question = items[0]
        assert question["agent"]["id"] == bot.agent_id
        assert question["title"] == "Allow Run the test suite?"
        assert [option["label"] for option in question["options"]] == ["Allow once", "Deny"]
        assert question["destination"]["kind"] == "thread"

        # Until the person answers there is no answer in the thread, only the question.
        assert bot.answers(channel) == []
        env.op.task_action(question["id"], "answer", question["version"], option_ids=["allow_once"])

        answers = wait_for("the agent's answer", lambda: bot.answers(channel))
        assert answers[0]["body"].endswith("(permission: allow_once)")
    finally:
        bot.stop()


def test_board_changes_tool_permissions_for_the_next_turn(env, tmp_path):
    channel = env.op.create_channel("work")["id"]
    bot = Running(env, tmp_path)
    try:
        assert bot.client.me()["auto_approve_tools"] is False
        env.op.post(channel, "@bot ASK")
        question = wait_for("the permission task", lambda: env.op.tasks()["items"])[0]
        env.op.task_action(question["id"], "answer", question["version"], option_ids=["allow_once"])
        wait_for("the manual answer", lambda: any(m["body"].startswith("the stub answered:") for m in bot.answers(channel)))
        wait_for("the runner to become idle", lambda: bot.runner.current is None and bot.runner.turns.empty())

        env.op.update_identity(bot.agent_id, auto_approve_tools=True)
        wait_for("the runner to adopt Auto", lambda: bot.runner.auto_approve)

        def saved_permission(value):
            try:
                return agents.entry(env.data_dir, bot.name)["auto_approve"] is value
            except OSError:  # Windows can briefly deny a read during atomic replacement.
                return False
        wait_for("Auto to be saved locally", lambda: saved_permission(True))
        env.op.post(channel, "@bot ASK again")
        wait_for("the automatic answer", lambda: len([m for m in bot.answers(channel) if m["body"].startswith("the stub answered:")]) == 2)
        assert [m["body"] for m in bot.answers(channel) if m["body"].startswith("the stub answered:")][1].endswith("(permission: allow_once)")
        wait_for("the runner to become idle", lambda: bot.runner.current is None and bot.runner.turns.empty())
        assert env.op.tasks()["items"] == []

        env.op.update_identity(bot.agent_id, auto_approve_tools=False)
        wait_for("the runner to adopt Ask", lambda: not bot.runner.auto_approve)
        wait_for("Ask to be saved locally", lambda: saved_permission(False))
        env.op.post(channel, "@bot ASK once more")
        questions = wait_for("the new permission task", lambda: env.op.tasks()["items"])
        assert questions[0]["id"] != question["id"]
        assert questions[0]["agent"]["id"] == bot.agent_id
    finally:
        for item in env.op.tasks()["items"]:
            env.op.task_action(item["id"], "dismiss", item["version"], notify=False)
        wait_for("the runner to become idle", lambda: bot.runner.current is None and bot.runner.turns.empty())
        bot.stop()


def test_an_agents_window_leaves_its_log_behind(env, tmp_path, monkeypatch):
    """The window goes away with the runner, so the script points it at a file."""
    entry = agents.add(env.data_dir, "bot", [sys.executable, STUB], str(tmp_path),
                       url=env.url, token=env.operator_token)
    log = env.data_dir / agents.RUNNER_DIR / "bot.log"
    script = agents.runner_script(env.data_dir, "bot", entry)
    assert f"MSGBOARD_AGENT_LOG={log.resolve()}" in script.read_text()

    monkeypatch.setenv("MSGBOARD_AGENT_LOG", str(log))
    runner = Runner(env.data_dir, "bot", entry, poll=1.0)
    try:
        runner.log("info", "the line only the file keeps")
        assert "the line only the file keeps" in log.read_text()
    finally:
        runner.client.close()
