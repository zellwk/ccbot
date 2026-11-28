"""Tests for the reaper: the topic-liveness probe, and closing idle windows.

reopenForumTopic is the one Telegram call that answers truthfully whether a
thread still exists, and it is read for its error rather than its effect. A
wrong reading here kills a live Claude session, so each answer Telegram can
give is pinned to the verdict it produces.

An idle window closes only when no background work would die with it, and
its session must survive in state.json for the topic to resume.
"""

import json
import os
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram.error import BadRequest, RetryAfter

from ccbot import name_sync
from ccbot.config import config
from ccbot.handlers import reap
from ccbot.handlers.reap import _topic_verdict, reap_dead_topics
from ccbot.session import SessionManager
from ccbot.tmux_manager import TmuxWindow

USER = 100
THREAD = 42


class ReopenBot:
    """Answers reopen_forum_topic the way Telegram would for one topic state."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls = 0

    async def reopen_forum_topic(self, chat_id: int, message_thread_id: int) -> bool:
        self.calls += 1
        if self.error:
            raise self.error
        return True


@pytest.mark.asyncio
async def test_deleted_topic_reads_as_gone():
    bot = ReopenBot(BadRequest("Bad Request: TOPIC_ID_INVALID"))
    assert await _topic_verdict(bot, USER, THREAD) == "gone"


@pytest.mark.asyncio
async def test_open_topic_is_kept():
    bot = ReopenBot(BadRequest("Bad Request: TOPIC_NOT_MODIFIED"))
    assert await _topic_verdict(bot, USER, THREAD) == "keep"


@pytest.mark.asyncio
async def test_rate_limit_kills_nothing():
    bot = ReopenBot(RetryAfter(30))
    assert await _topic_verdict(bot, USER, THREAD) == "keep"


@pytest.mark.asyncio
async def test_unrecognised_rejection_kills_nothing():
    bot = ReopenBot(BadRequest("Bad Request: CHAT_ADMIN_REQUIRED"))
    assert await _topic_verdict(bot, USER, THREAD) == "keep"


@pytest.mark.asyncio
async def test_success_means_the_topic_was_closed():
    bot = ReopenBot()
    assert await _topic_verdict(bot, USER, THREAD) == "closed"


@pytest.mark.asyncio
async def test_probe_asks_once_per_thread():
    bot = ReopenBot(BadRequest("Bad Request: TOPIC_ID_INVALID"))
    await _topic_verdict(bot, USER, THREAD)
    assert bot.calls == 1


WINDOW = "@7"
SESSION_ID = "cdbd9863-b484-4c65-acbf-3bdc1bc68c61"
PANE_PID = 90504
IDLE_TIMEOUT = 3600.0

# Copied from a real transcript: one finished turn, nothing in the background.
FINISHED_TURN = [
    {
        "type": "user",
        "timestamp": "2026-11-28T01:00:00.000Z",
        "message": {"role": "user", "content": "check the servers"},
    },
    {
        "type": "assistant",
        "timestamp": "2026-11-28T01:00:05.000Z",
        "message": {
            "role": "assistant",
            "content": [{"type": "text", "text": "All three servers are up."}],
        },
    },
]

BACKGROUND_BASH_LAUNCH = {
    "type": "user",
    "timestamp": "2026-11-28T01:00:03.000Z",
    "toolUseResult": {"stdout": "", "stderr": "", "backgroundTaskId": "btdxyvmod"},
    "message": {
        "role": "user",
        "content": [
            {
                "tool_use_id": "toolu_01TfcgZBsA1Mc6kYDVCbghbS",
                "type": "tool_result",
                "content": "Command running in background with ID: btdxyvmod.",
            }
        ],
    },
}

BACKGROUND_SHELL = (
    85580,
    PANE_PID,
    "/bin/zsh -c source /Users/zellwk/.claude/shell-snapshots/snapshot-zsh-1.sh",
)


class IdleWindow:
    """One bound window whose transcript was last written long ago."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.cwd = str(tmp_path / "project")
        Path(self.cwd).mkdir()
        monkeypatch.setattr(config, "state_file", tmp_path / "state.json")
        monkeypatch.setattr(config, "claude_projects_path", tmp_path / "projects")
        monkeypatch.setattr(config, "tmux_idle_timeout_seconds", IDLE_TIMEOUT)

        self.sm = SessionManager()
        ws = self.sm.get_window_state(WINDOW)
        ws.session_id = SESSION_ID
        ws.cwd = self.cwd
        ws.window_name = "Server check"
        ws.auto_named = True
        self.sm.bind_thread(USER, THREAD, WINDOW)
        monkeypatch.setattr(reap, "session_manager", self.sm)

        self.tmux = MagicMock()
        self.tmux.list_windows = AsyncMock(
            return_value=[TmuxWindow(WINDOW, "Server check", self.cwd)]
        )
        self.tmux.capture_pane = AsyncMock(return_value="❯ \n")
        self.tmux.get_pane_pid = AsyncMock(return_value=PANE_PID)
        self.tmux.find_window_by_id = AsyncMock(return_value=None)
        self.tmux.kill_window = AsyncMock(return_value=True)
        monkeypatch.setattr(reap, "tmux_manager", self.tmux)

        self.processes = [(PANE_PID, 856, "claude --agent shiz")]
        monkeypatch.setattr(reap, "get_processes", AsyncMock(side_effect=self.ps))

        self.bot = ReopenBot(BadRequest("Bad Request: TOPIC_NOT_MODIFIED"))

    async def ps(self) -> list[tuple[int, int, str]]:
        return self.processes

    def write_transcript(
        self, lines: list[str], idle_seconds: float, session_id: str = SESSION_ID
    ) -> None:
        encoded = self.sm._encode_cwd(self.cwd)
        path = config.claude_projects_path / encoded / f"{session_id}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
        written_at = time.time() - idle_seconds
        os.utime(path, (written_at, written_at))


def records(*entries: dict) -> list[str]:
    return [json.dumps(entry) for entry in entries]


@pytest.fixture
def idle_window(tmp_path, monkeypatch) -> IdleWindow:
    return IdleWindow(tmp_path, monkeypatch)


class TestIdleClose:
    @pytest.mark.asyncio
    async def test_closes_idle_window_and_saves_its_session_and_name(
        self, idle_window: IdleWindow
    ):
        idle_window.write_transcript(records(*FINISHED_TURN), IDLE_TIMEOUT + 60)

        assert await reap_dead_topics(idle_window.bot) == 1

        idle_window.tmux.kill_window.assert_called_once_with(WINDOW)
        assert idle_window.sm.get_window_for_thread(USER, THREAD) is None
        restarted = SessionManager()
        saved = restarted.get_saved_session(THREAD)
        assert saved is not None
        assert (saved.user_id, saved.session_id, saved.cwd) == (
            USER,
            SESSION_ID,
            idle_window.cwd,
        )
        chat_id = restarted.resolve_chat_id(USER, THREAD)
        assert restarted.get_topic_name(chat_id, THREAD) == "Server check"

    @pytest.mark.asyncio
    async def test_keeps_window_idle_less_than_timeout(self, idle_window: IdleWindow):
        idle_window.write_transcript(records(*FINISHED_TURN), IDLE_TIMEOUT - 60)

        assert await reap_dead_topics(idle_window.bot) == 0
        idle_window.tmux.kill_window.assert_not_called()

    @pytest.mark.asyncio
    async def test_keeps_window_mid_turn(
        self, idle_window: IdleWindow, sample_pane_status_line: str
    ):
        idle_window.write_transcript(records(*FINISHED_TURN), IDLE_TIMEOUT + 60)
        idle_window.tmux.capture_pane = AsyncMock(return_value=sample_pane_status_line)

        assert await reap_dead_topics(idle_window.bot) == 0
        idle_window.tmux.kill_window.assert_not_called()

    @pytest.mark.asyncio
    async def test_keeps_window_with_background_task(self, idle_window: IdleWindow):
        idle_window.write_transcript(
            records(*FINISHED_TURN, BACKGROUND_BASH_LAUNCH), IDLE_TIMEOUT + 60
        )

        assert await reap_dead_topics(idle_window.bot) == 0
        idle_window.tmux.kill_window.assert_not_called()
        assert idle_window.sm.get_window_for_thread(USER, THREAD) == WINDOW

    @pytest.mark.asyncio
    async def test_keeps_window_with_background_shell(self, idle_window: IdleWindow):
        idle_window.write_transcript(records(*FINISHED_TURN), IDLE_TIMEOUT + 60)
        idle_window.processes.append(BACKGROUND_SHELL)

        assert await reap_dead_topics(idle_window.bot) == 0
        idle_window.tmux.kill_window.assert_not_called()

    @pytest.mark.asyncio
    async def test_keeps_window_whose_transcript_cannot_be_parsed(
        self, idle_window: IdleWindow
    ):
        idle_window.write_transcript(
            [*records(*FINISHED_TURN), '{"type": "assistant", "mess'],
            IDLE_TIMEOUT + 60,
        )

        assert await reap_dead_topics(idle_window.bot) == 0
        idle_window.tmux.kill_window.assert_not_called()

    @pytest.mark.asyncio
    async def test_keeps_window_showing_a_permission_prompt(
        self, idle_window: IdleWindow, sample_pane_permission: str
    ):
        idle_window.write_transcript(records(*FINISHED_TURN), IDLE_TIMEOUT + 60)
        idle_window.tmux.capture_pane = AsyncMock(return_value=sample_pane_permission)

        assert await reap_dead_topics(idle_window.bot) == 0
        idle_window.tmux.kill_window.assert_not_called()

    @pytest.mark.asyncio
    async def test_keeps_window_with_a_rename_waiting(
        self, idle_window: IdleWindow, monkeypatch
    ):
        idle_window.write_transcript(records(*FINISHED_TURN), IDLE_TIMEOUT + 60)
        monkeypatch.setitem(name_sync._pending_renames, WINDOW, "Deploy check")

        assert await reap_dead_topics(idle_window.bot) == 0
        idle_window.tmux.kill_window.assert_not_called()

    @pytest.mark.asyncio
    async def test_malformed_record_keeps_window_and_pass_goes_on(
        self, idle_window: IdleWindow
    ):
        wakeup_without_timestamp = {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_01AmUjSjBroDxuxvpay9SooM",
                        "name": "ScheduleWakeup",
                        "input": {"delaySeconds": 1800, "prompt": "Daily job"},
                    }
                ],
            },
        }
        idle_window.write_transcript(
            records(*FINISHED_TURN, wakeup_without_timestamp), IDLE_TIMEOUT + 60
        )

        # Sets up a second idle window, listed after the malformed one
        next_session_id = "0f8b2c1e-5d4a-4b3c-9e2f-1a2b3c4d5e6f"
        next_window = idle_window.sm.get_window_state("@8")
        next_window.session_id = next_session_id
        next_window.cwd = idle_window.cwd
        idle_window.sm.bind_thread(USER, THREAD + 1, "@8")
        idle_window.write_transcript(
            records(*FINISHED_TURN), IDLE_TIMEOUT + 60, session_id=next_session_id
        )
        idle_window.tmux.list_windows = AsyncMock(
            return_value=[
                TmuxWindow(WINDOW, "Server check", idle_window.cwd),
                TmuxWindow("@8", "Deploy check", idle_window.cwd),
            ]
        )

        assert await reap_dead_topics(idle_window.bot) == 1
        idle_window.tmux.kill_window.assert_called_once_with("@8")
