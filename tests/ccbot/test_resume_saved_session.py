"""Tests for resuming a topic's saved session when a message lands in it.

The reaper closes an idle window and leaves its session saved for the topic.
The next message has to reopen that session in the same folder and reach it,
or start fresh and say so when the transcript is gone. Ending the session,
by closing the topic or /unbind, has to forget the saved session too.
"""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import User

from ccbot.bot import NEW_SESSION_FALLBACK_TEXT, text_handler, unbind_command
from ccbot.config import config
from ccbot.handlers.cleanup import end_session
from ccbot.session import SavedSession, SessionManager
from ccbot.tmux_manager import TmuxWindow

USER = 12345
THREAD = 42
SESSION_ID = "cdbd9863-b484-4c65-acbf-3bdc1bc68c61"
NEW_WINDOW = "@9"
CHAT_ID = -100123


class Topic:
    """A topic whose window is gone, with tmux and Telegram stubbed out."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.cwd = str(tmp_path / "project")
        Path(self.cwd).mkdir()
        monkeypatch.setattr(config, "state_file", tmp_path / "state.json")
        monkeypatch.setattr(config, "session_map_file", tmp_path / "session_map.json")
        monkeypatch.setattr(config, "claude_projects_path", tmp_path / "projects")
        self.sm = SessionManager()

        self.window_ids: set[str] = set()
        self.tmux = MagicMock()
        self.tmux.create_window = AsyncMock(side_effect=self.create_window)
        self.tmux.find_window_by_id = AsyncMock(side_effect=self.find_window)
        self.tmux.capture_pane = AsyncMock(return_value="❯ \n")
        self.tmux.send_keys = AsyncMock(return_value=True)
        self.tmux.kill_window = AsyncMock(return_value=True)
        self.reply = AsyncMock()

    async def create_window(
        self, work_dir: str, resume_session_id=None, session_name=None
    ) -> tuple[bool, str, str, str]:
        # Stands in for Claude's SessionStart hook writing session_map.json
        session_id = resume_session_id or "0f8b2c1e-5d4a-4b3c-9e2f-1a2b3c4d5e6f"
        key = f"{config.tmux_session_name}:{NEW_WINDOW}"
        name = session_name or Path(work_dir).name
        entry = {"session_id": session_id, "cwd": work_dir, "window_name": name}
        config.session_map_file.write_text(json.dumps({key: entry}))
        self.window_ids.add(NEW_WINDOW)
        return True, f"Created window '{name}' at {work_dir}", name, NEW_WINDOW

    async def find_window(self, window_id: str) -> TmuxWindow | None:
        if window_id in self.window_ids:
            return TmuxWindow(window_id, "Server check", self.cwd)
        return None

    def save_session(self) -> None:
        self.sm.saved_sessions[str(THREAD)] = SavedSession(
            user_id=USER, session_id=SESSION_ID, cwd=self.cwd
        )

    def name_topic(self) -> None:
        self.sm.set_topic_name(CHAT_ID, THREAD, "Server check")

    def write_transcript(self) -> None:
        encoded = self.sm._encode_cwd(self.cwd)
        path = config.claude_projects_path / encoded / f"{SESSION_ID}.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text('{"type": "user", "message": {"content": "hi"}}\n')

    async def send(self, text: str) -> None:
        update = MagicMock()
        update.effective_user = User(id=USER, first_name="Zell", is_bot=False)
        update.effective_chat.id = CHAT_ID
        update.message.text = text
        update.message.chat.send_action = AsyncMock()
        context = MagicMock()
        context.user_data = {}
        await text_handler(update, context)

    def sent_texts(self) -> list[str]:
        return [
            c.args[1]
            for c in self.tmux.send_keys.call_args_list
            if c.args[0] == NEW_WINDOW
        ]

    def replies(self) -> list[str]:
        return [c.args[1] for c in self.reply.call_args_list]


@pytest.fixture
def topic(tmp_path, monkeypatch):
    topic = Topic(tmp_path, monkeypatch)
    with (
        patch("ccbot.bot.session_manager", topic.sm),
        patch("ccbot.handlers.cleanup.session_manager", topic.sm),
        patch("ccbot.bot.tmux_manager", topic.tmux),
        patch("ccbot.session.tmux_manager", topic.tmux),
        patch("ccbot.handlers.cleanup.tmux_manager", topic.tmux),
        patch("ccbot.bot.safe_reply", topic.reply),
        patch("ccbot.bot.is_user_allowed", return_value=True),
        patch("ccbot.bot._get_thread_id", return_value=THREAD),
        patch("ccbot.bot.enqueue_status_update", AsyncMock()),
    ):
        yield topic


class TestResumeOnMessage:
    @pytest.mark.asyncio
    async def test_message_resumes_saved_session_and_reaches_it(self, topic: Topic):
        topic.save_session()
        topic.name_topic()
        topic.write_transcript()

        await topic.send("are the servers still up?")

        topic.tmux.create_window.assert_called_once_with(
            topic.cwd, resume_session_id=SESSION_ID, session_name="Server check"
        )
        assert topic.sent_texts() == ["are the servers still up?"]
        assert topic.sm.get_window_for_thread(USER, THREAD) == NEW_WINDOW
        assert topic.sm.get_window_state(NEW_WINDOW).session_id == SESSION_ID
        assert topic.sm.get_window_state(NEW_WINDOW).auto_named is True
        assert topic.sm.get_saved_session(THREAD) is None
        assert NEW_SESSION_FALLBACK_TEXT not in topic.replies()

    @pytest.mark.asyncio
    async def test_missing_transcript_starts_fresh_and_says_so(self, topic: Topic):
        topic.save_session()
        topic.name_topic()

        await topic.send("are the servers still up?")

        topic.tmux.create_window.assert_called_once_with(
            topic.cwd, resume_session_id=None, session_name="Server check"
        )
        assert topic.sent_texts() == ["are the servers still up?"]
        assert topic.sm.get_window_for_thread(USER, THREAD) == NEW_WINDOW
        assert topic.replies()[-1] == NEW_SESSION_FALLBACK_TEXT

    @pytest.mark.asyncio
    async def test_binding_to_a_dead_window_resumes_its_session(self, topic: Topic):
        dead = topic.sm.get_window_state("@7")
        dead.session_id = SESSION_ID
        dead.cwd = topic.cwd
        topic.sm.bind_thread(USER, THREAD, "@7", window_name="Server check")
        topic.name_topic()
        topic.write_transcript()

        await topic.send("still there?")

        topic.tmux.create_window.assert_called_once_with(
            topic.cwd, resume_session_id=SESSION_ID, session_name="Server check"
        )
        assert topic.sent_texts() == ["still there?"]
        assert topic.sm.get_window_for_thread(USER, THREAD) == NEW_WINDOW


class TestEndingForgetsSavedSession:
    @pytest.mark.asyncio
    async def test_topic_close_forgets_saved_session(self, topic: Topic):
        topic.save_session()

        await end_session(MagicMock(), THREAD)

        assert topic.sm.get_saved_session(THREAD) is None

    @pytest.mark.asyncio
    async def test_unbind_forgets_saved_session(self, topic: Topic):
        topic.save_session()
        update = MagicMock()
        update.effective_user.id = USER

        await unbind_command(update, MagicMock())

        assert topic.sm.get_saved_session(THREAD) is None
        assert "Topic unbound" in topic.replies()[-1]
