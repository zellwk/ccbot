"""Tests for name_sync — a topic and its session sharing one name.

The topic follows a name the session gets, unless it already carries it. The
session follows a name given to the topic, through a /rename typed only while
Claude idles at its prompt. A fresh session launches under its topic's name,
unless Telegram picked that name itself.
"""

from types import SimpleNamespace

import pytest
from telegram import ForumTopicCreated

from ccbot import bot, name_sync
from ccbot.session import SessionManager, WindowState

BAR = "─" * 80
IDLE_PANE = (
    "  Two weeks since my last note. What's on today?\n"
    "\n"
    "✻ Cooked for 19s\n"
    "\n" + "─" * 72 + " shiz ──\n"
    "❯ \n" + BAR + "\n"
    "  ⏸ manual mode on · ? for shortcuts · ← for agents\n"
)
BUSY_PANE = IDLE_PANE.replace(
    "✻ Cooked for 19s", "✳ Gitifying… (2m 1s · ↓ 6.5k tokens)"
).replace("? for shortcuts", "esc to interrupt")


class FakeBot:
    def __init__(self) -> None:
        self.renamed: list[tuple[int, str]] = []

    async def edit_forum_topic(self, chat_id: int, message_thread_id: int, name: str):
        self.renamed.append((message_thread_id, name))


class FakeTmux:
    """One pane whose text the test sets, recording what reaches it."""

    def __init__(self) -> None:
        self.pane = IDLE_PANE
        self.typed: list[tuple[str, str]] = []
        self.window_names: dict[str, str] = {}

    async def capture_pane(self, window_id: str) -> str:
        return self.pane

    async def send_keys(self, window_id: str, text: str) -> bool:
        self.typed.append((window_id, text))
        return True

    async def rename_window(self, window_id: str, new_name: str) -> bool:
        self.window_names[window_id] = new_name
        return True


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(SessionManager, "_load_state", lambda self: None)
    monkeypatch.setattr(SessionManager, "_save_state", lambda self: None)
    mgr = SessionManager()
    mgr.window_states["@1"] = WindowState(
        session_id="sid", window_name="ccbot", user_id=1, thread_id=42
    )
    tmux = FakeTmux()
    monkeypatch.setattr(name_sync, "session_manager", mgr)
    monkeypatch.setattr(name_sync, "tmux_manager", tmux)
    monkeypatch.setattr(name_sync, "_pending_renames", {})
    return SimpleNamespace(bot=FakeBot(), mgr=mgr, tmux=tmux)


class TestTopicFollowsSession:
    async def test_new_name_renames_topic_and_window(self, env):
        await name_sync.follow_session_name(env.bot, "sid", "Compare tmux and screen")

        assert env.bot.renamed == [(42, "Compare tmux and screen")]
        assert env.tmux.window_names == {"@1": "Compare tmux and screen"}
        assert env.mgr.get_display_name("@1") == "Compare tmux and screen"

    async def test_new_name_is_recorded_as_the_topic_name(self, env):
        """A private chat sends no edited update for the bot's own rename."""
        env.mgr.set_group_chat_id(1, 42, 1)

        await name_sync.follow_session_name(env.bot, "sid", "Compare tmux and screen")

        assert env.mgr.get_topic_name(1, 42) == "Compare tmux and screen"

    async def test_name_the_topic_already_has_renames_nothing(self, env):
        """A topic renamed in Telegram gets its own name back from /rename."""
        env.mgr.update_display_name("@1", "Compare tmux and screen")

        await name_sync.follow_session_name(env.bot, "sid", "Compare tmux and screen")

        assert env.bot.renamed == []
        assert env.tmux.window_names == {}


class TestSessionFollowsTopic:
    async def test_real_name_types_rename(self, env):
        await name_sync.follow_topic_name("@1", "Tax filing 2026")

        assert env.tmux.typed == [("@1", "/rename Tax filing 2026")]

    async def test_placeholder_types_nothing(self, env):
        await name_sync.follow_topic_name("@1", "New chat")

        assert env.tmux.typed == []

    async def test_busy_pane_waits_until_idle(self, env):
        env.tmux.pane = BUSY_PANE
        await name_sync.follow_topic_name("@1", "Tax filing 2026")
        assert env.tmux.typed == []

        await name_sync.send_session_rename("@1", IDLE_PANE)
        await name_sync.send_session_rename("@1", IDLE_PANE)

        assert env.tmux.typed == [("@1", "/rename Tax filing 2026")]

    async def test_newer_name_replaces_a_waiting_one(self, env):
        env.tmux.pane = BUSY_PANE
        await name_sync.follow_topic_name("@1", "Tax filing")
        await name_sync.follow_topic_name("@1", "Tax filing 2026")

        await name_sync.send_session_rename("@1", IDLE_PANE)

        assert env.tmux.typed == [("@1", "/rename Tax filing 2026")]


class TestGetSessionName:
    def test_placeholder_gives_no_name(self):
        assert name_sync.get_session_name("New chat") is None

    def test_real_name_passes_through(self):
        assert name_sync.get_session_name("Tax filing") == "Tax filing"


def _topic_created(name: str, is_name_implicit: bool | None) -> SimpleNamespace:
    """Build the update for a topic's forum_topic_created service message."""
    message = SimpleNamespace(
        chat_id=1,
        message_thread_id=42,
        forum_topic_created=ForumTopicCreated(
            name=name, icon_color=0x6FB9F0, is_name_implicit=is_name_implicit
        ),
    )
    return SimpleNamespace(message=message, callback_query=None)


class TestTopicCreated:
    @pytest.fixture(autouse=True)
    def bot_session_manager(self, env, monkeypatch):
        monkeypatch.setattr(bot, "session_manager", env.mgr)

    async def test_explicit_name_launches_session_under_it(self, env):
        await bot.topic_created_handler(_topic_created("Tax filing", None), None)

        assert name_sync.get_session_name(env.mgr.get_topic_name(1, 42)) == (
            "Tax filing"
        )

    async def test_implicit_name_launches_session_unnamed(self, env):
        """A private chat names a topic from its first message's start."""
        update = _topic_created("Draft a thre...", True)
        await bot.topic_created_handler(update, None)

        assert env.mgr.get_topic_name(1, 42) is None
        assert name_sync.get_session_name(env.mgr.get_topic_name(1, 42)) is None
