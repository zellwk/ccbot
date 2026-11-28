"""Keep each topic and its Claude Code session under one name.

The name moves both ways:
  - Topic follows session. A session gets its name from Claude Code's
    session-title hook, ``/rename`` or ``claude --name``, each of which writes a
    ``custom-title`` line to the transcript. The session monitor reports that
    line, and follow_session_name() renames the bound topic and tmux window.
  - Session follows topic. A rename made in Telegram reaches the session as a
    typed ``/rename <name>`` (follow_topic_name). The command is typed only
    while Claude idles at its prompt. Until then it waits in
    ``_pending_renames``, and the status poller sends it on a later tick
    (send_session_rename).

A fresh session in a named topic starts with that name (get_session_name),
so the hook leaves it alone.

A placeholder name ("New chat") never moves to the session. It only marks a
topic that has no name yet.

Key functions: follow_session_name(), follow_topic_name(), send_session_rename(),
has_pending_rename().
"""

import logging

from telegram import Bot

from .config import config
from .rename_echo import expect_rename_echo
from .session import session_manager
from .terminal_parser import is_idle_at_prompt
from .tmux_manager import tmux_manager

logger = logging.getLogger(__name__)

# window_id -> name its session takes once the pane is idle
_pending_renames: dict[str, str] = {}


def is_placeholder(name: str) -> bool:
    """True when a topic name carries no meaning yet (e.g. 'New chat')."""
    return name.strip().lower() in config.placeholder_topic_names


def get_session_name(topic_name: str | None) -> str | None:
    """Return the name a session takes from its topic, or None for a placeholder."""
    if not topic_name or is_placeholder(topic_name):
        return None
    return topic_name


async def follow_session_name(bot: Bot, session_id: str, name: str) -> None:
    """Rename each topic bound to this session, and its window, to the session's name.

    A topic that already carries the name is left alone. That covers a rename
    made in Telegram, whose ``/rename`` comes back as the same name, and the
    repeats Claude Code writes of a name it already has.
    """
    for user_id, window_id, thread_id in await session_manager.find_users_for_session(
        session_id
    ):
        if session_manager.get_display_name(window_id) == name:
            continue

        # Renames the topic, and marks the service message as the bot's own
        chat_id = session_manager.resolve_chat_id(user_id, thread_id)
        await bot.edit_forum_topic(
            chat_id=chat_id, message_thread_id=thread_id, name=name
        )
        expect_rename_echo(chat_id, thread_id, name)

        # Records the name here, since a private chat sends no edited update
        session_manager.set_topic_name(chat_id, thread_id, name)

        # Renames the tmux window to match
        await tmux_manager.rename_window(window_id, name)
        session_manager.update_display_name(window_id, name)
        session_manager.mark_auto_named(window_id, True)
        logger.info(
            "Topic follows session: '%s' (window=%s, user=%d, thread=%d)",
            name,
            window_id,
            user_id,
            thread_id,
        )


async def follow_topic_name(window_id: str, name: str) -> None:
    """Rename the window's session to a name given to its topic.

    A newer name replaces one still waiting for the pane to go idle.
    """
    if is_placeholder(name):
        return
    _pending_renames[window_id] = name
    pane_text = await tmux_manager.capture_pane(window_id)
    await send_session_rename(window_id, pane_text)


def has_pending_rename(window_id: str) -> bool:
    """Report whether the window's session still waits to take a topic rename."""
    return window_id in _pending_renames


async def send_session_rename(window_id: str, pane_text: str | None) -> None:
    """Type the window's waiting ``/rename`` when its pane shows Claude idle."""
    if window_id not in _pending_renames:
        return
    if not pane_text or not is_idle_at_prompt(pane_text):
        return

    # Drops the entry before the send, so a second caller can't repeat it
    name = _pending_renames.pop(window_id)
    await tmux_manager.send_keys(window_id, f"/rename {name}")
    logger.info("Session follows topic: '%s' (window=%s)", name, window_id)
