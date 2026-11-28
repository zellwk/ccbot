"""Telegram bot handlers — the main UI layer of CCBot.

Registers all command/callback/message handlers and manages the bot lifecycle.
Each Telegram topic maps 1:1 to a tmux window (Claude session).

Core responsibilities:
  - Command handlers: /start, /history, /screenshot, /esc, /kill, /unbind,
    plus forwarding unknown /commands to Claude Code via tmux.
  - Callback query handler: directory browser, history pagination,
    interactive UI navigation, screenshot refresh.
  - Topic-based routing: each named topic binds to one tmux window.
    Unbound topics trigger the directory browser to create a new session.
    A message sent outside any topic opens one and continues there
    (_open_topic_for_main_chat).
  - Photo handling: photos sent by user are downloaded and forwarded
    to Claude Code as file paths (photo_handler).
  - Voice handling: voice messages are transcribed (locally, or via OpenAI
    when a key is set) and forwarded as text. A failed transcription
    forwards the saved voice file's path instead (voice_handler).
  - Automatic cleanup: closing a topic kills the associated window
    (topic_closed_handler). Unsupported content (stickers, etc.)
    is rejected with a warning (unsupported_content_handler).
  - Names: a topic and its session share one name (name_sync). The topic
    created and edited handlers record each topic's name, and a rename in
    Telegram reaches the session as /rename.
  - Bot lifecycle management: post_init, post_shutdown, create_bot.

Handler modules (in handlers/):
  - callback_data: Callback data constants
  - message_queue: Per-user message queue management
  - message_sender: Safe message sending helpers
  - history: Message history pagination
  - directory_browser: Directory browser UI
  - interactive_ui: Interactive UI handling
  - status_polling: Terminal status polling
  - response_builder: Response message building

Key functions: create_bot(), handle_new_message().
"""

import asyncio
import io
import logging
import re
import time
from pathlib import Path
from typing import Any

from telegram import (
    Bot,
    BotCommand,
    BotCommandScopeAllChatAdministrators,
    BotCommandScopeAllGroupChats,
    BotCommandScopeAllPrivateChats,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputMediaDocument,
    Message,
    Update,
)
from telegram.constants import ChatAction
from telegram.ext import (
    AIORateLimiter,
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from .agent_announce import announce_agent_change
from .config import config
from .handlers.callback_data import (
    CB_ASK_DOWN,
    CB_ASK_ENTER,
    CB_ASK_ESC,
    CB_ASK_LEFT,
    CB_ASK_PICK,
    CB_ASK_REFRESH,
    CB_ASK_RIGHT,
    CB_ASK_SPACE,
    CB_ASK_TAB,
    CB_ASK_UP,
    CB_DIR_CANCEL,
    CB_DIR_CONFIRM,
    CB_DIR_PAGE,
    CB_DIR_SELECT,
    CB_DIR_UP,
    CB_HISTORY_NEXT,
    CB_HISTORY_PREV,
    CB_SESSION_CANCEL,
    CB_SESSION_NEW,
    CB_SESSION_SELECT,
    CB_KEYS_PREFIX,
    CB_SCREENSHOT_REFRESH,
    CB_WIN_BIND,
    CB_WIN_CANCEL,
    CB_WIN_NEW,
)
from .handlers.directory_browser import (
    BROWSE_DIRS_KEY,
    BROWSE_PAGE_KEY,
    BROWSE_PATH_KEY,
    SESSIONS_KEY,
    STATE_BROWSING_DIRECTORY,
    STATE_KEY,
    STATE_SELECTING_SESSION,
    STATE_SELECTING_WINDOW,
    UNBOUND_WINDOWS_KEY,
    build_directory_browser,
    build_session_picker,
    clear_browse_state,
    clear_session_picker_state,
    clear_window_picker_state,
)
from .handlers.cleanup import clear_topic_state, end_session
from .handlers.history import send_history
from .rename_echo import consume_rename_echo
from .handlers.interactive_ui import (
    INTERACTIVE_TOOL_NAMES,
    clear_interactive_mode,
    clear_interactive_msg,
    get_interactive_msg_id,
    get_interactive_window,
    handle_interactive_ui,
    set_interactive_mode,
    settle_interactive_msg,
)
from .handlers.message_queue import (
    clear_status_msg_info,
    enqueue_content_message,
    enqueue_status_update,
    get_message_queue,
    shutdown_workers,
)
from .handlers.message_sender import (
    NO_LINK_PREVIEW,
    safe_edit,
    safe_reply,
    safe_send,
    send_with_fallback,
)
from .markdown_v2 import convert_markdown
from .handlers.response_builder import build_response_parts
from .handlers.reap import reap_loop
from .handlers.status_polling import status_poll_loop
from .scheduler import chain_on_close, forget_closed_topic, scheduled_jobs_loop
from .screenshot import text_to_image
from .session import SavedSession, session_manager
from .token_usage import read_usage
from .name_sync import (
    follow_session_name,
    follow_topic_name,
    get_session_name,
    is_placeholder,
)
from .session_monitor import NewMessage, SessionMonitor
from .terminal_parser import (
    extract_bash_output,
    extract_command_result,
    is_interactive_ui,
)
from .tmux_manager import tmux_manager
from .transcribe import close_client as close_transcribe_client
from .transcribe import transcribe_voice
from .utils import ccbot_dir

logger = logging.getLogger(__name__)

# Session monitor instance
session_monitor: SessionMonitor | None = None

# Status polling task
_status_poll_task: asyncio.Task | None = None

# Scheduled jobs task
_scheduled_jobs_task: asyncio.Task | None = None

# Reaping task
_reap_task: asyncio.Task | None = None

# Claude Code commands shown in bot menu (forwarded via tmux)
CC_COMMANDS: dict[str, str] = {
    "agents": "↗ Manage subagents",
    "autonomous": "↗ Work unattended until an end condition",
    "clear": "↗ Clear conversation history",
    "compact": "↗ Compact conversation context",
    "context": "↗ Show context window usage",
    "cost": "↗ Show token/cost usage",
    "help": "↗ Show Claude Code help",
    "memory": "↗ Edit CLAUDE.md",
    "model": "↗ Switch AI model",
    "recap": "↗ Summarize this session",
    "status": "↗ Show session status",
    "tasks": "↗ List background tasks and subagents",
}


def is_user_allowed(user_id: int | None) -> bool:
    return user_id is not None and config.is_user_allowed(user_id)


def _get_thread_id(update: Update) -> int | None:
    """Extract thread_id from an update, returning None if not in a named topic."""
    msg = update.message or (
        update.callback_query.message if update.callback_query else None
    )
    if msg is None:
        return None
    tid = getattr(msg, "message_thread_id", None)
    if tid is None or tid == 1:
        return None
    return tid


# Placeholder name for a bot-opened topic. The session never takes it, so the
# topic gets the name the session-title hook gives the session instead.
NEW_TOPIC_NAME = "New chat"


async def _open_topic_for_main_chat(
    update: Update, context: ContextTypes.DEFAULT_TYPE, user: Any
) -> tuple[int, Any] | None:
    """Open a topic for a message sent outside one, and mirror the message into it.

    Sharing from another app (the iOS share sheet, say) lands in the main chat,
    which has no window to route to. Bots may create topics in private chats as
    of Bot API 9.3. Returns (thread_id, message to anchor replies on), or None
    if the topic could not be created.
    """
    msg = update.message
    if msg is None:
        return None
    chat_id = msg.chat.id
    try:
        topic = await context.bot.create_forum_topic(
            chat_id=chat_id, name=NEW_TOPIC_NAME
        )
    except Exception as e:
        logger.error("create_forum_topic failed (user=%d): %s", user.id, e)
        return None

    tid = topic.message_thread_id
    logger.info("Main-chat message: opened topic %d (user=%d)", tid, user.id)

    try:
        await context.bot.copy_message(
            chat_id=chat_id,
            from_chat_id=chat_id,
            message_id=msg.message_id,
            message_thread_id=tid,
        )
    except Exception as e:
        logger.warning("Mirroring message into topic %d failed: %s", tid, e)

    anchor = await safe_send(
        context.bot,
        chat_id,
        "Opened a topic for this.",
        message_thread_id=tid,
    )
    return tid, anchor or msg


async def _resolve_window_for_thread(
    context: ContextTypes.DEFAULT_TYPE,
    user: Any,
    thread_id: int,
    pending_text: str,
    reply_to: Any,
) -> str | None:
    """Return the live window bound to this topic, or start one and return None.

    None means the caller is done: a resumed or fresh session now holds
    ``pending_text``. Shared by the text, photo, media and voice handlers so
    every message type enters a topic the same way.
    """
    wid = session_manager.get_window_for_thread(user.id, thread_id)
    if wid is not None and await tmux_manager.find_window_by_id(wid):
        return wid

    if context.user_data is not None:
        context.user_data["_pending_thread_id"] = thread_id
        context.user_data["_pending_thread_text"] = pending_text

    # LOCAL PATCH: resumes the session of a window that's gone. The reaper
    # saves an idle window's session before closing it. A binding to a window
    # that died some other way is saved here, at the first message after.
    if wid is not None:
        session_manager.save_thread_session(user.id, thread_id)
    saved = session_manager.get_saved_session(thread_id)
    if saved:
        await _resume_saved_session(context, user, thread_id, saved, reply_to)
        return None

    # LOCAL PATCH: no window picker, no directory browser, no resume picker. An
    # unbound topic starts a fresh session in ccbot's own cwd. Upstream offers
    # any window with no topic binding, paginates a directory browser, then
    # offers a picker whose labels are each session's first user message —
    # unreadable for bridge sessions. /resume is the way back to an earlier one.
    start_path = str(Path.cwd())
    logger.info(
        "Unbound topic: auto-creating session at %s (user=%d, thread=%d)",
        start_path,
        user.id,
        thread_id,
    )
    await _create_and_bind_window(
        None,
        context,
        user,
        start_path,
        thread_id,
        origin_message=reply_to,
    )
    return None


# LOCAL PATCH: posted when a saved session's transcript is gone.
NEW_SESSION_FALLBACK_TEXT = (
    "I couldn't find this topic's earlier conversation, so I started a new "
    "session. Your message went to it."
)


async def _resume_saved_session(
    context: ContextTypes.DEFAULT_TYPE,
    user: Any,
    thread_id: int,
    saved: SavedSession,
    reply_to: Any,
) -> None:
    """LOCAL PATCH: reopen a topic's saved session and forward the pending message.

    A session whose transcript is gone can't be resumed, so a fresh one starts
    in the same folder and the topic is told. A window that fails to open
    leaves the saved session in place for the next message to retry. Either
    window takes the topic's name from topic_names in _create_and_bind_window.
    """
    transcript_path = session_manager.get_transcript_path(saved.session_id, saved.cwd)
    resume_session_id = saved.session_id if transcript_path else None
    logger.info(
        "Saved session: reopening %s at %s (user=%d, thread=%d, resume=%s)",
        saved.session_id,
        saved.cwd,
        user.id,
        thread_id,
        resume_session_id is not None,
    )
    await _create_and_bind_window(
        None,
        context,
        user,
        saved.cwd,
        thread_id,
        resume_session_id=resume_session_id,
        origin_message=reply_to,
    )

    window_opened = (
        session_manager.get_window_for_thread(user.id, thread_id) is not None
    )
    if window_opened and transcript_path is None:
        await safe_reply(reply_to, NEW_SESSION_FALLBACK_TEXT)


# --- Command handlers ---


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        if update.message:
            await safe_reply(update.message, "You are not authorized to use this bot.")
        return

    clear_browse_state(context.user_data)

    if update.message:
        await safe_reply(
            update.message,
            "🤖 *Claude Code Monitor*\n\n"
            "Each topic is a session. Create a new topic to start.",
        )


async def history_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show message history for the active session or bound thread."""
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return
    if not update.message:
        return

    thread_id = _get_thread_id(update)
    wid = session_manager.resolve_window_for_thread(user.id, thread_id)
    if not wid:
        await safe_reply(update.message, "❌ No session bound to this topic.")
        return

    await send_history(update.message, wid)


async def screenshot_command(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Capture the current tmux pane and send it as an image."""
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return
    if not update.message:
        return

    thread_id = _get_thread_id(update)
    wid = session_manager.resolve_window_for_thread(user.id, thread_id)
    if not wid:
        await safe_reply(update.message, "❌ No session bound to this topic.")
        return

    w = await tmux_manager.find_window_by_id(wid)
    if not w:
        display = session_manager.get_display_name(wid)
        await safe_reply(update.message, f"❌ Window '{display}' no longer exists.")
        return

    text = await tmux_manager.capture_pane(w.window_id, with_ansi=True)
    if not text:
        await safe_reply(update.message, "❌ Failed to capture pane content.")
        return

    png_bytes = await text_to_image(text, with_ansi=True)
    keyboard = _build_screenshot_keyboard(wid)
    await update.message.reply_document(
        document=io.BytesIO(png_bytes),
        filename="screenshot.png",
        reply_markup=keyboard,
    )


async def unbind_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Unbind this topic from its Claude session without killing the window."""
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return
    if not update.message:
        return

    thread_id = _get_thread_id(update)
    if thread_id is None:
        await safe_reply(update.message, "❌ This command only works in a topic.")
        return

    # LOCAL PATCH: a topic whose idle window was closed holds a saved session
    saved = session_manager.get_saved_session(thread_id)
    if saved:
        session_manager.drop_saved_session(thread_id)
        await safe_reply(
            update.message,
            "✅ Topic unbound from its saved session.\n"
            "Send a message to start a fresh session, or /resume to reopen an earlier one.",
        )
        return

    wid = session_manager.get_window_for_thread(user.id, thread_id)
    if not wid:
        await safe_reply(update.message, "❌ No session bound to this topic.")
        return

    display = session_manager.get_display_name(wid)
    session_manager.unbind_thread(user.id, thread_id)
    await clear_topic_state(user.id, thread_id, context.bot, context.user_data)
    # LOCAL PATCH: kill the window. Nothing else cleans up an unbound window,
    # so one left running here could never be reached again.
    await tmux_manager.kill_window(wid)

    await safe_reply(
        update.message,
        f"✅ Topic unbound from window '{display}'.\n"
        "Send a message to start a fresh session, or /resume to reopen an earlier one.",
    )


async def done_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """LOCAL PATCH: end this topic's session and clear the topic away.

    Closing a topic ends the session it held. /done does that and deletes the
    topic too, so a finished thread doesn't have to be tidied up by hand. Like a
    close, it starts the followers of a job that chains on close. Works in any
    topic. A job's next run makes its topic again.
    """
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return
    if not update.message:
        return

    thread_id = _get_thread_id(update)
    if thread_id is None:
        await safe_reply(update.message, "❌ This command only works in a topic.")
        return

    # Read before ending the session, while the thread still resolves.
    chat_id = session_manager.resolve_chat_id(user.id, thread_id)
    await end_session(context.bot, thread_id, context.user_data)
    chain_on_close(context.bot, thread_id)

    try:
        await context.bot.delete_forum_topic(
            chat_id=chat_id, message_thread_id=thread_id
        )
    except Exception:
        logger.exception("/done: deleting topic failed (thread=%d)", thread_id)
        await safe_reply(
            update.message, "❌ Session ended, but the topic could not be deleted."
        )
        return

    logger.info("/done: ended session and deleted topic (thread=%d)", thread_id)


async def resume_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """LOCAL PATCH: rebind this topic to an earlier session in ccbot's cwd.

    Binding a topic no longer offers a session picker, so this is the way back
    to an earlier conversation. The topic's current window is killed first so
    resuming doesn't leave an orphan behind.
    """
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return
    if not update.message:
        return

    thread_id = _get_thread_id(update)
    if thread_id is None:
        await safe_reply(update.message, "❌ This command only works in a topic.")
        return

    start_path = str(Path.cwd())
    sessions = await session_manager.list_sessions_for_directory(start_path)
    if not sessions:
        await safe_reply(update.message, f"❌ No sessions found in {start_path}.")
        return

    # LOCAL PATCH: the topic's saved session goes too, even if the pick is cancelled
    session_manager.drop_saved_session(thread_id)
    wid = session_manager.get_window_for_thread(user.id, thread_id)
    if wid:
        session_manager.unbind_thread(user.id, thread_id)
        await clear_topic_state(user.id, thread_id, context.bot, context.user_data)
        await tmux_manager.kill_window(wid)

    if context.user_data is not None:
        context.user_data[STATE_KEY] = STATE_SELECTING_SESSION
        context.user_data[SESSIONS_KEY] = sessions
        context.user_data["_selected_path"] = start_path
        context.user_data["_pending_thread_id"] = thread_id
        context.user_data.pop("_pending_thread_text", None)

    text, keyboard = build_session_picker(sessions)
    await safe_reply(update.message, text, reply_markup=keyboard)


async def esc_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Send Escape key to interrupt Claude."""
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return
    if not update.message:
        return

    thread_id = _get_thread_id(update)
    wid = session_manager.resolve_window_for_thread(user.id, thread_id)
    if not wid:
        await safe_reply(update.message, "❌ No session bound to this topic.")
        return

    w = await tmux_manager.find_window_by_id(wid)
    if not w:
        display = session_manager.get_display_name(wid)
        await safe_reply(update.message, f"❌ Window '{display}' no longer exists.")
        return

    # Send Escape control character (no enter)
    await tmux_manager.send_keys(w.window_id, "\x1b", enter=False)
    await safe_reply(update.message, "⎋ Sent Escape")


async def usage_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Fetch Claude Code usage stats from TUI and send to Telegram."""
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return
    if not update.message:
        return

    thread_id = _get_thread_id(update)
    wid = session_manager.resolve_window_for_thread(user.id, thread_id)
    if not wid:
        await safe_reply(update.message, "No session bound to this topic.")
        return

    w = await tmux_manager.find_window_by_id(wid)
    if not w:
        await safe_reply(update.message, f"Window '{wid}' no longer exists.")
        return

    # Send /usage command to Claude Code TUI
    await tmux_manager.send_keys(w.window_id, "/usage")
    # Wait for the modal to render
    await asyncio.sleep(2.0)
    # Capture the pane content
    pane_text = await tmux_manager.capture_pane(w.window_id)
    # Dismiss the modal
    await tmux_manager.send_keys(w.window_id, "Escape", enter=False, literal=False)

    if not pane_text:
        await safe_reply(update.message, "Failed to capture usage info.")
        return

    # Try to parse structured usage info
    from .terminal_parser import parse_usage_output

    usage = parse_usage_output(pane_text)
    if usage and usage.parsed_lines:
        text = "\n".join(usage.parsed_lines)
        await safe_reply(update.message, f"```\n{text}\n```")
    else:
        # Fallback: send raw pane capture trimmed
        trimmed = pane_text.strip()
        if len(trimmed) > 3000:
            trimmed = trimmed[:3000] + "\n... (truncated)"
        await safe_reply(update.message, f"```\n{trimmed}\n```")


async def tokens_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Report this topic's token usage, read from the session transcript.

    Unlike /usage this never touches the TUI, so it costs no Claude tokens and
    can't queue keystrokes into a session that is mid-turn.
    """
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return
    if not update.message:
        return

    thread_id = _get_thread_id(update)
    wid = session_manager.resolve_window_for_thread(user.id, thread_id)
    if not wid:
        await safe_reply(update.message, "No session bound to this topic.")
        return

    session_id = session_manager.get_window_state(wid).session_id
    usage = await asyncio.to_thread(read_usage, session_id)
    if not usage:
        await safe_reply(update.message, "No transcript on disk for this session yet.")
        return

    lines = [
        f"context       {usage['context']:>9,}",
        f"output total  {usage['output_total']:>9,}",
        f"turns         {usage['turns']:>9,}",
    ]
    if usage["compactions"]:
        lines.append(f"compactions   {usage['compactions']:>9,}")
    await safe_reply(update.message, "```\n" + "\n".join(lines) + "\n```")


# --- Screenshot keyboard with quick control keys ---

# key_id → (tmux_key, enter, literal)
_KEYS_SEND_MAP: dict[str, tuple[str, bool, bool]] = {
    "up": ("Up", False, False),
    "dn": ("Down", False, False),
    "lt": ("Left", False, False),
    "rt": ("Right", False, False),
    "esc": ("Escape", False, False),
    "ent": ("Enter", False, False),
    "spc": ("Space", False, False),
    "tab": ("Tab", False, False),
    "cc": ("C-c", False, False),
}

# key_id → display label (shown in callback answer toast)
_KEY_LABELS: dict[str, str] = {
    "up": "↑",
    "dn": "↓",
    "lt": "←",
    "rt": "→",
    "esc": "⎋ Esc",
    "ent": "⏎ Enter",
    "spc": "␣ Space",
    "tab": "⇥ Tab",
    "cc": "^C",
}


def _build_screenshot_keyboard(window_id: str) -> InlineKeyboardMarkup:
    """Build inline keyboard for screenshot: control keys + refresh."""

    def btn(label: str, key_id: str) -> InlineKeyboardButton:
        return InlineKeyboardButton(
            label,
            callback_data=f"{CB_KEYS_PREFIX}{key_id}:{window_id}"[:64],
        )

    return InlineKeyboardMarkup(
        [
            [btn("␣ Space", "spc"), btn("↑", "up"), btn("⇥ Tab", "tab")],
            [btn("←", "lt"), btn("↓", "dn"), btn("→", "rt")],
            [btn("⎋ Esc", "esc"), btn("^C", "cc"), btn("⏎ Enter", "ent")],
            [
                InlineKeyboardButton(
                    "🔄 Refresh",
                    callback_data=f"{CB_SCREENSHOT_REFRESH}{window_id}"[:64],
                )
            ],
        ]
    )


async def topic_closed_handler(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Handle topic closure — end the session the topic was holding.

    Starts chained jobs only for a job that chains on close, so closing old
    topics in bulk sets nothing off. A job's closed topic is done with, so its
    next run makes a new one.
    """
    thread_id = _get_thread_id(update)
    if thread_id is None:
        return
    await end_session(context.bot, thread_id, context.user_data)
    chain_on_close(context.bot, thread_id)
    forget_closed_topic(thread_id)


async def topic_created_handler(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Record a new topic's name, so the topic's first session can take it.

    A name Telegram picked itself isn't recorded. A private chat opens a topic
    for a message and names it from the message's start, so the session-title
    hook names the session instead.
    """
    msg = update.message
    if not msg or not msg.forum_topic_created:
        return

    thread_id = _get_thread_id(update)
    if thread_id is None:
        return

    topic = msg.forum_topic_created
    logger.info(
        "Topic created: '%s' (thread=%d, is_name_implicit=%s)",
        topic.name,
        thread_id,
        topic.is_name_implicit,
    )
    if topic.is_name_implicit:
        return
    session_manager.set_topic_name(msg.chat_id, thread_id, topic.name)


async def topic_edited_handler(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Handle topic rename — sync new name to tmux window, session and state."""
    msg = update.message
    if not msg or not msg.forum_topic_edited:
        return

    new_name = msg.forum_topic_edited.name
    if new_name is None:
        # Icon-only change, no rename needed
        return

    thread_id = _get_thread_id(update)
    if thread_id is None:
        return

    # Records every rename, the bot's own included, for the next fresh session
    session_manager.set_topic_name(msg.chat_id, thread_id, new_name)

    # A rename ccbot made itself, to follow the session's name. Telegram posts
    # a service message anyway, so delete it rather than show a rename nobody
    # made. The service message comes from the bot, so this runs before the
    # allowed-user gate.
    if consume_rename_echo(msg.chat_id, thread_id, new_name):
        try:
            await context.bot.delete_message(
                chat_id=msg.chat_id,
                message_id=msg.message_id,
            )
        except Exception as e:  # noqa: BLE001 - a stray notice is not fatal
            logger.debug("Could not delete rename echo: %s", e)
        return

    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return

    wid = session_manager.get_window_for_thread(user.id, thread_id)
    if not wid:
        logger.debug(
            "Topic edited: no binding (user=%d, thread=%d)", user.id, thread_id
        )
        return

    old_name = session_manager.get_display_name(wid)
    await tmux_manager.rename_window(wid, new_name)
    session_manager.update_display_name(wid, new_name)
    # A placeholder leaves the window's launch-time name free to come back
    session_manager.mark_auto_named(wid, not is_placeholder(new_name))
    await follow_topic_name(wid, new_name)
    logger.info(
        "Topic renamed: '%s' -> '%s' (window=%s, user=%d, thread=%d)",
        old_name,
        new_name,
        wid,
        user.id,
        thread_id,
    )


# A bot mention attached to the command word, as in "/rename@ccbot_bot Foo"
_BOT_MENTION_RE = re.compile(r"^(/\w+)@\w+")


async def forward_command_handler(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Forward any non-bot command as a slash command to the active Claude Code session."""
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return
    if not update.message:
        return

    thread_id = _get_thread_id(update)

    # Capture group chat_id for supergroup forum topic routing.
    # Required: Telegram Bot API needs group chat_id (not user_id) to send
    # messages with message_thread_id. Do NOT remove — see session.py docs.
    chat = update.effective_chat
    if chat:
        session_manager.set_group_chat_id(user.id, thread_id, chat.id)

    cmd_text = update.message.text or ""
    # The full text is already a slash command like "/clear" or "/compact foo"
    cc_slash = _BOT_MENTION_RE.sub(r"\1", cmd_text)
    wid = session_manager.resolve_window_for_thread(user.id, thread_id)
    if not wid:
        await safe_reply(update.message, "❌ No session bound to this topic.")
        return

    w = await tmux_manager.find_window_by_id(wid)
    if not w:
        display = session_manager.get_display_name(wid)
        await safe_reply(update.message, f"❌ Window '{display}' no longer exists.")
        return

    display = session_manager.get_display_name(wid)
    logger.info(
        "Forwarding command %s to window %s (user=%d)", cc_slash, display, user.id
    )
    try:
        await update.message.chat.send_action(ChatAction.TYPING)
    except Exception as e:
        logger.warning("send_action(TYPING) failed, continuing to injection: %s", e)
    success, message = await session_manager.send_to_window(wid, cc_slash)
    if success:
        # If /clear command was sent, clear the session association
        # so we can detect the new session after first message
        if cc_slash.strip().lower() == "/clear":
            logger.info("Clearing session for window %s after /clear", display)
            session_manager.clear_window_session(wid)

        # Interactive commands (e.g. /model) render a terminal-based UI
        # with no JSONL tool_use entry.  The status poller already detects
        # interactive UIs every 1s (status_polling.py), so no
        # proactive detection needed here — the poller handles it.
    else:
        await safe_reply(update.message, f"❌ {message}")


async def unsupported_content_handler(
    update: Update,
    _context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """Reply to non-text messages (stickers, video, etc.)."""
    if not update.message:
        return
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return
    logger.debug("Unsupported content from user %d", user.id)
    await safe_reply(
        update.message,
        "⚠ This content can't be forwarded to Claude Code. Text, photos, voice, video, audio and files all work.",
    )


# --- Image directory for incoming photos ---
_IMAGES_DIR = ccbot_dir() / "images"
_IMAGES_DIR.mkdir(parents=True, exist_ok=True)


async def photo_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle photos sent by the user: download and forward path to Claude Code."""
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        if update.message:
            await safe_reply(update.message, "You are not authorized to use this bot.")
        return

    if not update.message or not update.message.photo:
        return

    chat = update.message.chat
    thread_id = _get_thread_id(update)
    reply_to: Any = update.message

    if thread_id is None:
        opened = await _open_topic_for_main_chat(update, context, user)
        if opened is None:
            await safe_reply(
                update.message,
                "❌ Couldn't open a topic for this. Create one and send it there.",
            )
            return
        thread_id, reply_to = opened

    if chat:
        session_manager.set_group_chat_id(user.id, thread_id, chat.id)

    # Download the highest-resolution photo
    photo = update.message.photo[-1]
    tg_file = await photo.get_file()

    # Save to ~/.ccbot/images/<timestamp>_<file_unique_id>.jpg
    filename = f"{int(time.time())}_{photo.file_unique_id}.jpg"
    file_path = _IMAGES_DIR / filename
    await tg_file.download_to_drive(file_path)

    # Build the message to send to Claude Code
    caption = update.message.caption or ""
    if caption:
        text_to_send = f"{caption}\n\n(image attached: {file_path})"
    else:
        text_to_send = f"(image attached: {file_path})"

    wid = await _resolve_window_for_thread(
        context, user, thread_id, text_to_send, reply_to
    )
    if wid is None:
        return

    try:
        await update.message.chat.send_action(ChatAction.TYPING)
    except Exception as e:
        logger.warning("send_action(TYPING) failed, continuing to injection: %s", e)
    clear_status_msg_info(user.id, thread_id)

    success, message = await session_manager.send_to_window(wid, text_to_send)
    if not success:
        await safe_reply(reply_to, f"❌ {message}")
        return

    # Confirm to user — same switch as the user-message echo, since this is
    # only a restatement of what they just did. Failures above still report.
    if config.show_user_messages:
        await safe_reply(reply_to, "📷 Image sent to Claude Code.")


# --- Media directory for incoming video, audio and documents ---
_MEDIA_DIR = ccbot_dir() / "media"
_MEDIA_DIR.mkdir(parents=True, exist_ok=True)

# Telegram hands a bot nothing larger than this, whatever the client uploaded.
_MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024


async def media_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """LOCAL PATCH: save a video, audio file or document and give Claude Code its path.

    Photos already take this route; everything else used to reach the
    unsupported catch-all. The size check runs before the download so an
    oversized file gets an answer it can act on rather than a getFile error.
    """
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        if update.message:
            await safe_reply(update.message, "You are not authorized to use this bot.")
        return

    message = update.message
    if not message:
        return

    attachment = (
        message.video
        or message.video_note
        or message.animation
        or message.audio
        or message.document
    )
    if attachment is None:
        return

    if (attachment.file_size or 0) > _MAX_DOWNLOAD_BYTES:
        await safe_reply(
            message,
            "❌ Telegram caps bot downloads at 20 MB. Put the file on this machine and send me the path instead.",
        )
        return

    thread_id = _get_thread_id(update)
    reply_to: Any = message

    if thread_id is None:
        opened = await _open_topic_for_main_chat(update, context, user)
        if opened is None:
            await safe_reply(
                message,
                "❌ Couldn't open a topic for this. Create one and send it there.",
            )
            return
        thread_id, reply_to = opened

    if message.chat:
        session_manager.set_group_chat_id(user.id, thread_id, message.chat.id)

    # Keeps the sender's own extension, falling back to the one Telegram serves
    tg_file = await attachment.get_file()
    sent_name = getattr(attachment, "file_name", "") or ""
    suffix = Path(sent_name).suffix or Path(tg_file.file_path or "").suffix
    file_path = _MEDIA_DIR / f"{int(time.time())}_{attachment.file_unique_id}{suffix}"
    await tg_file.download_to_drive(file_path)

    # Names the kind so Claude knows what it has been handed
    if message.audio:
        kind = "audio"
    elif message.document:
        kind = "file"
    else:
        kind = "video"

    text_to_send = f"({kind} attached: {file_path})"
    caption = message.caption or ""
    if caption:
        text_to_send = f"{caption}\n\n{text_to_send}"

    wid = await _resolve_window_for_thread(
        context, user, thread_id, text_to_send, reply_to
    )
    if wid is None:
        return

    try:
        await message.chat.send_action(ChatAction.TYPING)
    except Exception as e:
        logger.warning("send_action(TYPING) failed, continuing to injection: %s", e)
    clear_status_msg_info(user.id, thread_id)

    success, detail = await session_manager.send_to_window(wid, text_to_send)
    if not success:
        await safe_reply(reply_to, f"❌ {detail}")
        return

    if config.show_user_messages:
        await safe_reply(reply_to, f"📎 {kind.capitalize()} sent to Claude Code.")


async def voice_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle voice messages: transcribe and forward the text to Claude Code.

    When transcription fails, the voice file is saved to the media directory
    and Claude Code gets its path, so the session can transcribe it instead.
    """
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        if update.message:
            await safe_reply(update.message, "You are not authorized to use this bot.")
        return

    if not update.message or not update.message.voice:
        return

    chat = update.message.chat
    thread_id = _get_thread_id(update)
    reply_to: Any = update.message

    if thread_id is None:
        opened = await _open_topic_for_main_chat(update, context, user)
        if opened is None:
            await safe_reply(
                update.message,
                "❌ Couldn't open a topic for this. Create one and send it there.",
            )
            return
        thread_id, reply_to = opened

    if chat:
        session_manager.set_group_chat_id(user.id, thread_id, chat.id)

    # Download voice as in-memory bytes
    voice = update.message.voice
    voice_file = await voice.get_file()
    ogg_data = bytes(await voice_file.download_as_bytearray())

    # Transcribes, or saves the voice file for Claude to transcribe
    try:
        text = await transcribe_voice(ogg_data)
        confirmation = f'🎤 "{text}"'
    except Exception as e:
        logger.error("Voice transcription failed: %s", e)
        suffix = Path(voice_file.file_path or "").suffix or ".oga"
        file_path = _MEDIA_DIR / f"{int(time.time())}_{voice.file_unique_id}{suffix}"
        file_path.write_bytes(ogg_data)
        text = f"(voice attached: {file_path} — transcription failed, transcribe it yourself)"
        confirmation = (
            "⚠ Couldn't transcribe this voice note. Sent the file to Claude instead."
        )

    wid = await _resolve_window_for_thread(context, user, thread_id, text, reply_to)
    if wid is None:
        return

    try:
        await update.message.chat.send_action(ChatAction.TYPING)
    except Exception as e:
        logger.warning("send_action(TYPING) failed, continuing to injection: %s", e)
    clear_status_msg_info(user.id, thread_id)

    success, message = await session_manager.send_to_window(wid, text)
    if not success:
        await safe_reply(reply_to, f"❌ {message}")
        return

    await safe_reply(reply_to, confirmation)


# Active bash capture tasks: (user_id, thread_id) → asyncio.Task
_bash_capture_tasks: dict[tuple[int, int], asyncio.Task[None]] = {}


def _cancel_bash_capture(user_id: int, thread_id: int) -> None:
    """Cancel any running bash capture for this topic."""
    key = (user_id, thread_id)
    task = _bash_capture_tasks.pop(key, None)
    if task and not task.done():
        task.cancel()


async def _capture_bash_output(
    bot: Bot,
    user_id: int,
    thread_id: int,
    window_id: str,
    command: str,
) -> None:
    """Background task: capture ``!`` bash command output from tmux pane.

    Sends the first captured output as a new message, then edits it
    in-place as more output appears.  Stops after 30 s or when cancelled
    (e.g. user sends a new message, which pushes content down).
    """
    try:
        # Wait for the command to start producing output
        await asyncio.sleep(2.0)

        chat_id = session_manager.resolve_chat_id(user_id, thread_id)
        msg_id: int | None = None
        last_output: str = ""

        for _ in range(30):
            raw = await tmux_manager.capture_pane(window_id)
            if raw is None:
                return

            output = extract_bash_output(raw, command)
            if not output:
                await asyncio.sleep(1.0)
                continue

            # Skip edit if nothing changed
            if output == last_output:
                await asyncio.sleep(1.0)
                continue

            last_output = output

            # Truncate to fit Telegram's 4096-char limit
            if len(output) > 3800:
                output = "… " + output[-3800:]

            if msg_id is None:
                # First capture — send a new message
                sent = await send_with_fallback(
                    bot,
                    chat_id,
                    output,
                    message_thread_id=thread_id,
                )
                if sent:
                    msg_id = sent.message_id
            else:
                # Subsequent captures — edit in place
                try:
                    await bot.edit_message_text(
                        chat_id=chat_id,
                        message_id=msg_id,
                        text=convert_markdown(output),
                        parse_mode="MarkdownV2",
                        link_preview_options=NO_LINK_PREVIEW,
                    )
                except Exception:
                    try:
                        await bot.edit_message_text(
                            chat_id=chat_id,
                            message_id=msg_id,
                            text=output,
                            link_preview_options=NO_LINK_PREVIEW,
                        )
                    except Exception:
                        pass

            await asyncio.sleep(1.0)
    except asyncio.CancelledError:
        return
    finally:
        _bash_capture_tasks.pop((user_id, thread_id), None)


async def text_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        if update.message:
            await safe_reply(update.message, "You are not authorized to use this bot.")
        return

    if not update.message or not update.message.text:
        return

    thread_id = _get_thread_id(update)

    text = update.message.text

    # Ignore text in window picker mode (only for the same thread)
    if context.user_data and context.user_data.get(STATE_KEY) == STATE_SELECTING_WINDOW:
        pending_tid = context.user_data.get("_pending_thread_id")
        if pending_tid == thread_id:
            await safe_reply(
                update.message,
                "Please use the window picker above, or tap Cancel.",
            )
            return
        # Stale picker state from a different thread — clear it
        clear_window_picker_state(context.user_data)
        context.user_data.pop("_pending_thread_id", None)
        context.user_data.pop("_pending_thread_text", None)

    # Ignore text in directory browsing mode (only for the same thread)
    if (
        context.user_data
        and context.user_data.get(STATE_KEY) == STATE_BROWSING_DIRECTORY
    ):
        pending_tid = context.user_data.get("_pending_thread_id")
        if pending_tid == thread_id:
            await safe_reply(
                update.message,
                "Please use the directory browser above, or tap Cancel.",
            )
            return
        # Stale browsing state from a different thread — clear it
        clear_browse_state(context.user_data)
        context.user_data.pop("_pending_thread_id", None)
        context.user_data.pop("_pending_thread_text", None)

    # Ignore text in session picker mode (only for the same thread)
    if (
        context.user_data
        and context.user_data.get(STATE_KEY) == STATE_SELECTING_SESSION
    ):
        pending_tid = context.user_data.get("_pending_thread_id")
        if pending_tid == thread_id:
            await safe_reply(
                update.message,
                "Please use the session picker above, or tap Cancel.",
            )
            return
        # Stale picker state from a different thread — clear it
        clear_session_picker_state(context.user_data)
        context.user_data.pop("_pending_thread_id", None)
        context.user_data.pop("_pending_thread_text", None)
        context.user_data.pop("_selected_path", None)

    reply_to: Any = update.message
    if thread_id is None:
        opened = await _open_topic_for_main_chat(update, context, user)
        if opened is None:
            await safe_reply(
                update.message,
                "❌ Couldn't open a topic for this. Create one and send it there.",
            )
            return
        thread_id, reply_to = opened

    # Capture group chat_id for supergroup forum topic routing.
    # Required: Telegram Bot API needs group chat_id (not user_id) to send
    # messages with message_thread_id. Do NOT remove — see session.py docs.
    chat = update.effective_chat
    if chat:
        session_manager.set_group_chat_id(user.id, thread_id, chat.id)

    wid = await _resolve_window_for_thread(context, user, thread_id, text, reply_to)
    if wid is None:
        return

    # Bound topic — forward to bound window
    # Cosmetic / outbound-Telegram steps below must NEVER abort the handler
    # before the message is injected into tmux. On flaky networks the "typing…"
    # indicator (send_action) and status enqueue time out (telegram.error.TimedOut);
    # since the update offset has already advanced, Telegram won't redeliver, so
    # any exception here silently drops the user's message and forces a resend.
    try:
        await update.message.chat.send_action(ChatAction.TYPING)
    except Exception as e:
        logger.warning("send_action(TYPING) failed, continuing to injection: %s", e)
    try:
        await enqueue_status_update(
            context.bot, user.id, wid, None, thread_id=thread_id
        )
    except Exception as e:
        logger.warning("enqueue_status_update failed, continuing to injection: %s", e)

    # Cancel any running bash capture — new message pushes pane content down
    _cancel_bash_capture(user.id, thread_id)

    # Check for pending interactive UI before sending text.
    # This catches UIs (permission prompts, etc.) that status polling might have missed.
    # capture_pane is a local tmux call, but handle_interactive_ui hits the network —
    # isolate the whole block so a failure can't prevent the injection below.
    try:
        pane_text = await tmux_manager.capture_pane(wid)
        if pane_text and is_interactive_ui(pane_text):
            # UI detected — show it to user, then send text (acts as Enter)
            logger.info(
                "Detected pending interactive UI before sending text (user=%d, thread=%s)",
                user.id,
                thread_id,
            )
            await handle_interactive_ui(context.bot, user.id, wid, thread_id)
            # Small delay to let UI render in Telegram before text arrives
            await asyncio.sleep(0.3)
    except Exception as e:
        logger.warning("interactive-UI precheck failed, continuing to injection: %s", e)

    success, message = await session_manager.send_to_window(wid, text)
    if not success:
        await safe_reply(reply_to, f"❌ {message}")
        return

    # Start background capture for ! bash command output
    if text.startswith("!") and len(text) > 1:
        bash_cmd = text[1:]  # strip leading "!"
        task = asyncio.create_task(
            _capture_bash_output(context.bot, user.id, thread_id, wid, bash_cmd)
        )
        _bash_capture_tasks[(user.id, thread_id)] = task

    # If in interactive mode, refresh the UI after sending text
    interactive_window = get_interactive_window(user.id, thread_id)
    if interactive_window and interactive_window == wid:
        await asyncio.sleep(0.2)
        await handle_interactive_ui(context.bot, user.id, wid, thread_id)


# --- Window creation helper ---


async def _create_and_bind_window(
    query: object | None,
    context: ContextTypes.DEFAULT_TYPE,
    user: object,
    selected_path: str,
    pending_thread_id: int | None,
    resume_session_id: str | None = None,
    origin_message: Message | None = None,
) -> None:
    """Create a tmux window, bind it to a topic, and forward pending text.

    Shared by CB_DIR_CONFIRM (no sessions), CB_SESSION_NEW, and CB_SESSION_SELECT.
    """
    from telegram import CallbackQuery, User

    assert query is None or isinstance(query, CallbackQuery)
    assert isinstance(user, User)

    async def _notify(text: str) -> None:
        """Edit the callback message, or reply to the originating message."""
        if query is not None:
            await safe_edit(query, text)
        elif origin_message is not None:
            await safe_reply(origin_message, text)

    # A fresh session in a named topic starts under the topic's name
    session_name = None
    if pending_thread_id is not None:
        chat_id = session_manager.resolve_chat_id(user.id, pending_thread_id)
        session_name = get_session_name(
            session_manager.get_topic_name(chat_id, pending_thread_id)
        )

    success, message, created_wname, created_wid = await tmux_manager.create_window(
        selected_path, resume_session_id=resume_session_id, session_name=session_name
    )
    if success:
        logger.info(
            "Window created: %s (id=%s) at %s (user=%d, thread=%s, resume=%s)",
            created_wname,
            created_wid,
            selected_path,
            user.id,
            pending_thread_id,
            resume_session_id,
        )
        # Wait for Claude Code's SessionStart hook to register in session_map.
        # Resume sessions take longer to start (loading session state), so use
        # a longer timeout to avoid silently dropping messages.
        hook_timeout = 15.0 if resume_session_id else 5.0
        hook_ok = await session_manager.wait_for_session_map_entry(
            created_wid, timeout=hook_timeout
        )

        # --resume: messages keep writing to the resumed session's JSONL, and
        # current Claude Code reports the original session_id in the
        # SessionStart hook (source="resume"), so normally nothing to fix up.
        # If the hook timed out or reported a different id (older CC versions),
        # force both window_state AND session_map to the resumed id —
        # session_map drives the monitor's watch list, and load_session_map()
        # would revert a window_state-only override on the next poll cycle.
        if resume_session_id:
            ws = session_manager.get_window_state(created_wid)
            if not hook_ok:
                logger.warning(
                    "Hook timed out for resume window %s, "
                    "manually setting session_id=%s cwd=%s",
                    created_wid,
                    resume_session_id,
                    selected_path,
                )
                ws.session_id = resume_session_id
                ws.cwd = str(selected_path)
                ws.window_name = created_wname
                session_manager._save_state()
            elif ws.session_id != resume_session_id:
                logger.info(
                    "Resume override: window %s session_id %s -> %s",
                    created_wid,
                    ws.session_id,
                    resume_session_id,
                )
                ws.session_id = resume_session_id
                session_manager._save_state()
            await session_manager.override_session_map_entry(
                created_wid,
                resume_session_id,
                cwd=str(selected_path),
                window_name=created_wname,
            )

        if pending_thread_id is not None:
            # Thread bind flow: bind thread to newly created window
            session_manager.bind_thread(
                user.id, pending_thread_id, created_wid, window_name=created_wname
            )
            if session_name:
                session_manager.mark_auto_named(created_wid, True)

            # Send pending text if any
            pending_text = (
                context.user_data.get("_pending_thread_text")
                if context.user_data
                else None
            )

            # LOCAL PATCH: a window opened for a waiting message posts nothing.
            # Claude's reply confirms it, and "Window created" above logs it.
            if not pending_text:
                status = "Resumed" if resume_session_id else "Created"
                await _notify(f"✅ {message}\n\n{status}. Send messages here.")
            if pending_text:
                logger.debug(
                    "Forwarding pending text to window %s (len=%d)",
                    created_wname,
                    len(pending_text),
                )
                if context.user_data is not None:
                    context.user_data.pop("_pending_thread_text", None)
                    context.user_data.pop("_pending_thread_id", None)
                send_ok, send_msg = await session_manager.send_to_window(
                    created_wid,
                    pending_text,
                )
                if not send_ok:
                    logger.warning("Failed to forward pending text: %s", send_msg)
                    resolved_chat = session_manager.resolve_chat_id(
                        user.id, pending_thread_id
                    )
                    await safe_send(
                        context.bot,
                        resolved_chat,
                        f"❌ Failed to send pending message: {send_msg}",
                        message_thread_id=pending_thread_id,
                    )
            elif context.user_data is not None:
                context.user_data.pop("_pending_thread_id", None)
        else:
            # Should not happen in topic-only mode, but handle gracefully
            await _notify(f"✅ {message}")
    else:
        await _notify(f"❌ {message}")
        if pending_thread_id is not None and context.user_data is not None:
            context.user_data.pop("_pending_thread_id", None)
            context.user_data.pop("_pending_thread_text", None)
    if query is not None:
        await query.answer("Created" if success else "Failed")


# --- Callback query handler ---


async def callback_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not query or not query.data:
        return

    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        await query.answer("Not authorized")
        return

    data = query.data

    # Capture group chat_id for supergroup forum topic routing.
    # Required: Telegram Bot API needs group chat_id (not user_id) to send
    # messages with message_thread_id. Do NOT remove — see session.py docs.
    cb_thread_id = _get_thread_id(update)
    chat = update.effective_chat
    if chat:
        session_manager.set_group_chat_id(user.id, cb_thread_id, chat.id)

    # History: older/newer pagination
    # Format: hp:<page>:<window_id>:<start>:<end> or hn:<page>:<window_id>:<start>:<end>
    if data.startswith(CB_HISTORY_PREV) or data.startswith(CB_HISTORY_NEXT):
        prefix_len = len(CB_HISTORY_PREV)  # same length for both
        rest = data[prefix_len:]
        try:
            parts = rest.split(":")
            if len(parts) < 4:
                # Old format without byte range: page:window_id
                offset_str, window_id = rest.split(":", 1)
                start_byte, end_byte = 0, 0
            else:
                # New format: page:window_id:start:end (window_id may contain colons)
                offset_str = parts[0]
                start_byte = int(parts[-2])
                end_byte = int(parts[-1])
                window_id = ":".join(parts[1:-2])
            offset = int(offset_str)
        except (ValueError, IndexError):
            await query.answer("Invalid data")
            return

        w = await tmux_manager.find_window_by_id(window_id)
        if w:
            await send_history(
                query,
                window_id,
                offset=offset,
                edit=True,
                start_byte=start_byte,
                end_byte=end_byte,
                # Don't pass user_id for pagination - offset update only on initial view
                # This prevents offset from going backwards if new messages arrive while paging
            )
        else:
            await safe_edit(query, "Window no longer exists.")
        await query.answer("Page updated")

    # Directory browser handlers
    elif data.startswith(CB_DIR_SELECT):
        # Validate: callback must come from the same topic that started browsing
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale browser (topic mismatch)", show_alert=True)
            return
        # callback_data contains index, not dir name (to avoid 64-byte limit)
        try:
            idx = int(data[len(CB_DIR_SELECT) :])
        except ValueError:
            await query.answer("Invalid data")
            return

        # Look up dir name from cached subdirs
        cached_dirs: list[str] = (
            context.user_data.get(BROWSE_DIRS_KEY, []) if context.user_data else []
        )
        if idx < 0 or idx >= len(cached_dirs):
            await query.answer(
                "Directory list changed, please refresh", show_alert=True
            )
            return
        subdir_name = cached_dirs[idx]

        default_path = str(Path.cwd())
        current_path = (
            context.user_data.get(BROWSE_PATH_KEY, default_path)
            if context.user_data
            else default_path
        )
        new_path = (Path(current_path) / subdir_name).resolve()

        if not new_path.exists() or not new_path.is_dir():
            await query.answer("Directory not found", show_alert=True)
            return

        new_path_str = str(new_path)
        if context.user_data is not None:
            context.user_data[BROWSE_PATH_KEY] = new_path_str
            context.user_data[BROWSE_PAGE_KEY] = 0

        msg_text, keyboard, subdirs = build_directory_browser(new_path_str)
        if context.user_data is not None:
            context.user_data[BROWSE_DIRS_KEY] = subdirs
        await safe_edit(query, msg_text, reply_markup=keyboard)
        await query.answer()

    elif data == CB_DIR_UP:
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale browser (topic mismatch)", show_alert=True)
            return
        default_path = str(Path.cwd())
        current_path = (
            context.user_data.get(BROWSE_PATH_KEY, default_path)
            if context.user_data
            else default_path
        )
        current = Path(current_path).resolve()
        parent = current.parent
        # No restriction - allow navigating anywhere

        parent_path = str(parent)
        if context.user_data is not None:
            context.user_data[BROWSE_PATH_KEY] = parent_path
            context.user_data[BROWSE_PAGE_KEY] = 0

        msg_text, keyboard, subdirs = build_directory_browser(parent_path)
        if context.user_data is not None:
            context.user_data[BROWSE_DIRS_KEY] = subdirs
        await safe_edit(query, msg_text, reply_markup=keyboard)
        await query.answer()

    elif data.startswith(CB_DIR_PAGE):
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale browser (topic mismatch)", show_alert=True)
            return
        try:
            pg = int(data[len(CB_DIR_PAGE) :])
        except ValueError:
            await query.answer("Invalid data")
            return
        default_path = str(Path.cwd())
        current_path = (
            context.user_data.get(BROWSE_PATH_KEY, default_path)
            if context.user_data
            else default_path
        )
        if context.user_data is not None:
            context.user_data[BROWSE_PAGE_KEY] = pg

        msg_text, keyboard, subdirs = build_directory_browser(current_path, pg)
        if context.user_data is not None:
            context.user_data[BROWSE_DIRS_KEY] = subdirs
        await safe_edit(query, msg_text, reply_markup=keyboard)
        await query.answer()

    elif data == CB_DIR_CONFIRM:
        default_path = str(Path.cwd())
        selected_path = (
            context.user_data.get(BROWSE_PATH_KEY, default_path)
            if context.user_data
            else default_path
        )
        # Check if this was initiated from a thread bind flow
        pending_thread_id: int | None = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )

        # Validate: confirm button must come from the same topic that started browsing
        confirm_thread_id = _get_thread_id(update)
        if pending_thread_id is not None and confirm_thread_id != pending_thread_id:
            clear_browse_state(context.user_data)
            if context.user_data is not None:
                context.user_data.pop("_pending_thread_id", None)
                context.user_data.pop("_pending_thread_text", None)
            await query.answer("Stale browser (topic mismatch)", show_alert=True)
            return

        clear_browse_state(context.user_data)

        # Check for existing sessions in this directory
        sessions = await session_manager.list_sessions_for_directory(selected_path)
        if sessions:
            # Show session picker — store state for later
            if context.user_data is not None:
                context.user_data[STATE_KEY] = STATE_SELECTING_SESSION
                context.user_data[SESSIONS_KEY] = sessions
                context.user_data["_selected_path"] = selected_path
            text, keyboard = build_session_picker(sessions)
            await safe_edit(query, text, reply_markup=keyboard)
            await query.answer()
            return

        # No existing sessions — create new window directly
        await _create_and_bind_window(
            query, context, user, selected_path, pending_thread_id
        )

    elif data == CB_DIR_CANCEL:
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale browser (topic mismatch)", show_alert=True)
            return
        clear_browse_state(context.user_data)
        if context.user_data is not None:
            context.user_data.pop("_pending_thread_id", None)
            context.user_data.pop("_pending_thread_text", None)
        await safe_edit(query, "Cancelled")
        await query.answer("Cancelled")

    # Session picker: resume existing session
    elif data.startswith(CB_SESSION_SELECT):
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        # Fallback: if _pending_thread_id was cleared (e.g. by a message in
        # another topic), recover it from the callback query's message context
        if pending_tid is None:
            pending_tid = _get_thread_id(update)
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale picker (topic mismatch)", show_alert=True)
            return
        try:
            idx = int(data[len(CB_SESSION_SELECT) :])
        except ValueError:
            await query.answer("Invalid data")
            return

        cached_sessions = (
            context.user_data.get(SESSIONS_KEY, []) if context.user_data else []
        )
        if idx < 0 or idx >= len(cached_sessions):
            await query.answer("Session not found")
            return

        session = cached_sessions[idx]
        selected_path = (
            context.user_data.get("_selected_path", str(Path.cwd()))
            if context.user_data
            else str(Path.cwd())
        )
        clear_session_picker_state(context.user_data)
        if context.user_data is not None:
            context.user_data.pop("_selected_path", None)

        await _create_and_bind_window(
            query,
            context,
            user,
            selected_path,
            pending_tid,
            resume_session_id=session.session_id,
        )

    elif data == CB_SESSION_NEW:
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        if pending_tid is None:
            pending_tid = _get_thread_id(update)
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale picker (topic mismatch)", show_alert=True)
            return
        selected_path = (
            context.user_data.get("_selected_path", str(Path.cwd()))
            if context.user_data
            else str(Path.cwd())
        )
        clear_session_picker_state(context.user_data)
        if context.user_data is not None:
            context.user_data.pop("_selected_path", None)

        await _create_and_bind_window(query, context, user, selected_path, pending_tid)

    elif data == CB_SESSION_CANCEL:
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale picker (topic mismatch)", show_alert=True)
            return
        clear_session_picker_state(context.user_data)
        if context.user_data is not None:
            context.user_data.pop("_pending_thread_id", None)
            context.user_data.pop("_pending_thread_text", None)
            context.user_data.pop("_selected_path", None)
        await safe_edit(query, "Cancelled")
        await query.answer("Cancelled")

    # Window picker: bind existing window
    elif data.startswith(CB_WIN_BIND):
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale picker (topic mismatch)", show_alert=True)
            return
        try:
            idx = int(data[len(CB_WIN_BIND) :])
        except ValueError:
            await query.answer("Invalid data")
            return

        cached_windows: list[str] = (
            context.user_data.get(UNBOUND_WINDOWS_KEY, []) if context.user_data else []
        )
        if idx < 0 or idx >= len(cached_windows):
            await query.answer("Window list changed, please retry", show_alert=True)
            return
        selected_wid = cached_windows[idx]

        # Verify window still exists
        w = await tmux_manager.find_window_by_id(selected_wid)
        if not w:
            display = session_manager.get_display_name(selected_wid)
            await query.answer(f"Window '{display}' no longer exists", show_alert=True)
            return

        thread_id = _get_thread_id(update)
        if thread_id is None:
            await query.answer("Not in a topic", show_alert=True)
            return

        display = w.window_name
        clear_window_picker_state(context.user_data)
        session_manager.bind_thread(
            user.id, thread_id, selected_wid, window_name=display
        )

        await safe_edit(
            query,
            f"✅ Bound to window `{display}`",
        )

        # Forward pending text if any
        pending_text = (
            context.user_data.get("_pending_thread_text") if context.user_data else None
        )
        if context.user_data is not None:
            context.user_data.pop("_pending_thread_text", None)
            context.user_data.pop("_pending_thread_id", None)
        if pending_text:
            send_ok, send_msg = await session_manager.send_to_window(
                selected_wid, pending_text
            )
            if not send_ok:
                logger.warning("Failed to forward pending text: %s", send_msg)
                resolved_chat = session_manager.resolve_chat_id(user.id, thread_id)
                await safe_send(
                    context.bot,
                    resolved_chat,
                    f"❌ Failed to send pending message: {send_msg}",
                    message_thread_id=thread_id,
                )
        await query.answer("Bound")

    # Window picker: new session → transition to directory browser
    elif data == CB_WIN_NEW:
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale picker (topic mismatch)", show_alert=True)
            return
        # Preserve pending thread info, clear only picker state
        clear_window_picker_state(context.user_data)
        start_path = str(Path.cwd())
        msg_text, keyboard, subdirs = build_directory_browser(start_path)
        if context.user_data is not None:
            context.user_data[STATE_KEY] = STATE_BROWSING_DIRECTORY
            context.user_data[BROWSE_PATH_KEY] = start_path
            context.user_data[BROWSE_PAGE_KEY] = 0
            context.user_data[BROWSE_DIRS_KEY] = subdirs
        await safe_edit(query, msg_text, reply_markup=keyboard)
        await query.answer()

    # Window picker: cancel
    elif data == CB_WIN_CANCEL:
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale picker (topic mismatch)", show_alert=True)
            return
        clear_window_picker_state(context.user_data)
        if context.user_data is not None:
            context.user_data.pop("_pending_thread_id", None)
            context.user_data.pop("_pending_thread_text", None)
        await safe_edit(query, "Cancelled")
        await query.answer("Cancelled")

    # Screenshot: Refresh
    elif data.startswith(CB_SCREENSHOT_REFRESH):
        window_id = data[len(CB_SCREENSHOT_REFRESH) :]
        w = await tmux_manager.find_window_by_id(window_id)
        if not w:
            await query.answer("Window no longer exists", show_alert=True)
            return

        text = await tmux_manager.capture_pane(w.window_id, with_ansi=True)
        if not text:
            await query.answer("Failed to capture pane", show_alert=True)
            return

        png_bytes = await text_to_image(text, with_ansi=True)
        keyboard = _build_screenshot_keyboard(window_id)
        try:
            await query.edit_message_media(
                media=InputMediaDocument(
                    media=io.BytesIO(png_bytes), filename="screenshot.png"
                ),
                reply_markup=keyboard,
            )
            await query.answer("Refreshed")
        except Exception as e:
            logger.error(f"Failed to refresh screenshot: {e}")
            await query.answer("Failed to refresh", show_alert=True)

    elif data == "noop":
        await query.answer()

    # Interactive UI: Up arrow
    elif data.startswith(CB_ASK_UP):
        window_id = data[len(CB_ASK_UP) :]
        thread_id = _get_thread_id(update)
        w = await tmux_manager.find_window_by_id(window_id)
        if w:
            await tmux_manager.send_keys(w.window_id, "Up", enter=False, literal=False)
            await asyncio.sleep(0.5)
            await handle_interactive_ui(context.bot, user.id, window_id, thread_id)
        await query.answer()

    # Interactive UI: Down arrow
    elif data.startswith(CB_ASK_DOWN):
        window_id = data[len(CB_ASK_DOWN) :]
        thread_id = _get_thread_id(update)
        w = await tmux_manager.find_window_by_id(window_id)
        if w:
            await tmux_manager.send_keys(
                w.window_id, "Down", enter=False, literal=False
            )
            await asyncio.sleep(0.5)
            await handle_interactive_ui(context.bot, user.id, window_id, thread_id)
        await query.answer()

    # Interactive UI: Left arrow
    elif data.startswith(CB_ASK_LEFT):
        window_id = data[len(CB_ASK_LEFT) :]
        thread_id = _get_thread_id(update)
        w = await tmux_manager.find_window_by_id(window_id)
        if w:
            await tmux_manager.send_keys(
                w.window_id, "Left", enter=False, literal=False
            )
            await asyncio.sleep(0.5)
            await handle_interactive_ui(context.bot, user.id, window_id, thread_id)
        await query.answer()

    # Interactive UI: Right arrow
    elif data.startswith(CB_ASK_RIGHT):
        window_id = data[len(CB_ASK_RIGHT) :]
        thread_id = _get_thread_id(update)
        w = await tmux_manager.find_window_by_id(window_id)
        if w:
            await tmux_manager.send_keys(
                w.window_id, "Right", enter=False, literal=False
            )
            await asyncio.sleep(0.5)
            await handle_interactive_ui(context.bot, user.id, window_id, thread_id)
        await query.answer()

    # Interactive UI: Escape
    elif data.startswith(CB_ASK_ESC):
        window_id = data[len(CB_ASK_ESC) :]
        thread_id = _get_thread_id(update)
        w = await tmux_manager.find_window_by_id(window_id)
        if w:
            await tmux_manager.send_keys(
                w.window_id, "Escape", enter=False, literal=False
            )
            await clear_interactive_msg(user.id, context.bot, thread_id)
        await query.answer("⎋ Esc")

    # Interactive UI: Enter
    elif data.startswith(CB_ASK_ENTER):
        window_id = data[len(CB_ASK_ENTER) :]
        thread_id = _get_thread_id(update)
        w = await tmux_manager.find_window_by_id(window_id)
        if w:
            await tmux_manager.send_keys(
                w.window_id, "Enter", enter=False, literal=False
            )
            await asyncio.sleep(0.5)
            await handle_interactive_ui(context.bot, user.id, window_id, thread_id)
        await query.answer("⏎ Enter")

    # Interactive UI: Space
    elif data.startswith(CB_ASK_SPACE):
        window_id = data[len(CB_ASK_SPACE) :]
        thread_id = _get_thread_id(update)
        w = await tmux_manager.find_window_by_id(window_id)
        if w:
            await tmux_manager.send_keys(
                w.window_id, "Space", enter=False, literal=False
            )
            await asyncio.sleep(0.5)
            await handle_interactive_ui(context.bot, user.id, window_id, thread_id)
        await query.answer("␣ Space")

    # Interactive UI: Tab
    elif data.startswith(CB_ASK_TAB):
        window_id = data[len(CB_ASK_TAB) :]
        thread_id = _get_thread_id(update)
        w = await tmux_manager.find_window_by_id(window_id)
        if w:
            await tmux_manager.send_keys(w.window_id, "Tab", enter=False, literal=False)
            await asyncio.sleep(0.5)
            await handle_interactive_ui(context.bot, user.id, window_id, thread_id)
        await query.answer("⇥ Tab")

    # Interactive UI: pick a numbered menu row outright
    elif data.startswith(CB_ASK_PICK):
        row_key, _, window_id = data[len(CB_ASK_PICK) :].partition(":")
        thread_id = _get_thread_id(update)
        w = await tmux_manager.find_window_by_id(window_id)
        if not w:
            await query.answer("Window is gone", show_alert=True)
            return
        # The row number both selects and confirms, so the menu closes here.
        await tmux_manager.send_keys(w.window_id, row_key, enter=False)
        await asyncio.sleep(0.6)
        pane = await tmux_manager.capture_pane(w.window_id)
        result = extract_command_result(pane) if pane else None
        if pane and not is_interactive_ui(pane) and result:
            await settle_interactive_msg(context.bot, user.id, result, thread_id)
        else:
            await handle_interactive_ui(context.bot, user.id, window_id, thread_id)
        await query.answer()

    # Interactive UI: refresh display
    elif data.startswith(CB_ASK_REFRESH):
        window_id = data[len(CB_ASK_REFRESH) :]
        thread_id = _get_thread_id(update)
        await handle_interactive_ui(context.bot, user.id, window_id, thread_id)
        await query.answer("🔄")

    # Screenshot quick keys: send key to tmux window
    elif data.startswith(CB_KEYS_PREFIX):
        rest = data[len(CB_KEYS_PREFIX) :]
        colon_idx = rest.find(":")
        if colon_idx < 0:
            await query.answer("Invalid data")
            return
        key_id = rest[:colon_idx]
        window_id = rest[colon_idx + 1 :]

        key_info = _KEYS_SEND_MAP.get(key_id)
        if not key_info:
            await query.answer("Unknown key")
            return

        tmux_key, enter, literal = key_info
        w = await tmux_manager.find_window_by_id(window_id)
        if not w:
            await query.answer("Window not found", show_alert=True)
            return

        await tmux_manager.send_keys(
            w.window_id, tmux_key, enter=enter, literal=literal
        )
        await query.answer(_KEY_LABELS.get(key_id, key_id))

        # Refresh screenshot after key press
        await asyncio.sleep(0.5)
        text = await tmux_manager.capture_pane(w.window_id, with_ansi=True)
        if text:
            png_bytes = await text_to_image(text, with_ansi=True)
            keyboard = _build_screenshot_keyboard(window_id)
            try:
                await query.edit_message_media(
                    media=InputMediaDocument(
                        media=io.BytesIO(png_bytes),
                        filename="screenshot.png",
                    ),
                    reply_markup=keyboard,
                )
            except Exception:
                pass  # Screenshot unchanged or message too old


# --- Streaming response / notifications ---


async def handle_new_message(msg: NewMessage, bot: Bot) -> None:
    """Handle a new assistant message — enqueue for sequential processing.

    Messages are queued per-user to ensure status messages always appear last.
    Routes via thread_bindings to deliver to the correct topic.
    """
    status = "complete" if msg.is_complete else "streaming"
    logger.info(
        f"handle_new_message [{status}]: session={msg.session_id}, "
        f"text_len={len(msg.text)}"
    )

    # Find users whose thread-bound window matches this session
    active_users = await session_manager.find_users_for_session(msg.session_id)

    if not active_users:
        logger.info(f"No active users for session {msg.session_id}")
        return

    for user_id, wid, thread_id in active_users:
        # Handle interactive tools specially - capture terminal and send UI
        if msg.tool_name in INTERACTIVE_TOOL_NAMES and msg.content_type == "tool_use":
            # Mark interactive mode BEFORE sleeping so polling skips this window
            set_interactive_mode(user_id, wid, thread_id)
            # Flush pending messages (e.g. plan content) before sending interactive UI
            queue = get_message_queue(user_id)
            if queue:
                await queue.join()
            # Wait briefly for Claude Code to render the question UI
            await asyncio.sleep(0.3)
            handled = await handle_interactive_ui(bot, user_id, wid, thread_id)
            if handled:
                continue  # Don't send the normal tool_use message
            else:
                # UI not rendered — clear the early-set mode
                clear_interactive_mode(user_id, thread_id)

        # Any non-interactive message means the interaction is complete — delete the UI message
        if get_interactive_msg_id(user_id, thread_id):
            await clear_interactive_msg(user_id, bot, thread_id)

        # Skip tool call notifications turned off by CCBOT_SHOW_TOOL_CALLS,
        # or left out of CCBOT_TOOL_CALL_ALLOWLIST.
        if msg.content_type in ("tool_use", "tool_result"):
            if not config.show_tool_calls:
                continue
            allowlist = config.tool_call_allowlist
            if allowlist and msg.tool_name not in allowlist:
                continue

        parts = build_response_parts(
            msg.text,
            msg.is_complete,
            msg.content_type,
            msg.role,
        )

        if msg.is_complete:
            # Enqueue content message task
            # Note: tool_result editing is handled inside _process_content_task
            # to ensure sequential processing with tool_use message sending
            await enqueue_content_message(
                bot=bot,
                user_id=user_id,
                window_id=wid,
                parts=parts,
                tool_use_id=msg.tool_use_id,
                content_type=msg.content_type,
                text=msg.text,
                thread_id=thread_id,
                image_data=msg.image_data,
            )

            # Update user's read offset to current file position
            # This marks these messages as "read" for this user


# --- App lifecycle ---


async def post_init(application: Application) -> None:
    global session_monitor, _status_poll_task, _scheduled_jobs_task, _reap_task

    # Clear every scope we might have written before, plus stale scopes left by
    # earlier setups (BotFather, older versions).  A narrower scope beats the
    # default scope, so a stale all_private_chats list hides the real menu.
    for scope in (
        None,
        BotCommandScopeAllPrivateChats(),
        BotCommandScopeAllGroupChats(),
        BotCommandScopeAllChatAdministrators(),
    ):
        try:
            await application.bot.delete_my_commands(scope=scope)
        except Exception as e:
            logger.warning("delete_my_commands(%s) failed: %s", scope, e)

    bot_commands = [
        BotCommand("start", "Show welcome message"),
        BotCommand("history", "Message history for this topic"),
        BotCommand("screenshot", "Terminal screenshot with control keys"),
        BotCommand("esc", "Send Escape to interrupt Claude"),
        BotCommand("unbind", "Unbind topic from session and kill its window"),
        BotCommand("done", "Finish this job's stage and start the next one"),
        BotCommand("resume", "Rebind this topic to an earlier session"),
        BotCommand("usage", "Show Claude Code usage remaining"),
        BotCommand("tokens", "Token usage for this topic's session"),
    ]
    # Add Claude Code slash commands
    for cmd_name, desc in CC_COMMANDS.items():
        bot_commands.append(BotCommand(cmd_name, desc))

    # Register on every scope Zell chats in.  Clients read the scope that matches
    # the chat, so forum topics need all_group_chats set explicitly — falling
    # back to default is unreliable for the composer's "/" button.
    for scope in (
        None,
        BotCommandScopeAllPrivateChats(),
        BotCommandScopeAllGroupChats(),
    ):
        try:
            await application.bot.set_my_commands(bot_commands, scope=scope)
        except Exception as e:
            logger.warning("set_my_commands(%s) failed: %s", scope, e)

    # Re-resolve stale window IDs from persisted state against live tmux windows
    await session_manager.resolve_stale_ids()

    # Pre-fill global rate limiter bucket on restart.
    # AsyncLimiter starts at _level=0 (full burst capacity), but Telegram's
    # server-side counter persists across bot restarts.  Setting _level=max_rate
    # forces the bucket to start "full" so capacity drains in naturally (~1s).
    # AIORateLimiter has no per-private-chat limiter, so max_retries is the
    # primary protection (retry + pause all concurrent requests on 429).
    rate_limiter = application.bot.rate_limiter
    if rate_limiter and rate_limiter._base_limiter:
        rate_limiter._base_limiter._level = rate_limiter._base_limiter.max_rate
        logger.info("Pre-filled global rate limiter bucket")

    monitor = SessionMonitor()

    async def message_callback(msg: NewMessage) -> None:
        await handle_new_message(msg, application.bot)

    async def agent_change_callback(window_id: str) -> None:
        await announce_agent_change(window_id, application.bot)

    async def title_callback(session_id: str, title: str) -> None:
        await follow_session_name(application.bot, session_id, title)

    monitor.set_message_callback(message_callback)
    monitor.set_agent_change_callback(agent_change_callback)
    monitor.set_title_callback(title_callback)
    monitor.start()
    session_monitor = monitor
    logger.info("Session monitor started")

    # Start status polling task
    _status_poll_task = asyncio.create_task(status_poll_loop(application.bot))
    logger.info("Status polling task started")

    _scheduled_jobs_task = asyncio.create_task(scheduled_jobs_loop(application.bot))
    logger.info("Scheduled jobs task started")

    _reap_task = asyncio.create_task(reap_loop(application.bot))
    logger.info("Reaping task started")


async def post_shutdown(application: Application) -> None:
    global _status_poll_task, _scheduled_jobs_task, _reap_task

    # Stop reaping
    if _reap_task:
        _reap_task.cancel()
        try:
            await _reap_task
        except asyncio.CancelledError:
            pass
        _reap_task = None
        logger.info("Reaping stopped")

    # Stop scheduled jobs
    if _scheduled_jobs_task:
        _scheduled_jobs_task.cancel()
        try:
            await _scheduled_jobs_task
        except asyncio.CancelledError:
            pass
        _scheduled_jobs_task = None
        logger.info("Scheduled jobs stopped")

    # Stop status polling
    if _status_poll_task:
        _status_poll_task.cancel()
        try:
            await _status_poll_task
        except asyncio.CancelledError:
            pass
        _status_poll_task = None
        logger.info("Status polling stopped")

    # Stop all queue workers
    await shutdown_workers()

    if session_monitor:
        session_monitor.stop()
        logger.info("Session monitor stopped")

    await close_transcribe_client()


def create_bot() -> Application:
    application = (
        Application.builder()
        .token(config.telegram_bot_token)
        .rate_limiter(AIORateLimiter(max_retries=5))
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )

    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("history", history_command))
    application.add_handler(CommandHandler("screenshot", screenshot_command))
    application.add_handler(CommandHandler("esc", esc_command))
    application.add_handler(CommandHandler("resume", resume_command))
    application.add_handler(CommandHandler("unbind", unbind_command))
    application.add_handler(CommandHandler("done", done_command))
    application.add_handler(CommandHandler("usage", usage_command))
    application.add_handler(CommandHandler("tokens", tokens_command))
    application.add_handler(CallbackQueryHandler(callback_handler))
    # Topic closed event — auto-kill associated window
    application.add_handler(
        MessageHandler(
            filters.StatusUpdate.FORUM_TOPIC_CLOSED,
            topic_closed_handler,
        )
    )
    # Topic created event — record the topic's name
    application.add_handler(
        MessageHandler(
            filters.StatusUpdate.FORUM_TOPIC_CREATED,
            topic_created_handler,
        )
    )
    # Topic edited event — sync renamed topic to tmux window and session
    application.add_handler(
        MessageHandler(
            filters.StatusUpdate.FORUM_TOPIC_EDITED,
            topic_edited_handler,
        )
    )
    # Forward any other /command to Claude Code
    application.add_handler(MessageHandler(filters.COMMAND, forward_command_handler))
    application.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, text_handler)
    )
    # Photos: download and forward file path to Claude Code
    application.add_handler(MessageHandler(filters.PHOTO, photo_handler))
    # Voice: transcribe and forward text to Claude Code
    application.add_handler(MessageHandler(filters.VOICE, voice_handler))
    # LOCAL PATCH: video, audio and documents — save and forward the file path
    application.add_handler(
        MessageHandler(
            filters.VIDEO
            | filters.VIDEO_NOTE
            | filters.ANIMATION
            | filters.AUDIO
            | filters.Document.ALL,
            media_handler,
        )
    )
    # Catch-all: non-text content (stickers, video, etc.)
    application.add_handler(
        MessageHandler(
            ~filters.COMMAND & ~filters.TEXT & ~filters.StatusUpdate.ALL,
            unsupported_content_handler,
        )
    )

    return application
