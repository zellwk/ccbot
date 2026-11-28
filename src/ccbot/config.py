"""Application configuration — reads env vars and exposes a singleton.

Loads TELEGRAM_BOT_TOKEN, ALLOWED_USERS, tmux/Claude paths, and
monitoring intervals from environment variables (with .env support).
.env loading priority: local .env (cwd) > $CCBOT_DIR/.env (default ~/.ccbot).
The module-level `config` instance is imported by nearly every other module.

Key class: Config (singleton instantiated as `config`).
"""

import logging
import os
import re
from pathlib import Path

from dotenv import load_dotenv

from .utils import ccbot_dir

logger = logging.getLogger(__name__)

# Env vars that must not leak to child processes (e.g. Claude Code via tmux)
SENSITIVE_ENV_VARS = {"TELEGRAM_BOT_TOKEN", "ALLOWED_USERS", "OPENAI_API_KEY"}


class Config:
    """Application configuration loaded from environment variables."""

    def __init__(self) -> None:
        self.config_dir = ccbot_dir()
        self.config_dir.mkdir(parents=True, exist_ok=True)

        # Load .env: local (cwd) takes priority over config_dir
        # load_dotenv default override=False means first-loaded wins
        local_env = Path(".env")
        global_env = self.config_dir / ".env"
        if local_env.is_file():
            load_dotenv(local_env)
            logger.debug("Loaded env from %s", local_env.resolve())
        if global_env.is_file():
            load_dotenv(global_env)
            logger.debug("Loaded env from %s", global_env)

        self.telegram_bot_token: str = os.getenv("TELEGRAM_BOT_TOKEN") or ""
        if not self.telegram_bot_token:
            raise ValueError("TELEGRAM_BOT_TOKEN environment variable is required")

        allowed_users_str = os.getenv("ALLOWED_USERS", "")
        if not allowed_users_str:
            raise ValueError("ALLOWED_USERS environment variable is required")
        try:
            self.allowed_users: set[int] = {
                int(uid.strip()) for uid in allowed_users_str.split(",") if uid.strip()
            }
        except ValueError as e:
            raise ValueError(
                f"ALLOWED_USERS contains non-numeric value: {e}. "
                "Expected comma-separated Telegram user IDs."
            ) from e

        # LOCAL PATCH: the forum supergroup a bot-opened topic goes in. A private
        # chat is not a forum, so Telegram sends no forum_topic_closed there and
        # a closing topic signals nothing. Unset keeps topics in the private chat.
        forum_chat_id = os.getenv("CCBOT_FORUM_CHAT_ID", "").strip()
        self.forum_chat_id: int | None = int(forum_chat_id) if forum_chat_id else None

        # Tmux session name and window naming
        self.tmux_session_name = os.getenv("TMUX_SESSION_NAME", "ccbot")
        self.tmux_main_window_name = "__main__"

        # Claude command to run in new windows
        self.claude_command = os.getenv("CLAUDE_COMMAND", "claude")

        # All state files live under config_dir
        self.state_file = self.config_dir / "state.json"
        self.session_map_file = self.config_dir / "session_map.json"
        self.monitor_state_file = self.config_dir / "monitor_state.json"

        # Claude Code session monitoring configuration
        # Support custom projects path for Claude variants (e.g., cc-mirror, zai)
        # Priority: CCBOT_CLAUDE_PROJECTS_PATH > CLAUDE_CONFIG_DIR/projects > default
        custom_projects_path = os.getenv("CCBOT_CLAUDE_PROJECTS_PATH")
        claude_config_dir = os.getenv("CLAUDE_CONFIG_DIR")

        if custom_projects_path:
            self.claude_projects_path = Path(custom_projects_path)
        elif claude_config_dir:
            self.claude_projects_path = Path(claude_config_dir) / "projects"
        else:
            self.claude_projects_path = Path.home() / ".claude" / "projects"

        self.monitor_poll_interval = float(os.getenv("MONITOR_POLL_INTERVAL", "2.0"))

        # LOCAL PATCH: how long a bound window sits idle before the reaper
        # closes it and saves its session for the topic. Takes 90s, 45m or 1h.
        self.tmux_idle_timeout_seconds = parse_duration_seconds(
            os.getenv("CCBOT_TMUX_IDLE_TIMEOUT", "1h")
        )

        # Display user messages in history and real-time notifications
        # When True, user messages are shown with a 👤 prefix
        self.show_user_messages = (
            os.getenv("CCBOT_SHOW_USER_MESSAGES", "true").lower() != "false"
        )

        # Show tool call notifications (tool_use/tool_result) in Telegram
        # When False, only text responses, thinking, and interactive prompts are sent
        self.show_tool_calls = (
            os.getenv("CCBOT_SHOW_TOOL_CALLS", "true").lower() != "false"
        )

        # Send Claude's thinking blocks to Telegram as messages.
        # When False the live status message is the only "working" signal.
        self.show_thinking = os.getenv("CCBOT_SHOW_THINKING", "true").lower() != "false"

        # Restrict tool call notifications to these tool names (comma-separated).
        # Empty means every tool is shown.
        self.tool_call_allowlist = {
            name.strip()
            for name in os.getenv("CCBOT_TOOL_CALL_ALLOWLIST", "").split(",")
            if name.strip()
        }

        # Show hidden (dot) directories in directory browser
        self.show_hidden_dirs = (
            os.getenv("CCBOT_SHOW_HIDDEN_DIRS", "").lower() == "true"
        )

        # Auto-name a topic after this many user turns. 0 disables it.
        self.autoname_after_turns = int(os.getenv("CCBOT_AUTONAME_AFTER", "3"))

        # Local Ollama model that writes the title — no Claude tokens spent.
        self.autoname_model = os.getenv("CCBOT_AUTONAME_MODEL", "gemma3:4b")
        self.autoname_ollama_url = os.getenv(
            "CCBOT_OLLAMA_URL", "http://localhost:11434"
        ).rstrip("/")

        # Topic names that count as "not named yet". Renaming a topic back to
        # one of these re-arms auto-naming for that thread.
        self.autoname_placeholders = {
            name.strip().lower()
            for name in os.getenv(
                "CCBOT_AUTONAME_PLACEHOLDERS", "new chat,new topic,untitled"
            ).split(",")
            if name.strip()
        }

        # OpenAI API for voice transcription. Unset means local parakeet-mlx.
        self.openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
        self.openai_base_url: str = os.getenv(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        )

        # Scrub sensitive vars from os.environ so child processes never inherit them.
        # Values are already captured in Config attributes above.
        for var in SENSITIVE_ENV_VARS:
            os.environ.pop(var, None)

        logger.debug(
            "Config initialized: dir=%s, token=%s..., allowed_users=%d, "
            "tmux_session=%s, claude_projects_path=%s",
            self.config_dir,
            self.telegram_bot_token[:8],
            len(self.allowed_users),
            self.tmux_session_name,
            self.claude_projects_path,
        )

    def is_user_allowed(self, user_id: int) -> bool:
        """Check if a user is in the allowed list."""
        return user_id in self.allowed_users


_DURATION_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600}


def parse_duration_seconds(text: str) -> float:
    """Parse a duration such as 90s, 45m or 1h into seconds."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smh])\s*", text.lower())
    if not match:
        raise ValueError(
            f"Duration {text!r} needs a number and a unit: 90s, 45m or 1h."
        )
    amount, unit = match.groups()
    return float(amount) * _DURATION_UNIT_SECONDS[unit]


config = Config()
