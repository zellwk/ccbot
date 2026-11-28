"""Tests for the claude command line a new tmux window runs."""

from ccbot.config import config
from ccbot.tmux_manager import build_claude_command

SESSION_ID = "69b1a78b-d716-45b1-a1d7-3123b0c2ab1f"


class TestBuildClaudeCommand:
    def test_named_topic_adds_quoted_name(self):
        command = build_claude_command(session_name="Bob's tax; rm -rf ~")

        assert command == f"{config.claude_command} --name 'Bob'\"'\"'s tax; rm -rf ~'"

    def test_resume_keeps_the_session_name(self):
        command = build_claude_command(
            resume_session_id=SESSION_ID, session_name="Tax filing"
        )

        assert command == f"{config.claude_command} --resume {SESSION_ID}"

    def test_unnamed_topic_adds_nothing(self):
        assert build_claude_command() == config.claude_command
