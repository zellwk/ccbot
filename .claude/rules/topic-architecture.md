# Topic-Only Architecture

The bot operates exclusively in Telegram Forum (topics) mode. There is **no** `active_sessions` mapping, **no** `/list` command, and **no** backward-compatibility logic for older non-topic modes. Every code path routes through a topic.

A message that arrives outside any topic — the main chat view, which is where another app's share sheet lands — has no window to route to. `_open_topic_for_main_chat` calls `createForumTopic` (bots may create topics in private chats as of Bot API 9.4), mirrors the message in with `copyMessage`, and the handler continues against the new thread_id. Replies anchor on the bot's message in the new topic, not on the original in the main chat.

## 1 Topic = 1 Window = 1 Session

```
┌─────────────┐      ┌─────────────┐      ┌─────────────┐
│  Topic ID   │ ───▶ │ Window ID   │ ───▶ │ Session ID  │
│  (Telegram) │      │ (tmux @id)  │      │  (Claude)   │
└─────────────┘      └─────────────┘      └─────────────┘
     thread_bindings      session_map.json
     (state.json)         (written by hook)
```

Window IDs (e.g. `@0`, `@12`) are guaranteed unique within a tmux server session. Window names are stored separately as display names (`window_display_names` map).

## Mapping 1: Topic → Window ID (thread_bindings)

```python
# session.py: SessionManager
thread_bindings: dict[int, dict[int, str]]  # user_id → {thread_id → window_id}
window_display_names: dict[str, str]        # window_id → window_name (for display)
```

- Storage: memory + `state.json`
- Written when: user creates a new session via the directory browser in a topic
- Purpose: route user messages to the correct tmux window

## Mapping 2: Window ID → Session (session_map.json)

```python
# session_map.json (key format: "tmux_session:window_id")
{
  "ccbot:@0": {"session_id": "uuid-xxx", "cwd": "/path/to/project", "window_name": "project"},
  "ccbot:@5": {"session_id": "uuid-yyy", "cwd": "/path/to/project", "window_name": "project-2"}
}
```

- Storage: `session_map.json`
- Written when: Claude Code's `SessionStart` hook fires
- Property: one window maps to one session; session_id changes after `/clear`
- Purpose: SessionMonitor uses this mapping to decide which sessions to watch

## Message Flows

**Outbound** (user → Claude):
```
User sends "hello" in topic (thread_id=42)
  → thread_bindings[user_id][42] → "@0"
  → send_to_window("@0", "hello")   # resolves via find_window_by_id
```

**Inbound** (Claude → user):
```
SessionMonitor reads new message (session_id = "uuid-xxx")
  → Iterate thread_bindings, find (user, thread) whose window_id maps to this session
  → Deliver message to user in the correct topic (thread_id)
```

**New topic flow**: First message in an unbound topic → directory browser → select directory → session picker (if existing sessions found) or create window → bind topic → forward pending message.

`_resolve_window_for_thread` is the one entry point for that flow. Text, photo and voice all call it, so any message type starts a session — the window picker and the auto-create fallback behave the same whichever arrives first. Photos download and voice transcribes before the call, so the pending message handed to the new session carries the image path or the transcript.

**Resume session flow**: When selecting a directory with existing Claude sessions, a session picker UI is shown. Choosing a session runs `claude --resume <session_id>`. Note: messages continue writing to the original JSONL file, and current Claude Code reports the original session_id in the SessionStart hook (`source: "resume"`), so state stays consistent. As a safety net for hook timeout or older Claude Code versions that report a different session_id, the bot forces both window_state and session_map.json (via `override_session_map_entry`, under the hook's flock) to the resumed session_id.

**Topic lifecycle**: Closing/deleting a topic auto-kills the associated tmux window and unbinds the thread. Stale bindings (window deleted externally) are cleaned up by the status polling loop.

**Idle close and saved sessions** (LOCAL PATCH): the reaper (`handlers/reap.py`) closes a bound window idle for `CCBOT_TMUX_IDLE_TIMEOUT` (default `1h`) when Claude is not mid-turn, the pane shows no prompt waiting on the user, no topic rename waits to reach the session (`name_sync.has_pending_rename`), and `background_work` finds nothing still running: no background task without an ending, no ScheduleWakeup still due, no live session cron, no backgrounded shell under the pane. The topic stays open. Before the kill, `save_thread_session` swaps the window binding for a `SavedSession` in `state.json` (`saved_sessions`, keyed by thread id), so a topic holds either a live window or a saved session, never both. The next message in the topic goes through `_resolve_window_for_thread`, which runs `claude --resume <id>` in the saved cwd and forwards the message. A binding whose window died some other way is saved and resumed the same way. The resumed window is named after the topic, from `topic_names`, as in the launch rule below. When the transcript is gone, a fresh session starts in the saved cwd under `--name <topic name>` and the topic is told. Closing the topic, `/done`, `/unbind`, `/resume` and a job's next run all drop the saved session. A topic deleted while it holds a saved session keeps it in `state.json`: nothing probes topics without a window, and a saved session costs no tmux resources.

## One Name per Topic and Session

A topic, its tmux window and its Claude session carry one name. `name_sync.py` moves it both ways:

- **Topic follows session.** Claude Code writes a `custom-title` entry to the transcript whenever the session gets a name: from the session-title hook on the first prompt, `/rename`, or `--name`. SessionMonitor reports the newest one per poll, and `follow_session_name` renames the topic and window, and records the name in `topic_names`. A topic that already carries the name is skipped, which covers Claude Code repeating a name and the `/rename` echo of a Telegram rename. `ai-title` entries are ignored: under `--agent` they hold the agent's name.
- **Session follows topic.** A Telegram rename to a real name types `/rename <name>` into the window. It is typed only while Claude idles at its prompt (`is_idle_at_prompt`). Otherwise it waits per window, and the status poller sends it on the first idle tick. A newer rename replaces a waiting one.
- **Launch.** A fresh session in a named topic runs with `--name <topic name>`, so the hook leaves it alone, and the window takes the topic's name. `--resume` keeps the session's own name. A job's resumed session gets the job topic's name through `/rename`.

Placeholder names (`CCBOT_AUTONAME_PLACEHOLDERS`, default `new chat,new topic,untitled`) never move to the session. Neither does a name Telegram picked itself. A private chat opens a topic for a message and names it from the message's start. Its `forum_topic_created` carries `is_name_implicit`, and `topic_created_handler` doesn't record such a name, so the session launches without `--name` and the session-title hook names it.

A private chat sends no `forum_topic_edited` update, for the user's renames or the bot's. There, a Telegram rename doesn't reach the session. The user renames the session by sending `/rename <name>` in the topic instead. `forward_command_handler` strips a bot mention only from the command word (`/rename@bot Foo` → `/rename Foo`), so an "@" in the name stays. `expect_rename_echo` skips private chats, because no echo would come back to consume the entry.

The Bot API can't read a topic's name, so `topic_names` in state.json keeps the name from each explicitly named `forum_topic_created`, each `forum_topic_edited` service message, and each rename `follow_session_name` makes, keyed `chat_id:thread_id`.

## Session Lifecycle

**Startup cleanup**: On bot startup, all tracked sessions not present in session_map are cleaned up, preventing monitoring of closed sessions.

**Runtime change detection**: Each polling cycle checks for session_map changes:
- Window's session_id changed (e.g., after `/clear`) → clean up old session
- Window deleted → clean up corresponding session
