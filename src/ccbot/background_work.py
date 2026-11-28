"""LOCAL PATCH: tell whether a Claude session still has background work running.

The reaper closes an idle window only when nothing would die with it. Killing
the window kills Claude, and with it every background task, scheduled wakeup
and session cron it started. This module answers from two sources:

  - The session's main transcript. A background launch, a ScheduleWakeup and
    a CronCreate each leave a record, and so does each one's ending.
  - The process tree. A backgrounded Bash command runs as a shell under the
    window's Claude process, sourcing a file in ~/.claude/shell-snapshots/.

A subagent's own background children need no check of their own: its
completion notification fires only once it has none left running.

Key functions: read_pending_work(), get_pending_work(),
get_background_shell_pids(), get_processes().
"""

import asyncio
import json
import math
import re
from collections.abc import Iterable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

# A task-notification with one of these statuses is the task's last.
_ENDED_STATUSES = {"completed", "failed", "killed", "stopped"}

_NOTIFICATION_RE = re.compile(
    r"<task-notification>(.*?)</task-notification>", re.DOTALL
)
_TASK_ID_RE = re.compile(r"<task-id>(.*?)</task-id>")
_STATUS_RE = re.compile(r"<status>(.*?)</status>")

_SHELL_SNAPSHOT_MARKER = "/.claude/shell-snapshots/"

# Claude Code deletes a recurring cron this long after creating it, once it
# has fired a final time. CronCreate reports each job's own maxAgeMs, and
# this is the default it fills that from, for a result that leaves it out.
_RECURRING_CRON_MAX_AGE_MS = 30 * 86400 * 1000


def read_pending_work(transcript_path: Path, now: float) -> list[str]:
    """Read a transcript and list the background work still running in it.

    Raises OSError when the file can't be read, and ValueError when a line
    isn't JSON. The caller keeps the window open on either.
    """
    with transcript_path.open(encoding="utf-8") as f:
        records = (json.loads(line) for line in f if line.strip())
        return get_pending_work(records, now)


def get_pending_work(records: Iterable[dict[str, Any]], now: float) -> list[str]:
    """List the background work a session's records leave running at `now`.

    Each item names one piece of work, such as "task btdxyvmod". An empty
    list means the window can close without cutting anything short.
    """
    running_tasks: dict[str, None] = {}
    crons: dict[str, tuple[dict[str, Any], float]] = {}
    tool_names: dict[str, str] = {}
    wakeup_due_at: float | None = None

    for record in records:
        kind = record.get("type")

        # Remembers each tool call, and the wakeup it may schedule
        if kind == "assistant":
            for block in _content_blocks(record):
                if block.get("type") != "tool_use":
                    continue
                tool_names[block.get("id", "")] = block.get("name", "")
                if block.get("name") == "ScheduleWakeup":
                    wakeup_due_at = _get_wakeup_due_at(record, block)
            continue

        # Pairs each tool result with the call that produced it
        result = record.get("toolUseResult")
        if kind == "user" and isinstance(result, dict):
            tool_name = tool_names.get(_get_tool_use_id(record), "")
            if tool_name == "CronCreate":
                created_at = datetime.fromisoformat(record["timestamp"]).timestamp()
                crons[result.get("id", "")] = (result, created_at)
            elif tool_name == "CronDelete":
                crons.pop(result.get("id", ""), None)
            elif _is_task_stop(result):
                running_tasks.pop(result["task_id"], None)
            else:
                task_id = _get_launched_task_id(result)
                if task_id:
                    running_tasks[task_id] = None

        # Ends each task a notification reports as finished
        for task_id in _get_ended_task_ids(record):
            running_tasks.pop(task_id, None)

    pending = [f"task {task_id}" for task_id in running_tasks]
    pending += [
        f"cron {cron_id}"
        for cron_id, (cron, created_at) in crons.items()
        if _is_cron_live(cron, created_at, now)
    ]
    if wakeup_due_at is not None and wakeup_due_at > now:
        pending.append("wakeup due")
    return pending


def get_background_shell_pids(
    pane_pid: int, processes: Iterable[tuple[int, int, str]]
) -> list[int]:
    """List the backgrounded Bash shells running anywhere under a pane.

    `processes` holds (pid, ppid, args) for every process on the machine.
    MCP servers and caffeinate also run under Claude, and never match.
    """
    children: dict[int, list[tuple[int, str]]] = {}
    for pid, ppid, args in processes:
        children.setdefault(ppid, []).append((pid, args))

    shell_pids: list[int] = []
    unvisited = [pane_pid]
    while unvisited:
        for pid, args in children.get(unvisited.pop(), []):
            if _SHELL_SNAPSHOT_MARKER in args:
                shell_pids.append(pid)
            unvisited.append(pid)
    return shell_pids


async def get_processes() -> list[tuple[int, int, str]]:
    """List every process on the machine as (pid, ppid, args)."""
    proc = await asyncio.create_subprocess_exec(
        "ps",
        "-axo",
        "pid=,ppid=,args=",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise OSError(f"ps failed: {stderr.decode('utf-8').strip()}")

    processes: list[tuple[int, int, str]] = []
    for row in stdout.decode("utf-8", errors="replace").splitlines():
        fields = row.split(None, 2)
        args = fields[2] if len(fields) == 3 else ""
        processes.append((int(fields[0]), int(fields[1]), args))
    return processes


def _content_blocks(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The message's content blocks. A plain-string content has none."""
    content = (record.get("message") or {}).get("content")
    if not isinstance(content, list):
        return []
    return [block for block in content if isinstance(block, dict)]


def _get_tool_use_id(record: dict[str, Any]) -> str:
    """The id of the tool call a tool-result record answers."""
    for block in _content_blocks(record):
        if block.get("type") == "tool_result":
            return block.get("tool_use_id", "")
    return ""


def _get_wakeup_due_at(record: dict[str, Any], block: dict[str, Any]) -> float | None:
    """When a ScheduleWakeup call fires, or None for a call that stops the loop."""
    wakeup = block.get("input") or {}
    if wakeup.get("stop") is True:
        return None
    called_at = datetime.fromisoformat(record["timestamp"]).timestamp()
    return called_at + float(wakeup.get("delaySeconds", 0))


def _is_task_stop(result: dict[str, Any]) -> bool:
    """Whether a tool result is TaskStop confirming it stopped a task."""
    message = result.get("message")
    return (
        "task_id" in result
        and isinstance(message, str)
        and message.startswith("Successfully stopped task")
    )


def _get_launched_task_id(result: dict[str, Any]) -> str | None:
    """The id of the background task a tool result started, if it started one.

    Any result carrying a task id counts, so a tool this doesn't know about
    reads as busy. A foreground subagent's result also carries agentId, and
    only isAsync tells the two apart. SendMessage reviving a finished agent
    reports it as resumedAgentId, and that agent notifies again when done.
    """
    if result.get("isAsync") and result.get("agentId"):
        return result["agentId"]
    return (
        result.get("taskId")
        or result.get("backgroundTaskId")
        or result.get("resumedAgentId")
    )


def _get_ended_task_ids(record: dict[str, Any]) -> Iterator[str]:
    """Yield each task a record's task-notifications report as ended.

    A notification arrives as a queued_command attachment while Claude is
    mid-turn, and as a user message of its own when Claude is idle. A
    Monitor posts events with no status before its last one, so a missing
    status leaves the task running.
    """
    attachment = record.get("attachment") or {}
    if (
        record.get("type") == "attachment"
        and attachment.get("type") == "queued_command"
    ):
        text = attachment.get("prompt")
    elif record.get("type") == "user":
        text = (record.get("message") or {}).get("content")
    else:
        return
    if not isinstance(text, str):
        return

    for match in _NOTIFICATION_RE.finditer(text):
        notification = match.group(1)
        task_id = _TASK_ID_RE.search(notification)
        status = _STATUS_RE.search(notification)
        if task_id and status and status.group(1).strip() in _ENDED_STATUSES:
            yield task_id.group(1).strip()


def _is_cron_live(cron: dict[str, Any], created_at: float, now: float) -> bool:
    """Whether a session cron can still fire.

    Neither kind leaves a CronDelete when it goes on its own. A one-shot
    deletes itself once it fires, and a recurring one once it reaches its
    maxAgeMs. A maxAgeMs of 0 means it never expires.
    """
    if cron.get("recurring", True):
        max_age_ms = cron.get("maxAgeMs", _RECURRING_CRON_MAX_AGE_MS)
        return max_age_ms == 0 or now < created_at + max_age_ms / 1000
    next_fire_at = cron.get("nextFireAt", math.inf) / 1000
    return next_fire_at > now
