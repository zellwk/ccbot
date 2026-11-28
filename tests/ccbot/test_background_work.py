"""Tests for background_work — whether closing a window would cut work short.

Every record below is copied from a real Claude Code transcript, trimmed to
the fields the parser reads. A wrong "idle" answer kills a background task
mid-run, so each launch shape and each ending is pinned here.
"""

from datetime import datetime

import pytest

from ccbot.background_work import get_background_shell_pids, get_pending_work

NOW = datetime.fromisoformat("2026-11-28T03:00:00.000Z").timestamp()


def tool_use(tool_use_id: str, name: str, tool_input: dict, timestamp: str) -> dict:
    return {
        "type": "assistant",
        "timestamp": timestamp,
        "isSidechain": False,
        "message": {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": tool_use_id,
                    "name": name,
                    "input": tool_input,
                }
            ],
        },
    }


def tool_result(
    tool_use_id: str,
    result: dict,
    content: str = "",
    timestamp: str = "2026-11-28T02:06:13.346Z",
) -> dict:
    return {
        "type": "user",
        "timestamp": timestamp,
        "isSidechain": False,
        "toolUseResult": result,
        "message": {
            "role": "user",
            "content": [
                {"tool_use_id": tool_use_id, "type": "tool_result", "content": content}
            ],
        },
    }


def notification(task_id: str, status: str | None, *, queued: bool) -> dict:
    """A task-notification, queued mid-turn or delivered as its own user turn."""
    status_tag = f"<status>{status}</status>\n" if status else ""
    prompt = (
        "<task-notification>\n"
        f"<task-id>{task_id}</task-id>\n"
        "<tool-use-id>toolu_01TfcgZBsA1Mc6kYDVCbghbS</tool-use-id>\n"
        f"<output-file>/private/tmp/claude-501/tasks/{task_id}.output</output-file>\n"
        f"{status_tag}"
        "<summary>Background command finished</summary>\n"
        "</task-notification>"
    )
    if queued:
        return {
            "type": "attachment",
            "timestamp": "2026-11-28T02:06:18.578Z",
            "attachment": {"type": "queued_command", "prompt": prompt},
        }
    return {
        "type": "user",
        "timestamp": "2026-11-28T02:06:18.744Z",
        "message": {"role": "user", "content": prompt},
    }


def monitor_event(task_id: str) -> dict:
    """A Monitor event: a notification with no status, posted before it ends.

    Claude Code 2.1.332 builds it with a task id and a 'Monitor event: "…"'
    summary, and passes no status.
    """
    return {
        "type": "attachment",
        "timestamp": "2026-11-28T02:07:00.000Z",
        "attachment": {
            "type": "queued_command",
            "prompt": (
                "<task-notification>\n"
                f"<task-id>{task_id}</task-id>\n"
                '<summary>Monitor event: "new main ccbot bridge started"</summary>\n'
                "<event>new main bridge up</event>\n"
                "</task-notification>"
            ),
        },
    }


BACKGROUND_BASH = tool_result(
    "toolu_01TfcgZBsA1Mc6kYDVCbghbS",
    {
        "stdout": "",
        "stderr": "",
        "interrupted": False,
        "isImage": False,
        "noOutputExpected": False,
        "backgroundTaskId": "btdxyvmod",
    },
    "Command running in background with ID: btdxyvmod.",
)

ASYNC_SUBAGENT = tool_result(
    "toolu_01T7hC1LNh5d5wmhBirBs7Tb",
    {
        "isAsync": True,
        "status": "async_launched",
        "agentId": "a52341f0998959cce",
        "description": "Daily WhatsApp sync",
        "canReadOutputFile": True,
    },
)

MONITOR = tool_result(
    "toolu_01Jfju8xNBJ3yGLSp93mVf2D",
    {"taskId": "bztf60jqj", "timeoutMs": 120000, "persistent": False},
)

WORKFLOW = tool_result(
    "toolu_01XhKiRqjT8NvmCFkwHQgJLA",
    {
        "status": "async_launched",
        "taskId": "whkk1nask",
        "taskType": "local_workflow",
        "workflowName": "probe-workflow-record",
        "runId": "wf_76afd443-820",
    },
)

LAUNCHES = [
    pytest.param(BACKGROUND_BASH, "btdxyvmod", id="background-bash"),
    pytest.param(ASYNC_SUBAGENT, "a52341f0998959cce", id="async-subagent"),
    pytest.param(MONITOR, "bztf60jqj", id="monitor"),
    pytest.param(WORKFLOW, "whkk1nask", id="workflow"),
]


class TestBackgroundTasks:
    @pytest.mark.parametrize(("launch", "task_id"), LAUNCHES)
    def test_launch_with_no_ending_is_pending(self, launch: dict, task_id: str):
        assert get_pending_work([launch], NOW) == [f"task {task_id}"]

    @pytest.mark.parametrize(("launch", "task_id"), LAUNCHES)
    @pytest.mark.parametrize("queued", [True, False], ids=["queued", "own-turn"])
    def test_completed_notification_ends_launch(
        self, launch: dict, task_id: str, queued: bool
    ):
        records = [launch, notification(task_id, "completed", queued=queued)]
        assert get_pending_work(records, NOW) == []

    @pytest.mark.parametrize("status", ["failed", "killed", "stopped"])
    def test_every_final_status_ends_a_task(self, status: str):
        records = [BACKGROUND_BASH, notification("btdxyvmod", status, queued=True)]
        assert get_pending_work(records, NOW) == []

    def test_unknown_status_leaves_task_running(self):
        records = [BACKGROUND_BASH, notification("btdxyvmod", "running", queued=True)]
        assert get_pending_work(records, NOW) == ["task btdxyvmod"]

    def test_monitor_event_without_status_leaves_it_running(self):
        records = [MONITOR, monitor_event("bztf60jqj")]
        assert get_pending_work(records, NOW) == ["task bztf60jqj"]

    def test_monitor_ends_on_its_final_notification(self):
        records = [
            MONITOR,
            monitor_event("bztf60jqj"),
            notification("bztf60jqj", "completed", queued=True),
        ]
        assert get_pending_work(records, NOW) == []

    def test_task_stop_ends_task(self):
        stop = tool_result(
            "toolu_01StopStopStop",
            {
                "message": "Successfully stopped task: btdxyvmod (sleep 600)",
                "task_id": "btdxyvmod",
            },
        )
        assert get_pending_work([BACKGROUND_BASH, stop], NOW) == []

    def test_notification_for_another_task_ends_nothing(self):
        records = [BACKGROUND_BASH, notification("b2f03ue6z", "completed", queued=True)]
        assert get_pending_work(records, NOW) == ["task btdxyvmod"]

    def test_foreground_subagent_is_not_background_work(self):
        foreground = tool_result(
            "toolu_01Foreground",
            {"agentId": "a1b2c3d4e5f6a7b8c", "status": "completed", "content": []},
        )
        assert get_pending_work([foreground], NOW) == []

    def test_resumed_agent_runs_again_after_its_first_ending(self):
        resume = tool_result(
            "toolu_01Resume",
            {
                "success": True,
                "message": "Resuming agent a52341f",
                "resumedAgentId": "a52341f0998959cce",
                "revivedAgentId": "a52341f0998959cce",
            },
        )
        records = [
            ASYNC_SUBAGENT,
            notification("a52341f0998959cce", "completed", queued=True),
            resume,
        ]
        assert get_pending_work(records, NOW) == ["task a52341f0998959cce"]

    def test_tool_result_quoting_a_notification_ends_nothing(self):
        quoted = tool_result(
            "toolu_01Quote",
            {"stdout": "", "stderr": ""},
            "<task-notification>\n<task-id>btdxyvmod</task-id>\n"
            "<status>completed</status>\n</task-notification>",
        )
        assert get_pending_work([BACKGROUND_BASH, quoted], NOW) == ["task btdxyvmod"]


class TestScheduleWakeup:
    def test_wakeup_still_ahead_is_pending(self):
        wakeup = tool_use(
            "toolu_01AmUjSjBroDxuxvpay9SooM",
            "ScheduleWakeup",
            {"delaySeconds": 1800, "noop": True, "prompt": "Daily job"},
            "2026-11-28T02:45:00.000Z",
        )
        assert get_pending_work([wakeup], NOW) == ["wakeup due"]

    def test_wakeup_already_past_is_not_pending(self):
        wakeup = tool_use(
            "toolu_01AmUjSjBroDxuxvpay9SooM",
            "ScheduleWakeup",
            {"delaySeconds": 1800, "noop": True, "prompt": "Daily job"},
            "2026-11-28T02:00:00.000Z",
        )
        assert get_pending_work([wakeup], NOW) == []

    def test_stop_cancels_a_wakeup_still_ahead(self):
        records = [
            tool_use(
                "toolu_01AmUjSjBroDxuxvpay9SooM",
                "ScheduleWakeup",
                {"delaySeconds": 1800, "prompt": "Daily job"},
                "2026-11-28T02:45:00.000Z",
            ),
            tool_use(
                "toolu_01R5W2Zo5XRgxZYG66H4W1ye",
                "ScheduleWakeup",
                {"stop": True},
                "2026-11-28T02:50:00.000Z",
            ),
        ]
        assert get_pending_work(records, NOW) == []


CRON_CREATE = [
    tool_use(
        "toolu_01Wg2E3pbcsD9W9G2kWd2XS6",
        "CronCreate",
        {"cron": "*/30 * * * *", "prompt": "Check the deploy", "recurring": True},
        "2026-11-28T02:00:00.000Z",
    ),
    tool_result(
        "toolu_01Wg2E3pbcsD9W9G2kWd2XS6",
        {
            "id": "72b497bc",
            "humanSchedule": "*/30 * * * *",
            "recurring": True,
            "durable": False,
            "nextFireAt": 1795831800000,
        },
    ),
]


def recurring_cron_created_at(timestamp: str, **result_fields) -> list[dict]:
    """A recurring CronCreate call and its result, both at `timestamp`."""
    return [
        tool_use(
            "toolu_01Recurring",
            "CronCreate",
            {"cron": "0 9 * * *", "prompt": "Morning check", "recurring": True},
            timestamp,
        ),
        tool_result(
            "toolu_01Recurring",
            {
                "id": "4c1d9e2a",
                "humanSchedule": "0 9 * * *",
                "recurring": True,
                "durable": False,
                "nextFireAt": 1795856400000,
                **result_fields,
            },
            timestamp=timestamp,
        ),
    ]


class TestCron:
    def test_recurring_cron_under_30_days_old_is_pending(self):
        # Created 29 days 23 hours before NOW
        cron = recurring_cron_created_at("2026-10-29T04:00:00.000Z")
        assert get_pending_work(cron, NOW) == ["cron 4c1d9e2a"]

    def test_recurring_cron_past_30_days_has_expired(self):
        # Created 30 days 1 hour before NOW
        cron = recurring_cron_created_at("2026-10-29T02:00:00.000Z")
        assert get_pending_work(cron, NOW) == []

    def test_recurring_cron_expires_at_its_own_max_age(self):
        # Created 2 days before NOW, with a 1-day maxAgeMs
        cron = recurring_cron_created_at("2026-11-26T03:00:00.000Z", maxAgeMs=86400000)
        assert get_pending_work(cron, NOW) == []

    def test_recurring_cron_with_max_age_zero_never_expires(self):
        cron = recurring_cron_created_at("2026-01-01T00:00:00.000Z", maxAgeMs=0)
        assert get_pending_work(cron, NOW) == ["cron 4c1d9e2a"]

    def test_cron_with_no_delete_is_pending(self):
        assert get_pending_work(CRON_CREATE, NOW) == ["cron 72b497bc"]

    def test_cron_delete_ends_it(self):
        delete = [
            tool_use(
                "toolu_01CronDelete",
                "CronDelete",
                {"id": "72b497bc"},
                "2026-11-28T02:10:00.000Z",
            ),
            tool_result("toolu_01CronDelete", {"id": "72b497bc"}),
        ]
        assert get_pending_work(CRON_CREATE + delete, NOW) == []

    def test_one_shot_that_already_fired_is_not_pending(self):
        one_shot = [
            tool_use(
                "toolu_01OneShot",
                "CronCreate",
                {"cron": "0 8 16 10 *", "prompt": "8am reminder", "recurring": False},
                "2026-10-15T16:51:10.457Z",
            ),
            tool_result(
                "toolu_01OneShot",
                {
                    "id": "72b497bc",
                    "humanSchedule": "0 8 16 10 *",
                    "recurring": False,
                    "durable": False,
                    "nextFireAt": 1792108759673.8687,
                },
            ),
        ]
        assert get_pending_work(one_shot, NOW) == []


# Rows from `ps -axo pid=,ppid=,args=` under a live ccbot window.
PANE_PID = 90504
PROCESSES = [
    (856, 1, "tmux new-session -d -s ccbot"),
    (
        PANE_PID,
        856,
        "claude --agent shiz --settings /Users/zellwk/.ccbot/claude-settings.json",
    ),
    (90611, PANE_PID, "npm exec @brave/brave-search-mcp-server"),
    (90612, PANE_PID, "npm exec @playwright/mcp@latest --headless"),
    (74875, PANE_PID, "caffeinate -i -t 300"),
    (1757, 856, "claude --agent shiz"),
]
BACKGROUND_SHELL = (
    85580,
    PANE_PID,
    (
        "/bin/zsh -c source /Users/zellwk/.claude/shell-snapshots/snapshot-zsh-1795830793203-ajce4c.sh "
        "2>/dev/null || true && eval 'sleep 45'"
    ),
)
OTHER_WINDOW_SHELL = (
    85590,
    1757,
    "/bin/zsh -c source /Users/zellwk/.claude/shell-snapshots/snapshot-zsh-1.sh",
)


class TestBackgroundShells:
    def test_mcp_servers_and_caffeinate_are_not_background_shells(self):
        assert get_background_shell_pids(PANE_PID, PROCESSES) == []

    def test_background_shell_under_claude_is_found(self):
        processes = [*PROCESSES, BACKGROUND_SHELL, (85582, 85580, "sleep 45")]
        assert get_background_shell_pids(PANE_PID, processes) == [85580]

    def test_another_window_shell_is_not_counted(self):
        processes = [*PROCESSES, OTHER_WINDOW_SHELL]
        assert get_background_shell_pids(PANE_PID, processes) == []
