"""Voice command plugin for timers, alarms, Pomodoro sessions, and proactive reminders."""

from __future__ import annotations

import re
import time
from datetime import datetime
from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.services.reminders import ReminderManager

_REMIND_IN_RE = re.compile(
    r"^remind\s+me\s+in\s+(\d+)\s+(second|seconds|minute|minutes|hour|hours)\s+(?:to\s+)?(.+)$"
)
_TIMER_FOR_RE = re.compile(
    r"^set\s+a?\s*timer\s+for\s+(\d+)\s+(second|seconds|minute|minutes|hour|hours)(?:\s+(?:for\s+)?(.+))?$"
)
_POMODORO_RE = re.compile(r"^start\s+a?\s*(?:(\d+)\s*minute\s+)?pomodoro(?:\s+timer)?$")
_LIST_REM_RE = re.compile(r"^(?:list|show)\s+(?:my\s+)?(?:timers|reminders|alarms)$")
_CANCEL_REM_RE = re.compile(r"^cancel\s+(?:the\s+)?(?:timer|reminder|alarm)(?:\s+(.+))?$")


def _to_seconds(amount: int, unit: str) -> int:
    u = unit.lower()
    if u.startswith("hour"):
        return amount * 3600
    if u.startswith("minute"):
        return amount * 60
    return amount


def _format_duration(seconds: float) -> str:
    secs = max(0, round(seconds))
    if secs >= 3600:
        h = secs // 3600
        m = (secs % 3600) // 60
        return f"{h}h {m}m" if m else f"{h} hour{'s' if h != 1 else ''}"
    if secs >= 60:
        m = secs // 60
        return f"{m} minute{'s' if m != 1 else ''}"
    return f"{secs} second{'s' if secs != 1 else ''}"


class ReminderControlPlugin(CommandPlugin):
    """Creates, lists, and cancels proactive timers, alarms, and Pomodoro sessions."""

    def __init__(self, manager: ReminderManager) -> None:
        self._manager = manager
        self._spec = CommandSpec(
            name="reminder_control",
            description=(
                "Set timers, proactive spoken reminders, alarms, or Pomodoro focus sessions. "
                "Jarvis speaks aloud automatically when time is up."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'set_timer', 'start_pomodoro', 'set_alarm', 'list', or 'cancel'.",
                "label": "Short description of the timer/reminder/alarm.",
                "delay_seconds": "Integer duration in seconds for set_timer or start_pomodoro.",
                "time_str": "Clock time string for set_alarm (e.g. '7:30 am', '18:00').",
                "reminder_id": "ID or keywords to cancel when action is 'cancel'.",
            },
            examples=[
                "remind me in 20 minutes to take a break",
                "start a 25 minute pomodoro",
                "list my reminders",
            ],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_REMIND_IN_RE,
                extractor=lambda m: {
                    "action": "set_timer",
                    "delay_seconds": _to_seconds(int(m.group(1)), m.group(2)),
                    "label": m.group(3).strip(),
                },
            ),
            CommandPattern(
                regex=_TIMER_FOR_RE,
                extractor=lambda m: {
                    "action": "set_timer",
                    "delay_seconds": _to_seconds(int(m.group(1)), m.group(2)),
                    "label": (m.group(3) or "Timer").strip(),
                },
            ),
            CommandPattern(
                regex=_POMODORO_RE,
                extractor=lambda m: {
                    "action": "start_pomodoro",
                    "delay_seconds": (int(m.group(1)) if m.group(1) else 25) * 60,
                    "label": "Pomodoro focus session complete",
                },
            ),
            CommandPattern(regex=_LIST_REM_RE, extractor=lambda _m: {"action": "list"}),
            CommandPattern(
                regex=_CANCEL_REM_RE,
                extractor=lambda m: {"action": "cancel", "reminder_id": (m.group(1) or "").strip()},
            ),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "list").strip().lower()
        label = str(args.get("label") or "").strip()

        if action in ("set_timer", "start_pomodoro"):
            raw_delay = args.get("delay_seconds")
            try:
                delay = int(raw_delay) if raw_delay is not None else (1500 if action == "start_pomodoro" else 60)
            except (TypeError, ValueError):
                return CommandResult(success=False, spoken_response="Please specify a valid timer duration in seconds, sir.")
            kind = "pomodoro" if action == "start_pomodoro" else "timer"
            item = self._manager.add_timer(label=label, delay_seconds=max(1, delay), kind=kind)
            dur = _format_duration(delay)
            if kind == "pomodoro":
                reply = f"Starting a {dur} Pomodoro session, sir."
            else:
                reply = f"Timer set for {dur}: {item.label}, sir."
            return CommandResult(success=True, spoken_response=reply, data=item.to_dict())

        if action == "set_alarm":
            time_str = str(args.get("time_str") or "").strip()
            if not time_str:
                return CommandResult(success=False, spoken_response="What time should I set the alarm for, sir?")
            try:
                item = self._manager.add_alarm(label=label, time_str=time_str)
            except ValueError:
                return CommandResult(success=False, spoken_response=f"I couldn't parse '{time_str}' as a clock time, sir.")
            when = datetime.fromtimestamp(item.trigger_ts).strftime("%I:%M %p").lstrip("0")
            return CommandResult(
                success=True,
                spoken_response=f"Alarm set for {when}: {item.label}, sir.",
                data=item.to_dict(),
            )

        if action == "list":
            items = self._manager.list_active()
            if not items:
                return CommandResult(success=True, spoken_response="You have no active timers or reminders, sir.", data={"reminders": [], "count": 0})
            now = time.time()
            parts = [f"{r.label} in {_format_duration(r.trigger_ts - now)}" for r in items[:3]]
            return CommandResult(
                success=True,
                spoken_response=f"You have {len(items)} active reminder{'s' if len(items) != 1 else ''}: {', '.join(parts)}, sir.",
                data={"count": len(items), "reminders": [r.to_dict() for r in items]},
            )

        if action == "cancel":
            query = str(args.get("reminder_id") or label or "").strip()
            removed = self._manager.cancel(query)
            if removed is None:
                return CommandResult(success=False, spoken_response="I couldn't find a matching timer or reminder to cancel, sir.")
            return CommandResult(
                success=True,
                spoken_response=f"Cancelled '{removed.label}', sir.",
                data={"cancelled": removed.to_dict()},
            )

        return CommandResult(success=False, spoken_response="Unknown reminder action, sir.")
