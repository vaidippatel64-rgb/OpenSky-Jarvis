"""Daily wrap-up and habit streak tracker command plugin."""

from __future__ import annotations

import re
from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.memory.habits import HabitStore

_WRAPUP_RE = re.compile(r"^(?:daily\s+wrap\s*-?\s*up|end\s+of\s+day\s+summary)$")
_LIST_HABITS_RE = re.compile(r"^(?:list|show)\s+(?:my\s+)?habits(?:\s+and\s+streaks)?$")


class HabitTrackerPlugin(CommandPlugin):
    """Tracks daily habits, consecutive streaks, and writes Markdown wrap-up journals."""

    def __init__(self, store: HabitStore) -> None:
        self._store = store
        self._spec = CommandSpec(
            name="habit_tracker",
            description=(
                "Add habits, check in today's progress with consecutive-day streak tracking, "
                "list habits, delete a habit, or generate a daily wrap-up Markdown journal."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'add_habit', 'check_in', 'list_habits', 'delete_habit', or 'daily_wrapup'.",
                "name": "Habit name (e.g. 'Study Physics', 'Coding', 'Workout').",
                "notes": "Optional reflection or summary text for 'daily_wrapup'.",
            },
            examples=["list my habits", "daily wrap-up"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(regex=_WRAPUP_RE, extractor=lambda _m: {"action": "daily_wrapup"}),
            CommandPattern(regex=_LIST_HABITS_RE, extractor=lambda _m: {"action": "list_habits"}),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "list_habits").strip().lower()
        name = str(args.get("name") or "").strip()
        notes = str(args.get("notes") or "").strip()

        if action == "add_habit":
            if not name:
                return CommandResult(success=False, spoken_response="Which habit should I add, sir?")
            rec = self._store.add_habit(name)
            return CommandResult(success=True, spoken_response=f"Added habit '{rec.name}', sir.", data={"name": rec.name, "streak": rec.streak})

        if action == "check_in":
            if not name:
                return CommandResult(success=False, spoken_response="Which habit did you complete, sir?")
            rec = self._store.check_in(name)
            return CommandResult(
                success=True,
                spoken_response=f"Checked in '{rec.name}', sir. You're on a {rec.streak}-day streak!",
                data={"name": rec.name, "streak": rec.streak, "best_streak": rec.best_streak},
            )

        if action == "delete_habit":
            if not name:
                return CommandResult(success=False, spoken_response="Which habit should I remove, sir?")
            ok = self._store.delete_habit(name)
            return CommandResult(
                success=ok,
                spoken_response=f"Removed habit '{name}', sir." if ok else f"I didn't find a habit named '{name}', sir.",
            )

        if action == "list_habits":
            items = self._store.list_habits()
            if not items:
                return CommandResult(success=True, spoken_response="No habits tracked yet, sir.", data={"habits": []})
            summary = ", ".join(f"{h['name']} ({h['streak']}d)" for h in items[:5])
            return CommandResult(success=True, spoken_response=f"Your habits: {summary}, sir.", data={"habits": items})

        if action == "daily_wrapup":
            _path, info = self._store.write_daily_wrapup(notes=notes)
            return CommandResult(
                success=True,
                spoken_response=(
                    f"Daily wrap-up saved, sir. {len(info['completed'])} habit(s) completed, "
                    f"{len(info['remaining'])} remaining."
                ),
                data=info,
            )

        return CommandResult(success=False, spoken_response="Unknown habit_tracker action, sir.")
