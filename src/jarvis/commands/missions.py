"""Mission control command plugin for multi-step goal execution."""

from __future__ import annotations

import json
from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.services.missions import MissionRunner, MissionStore


class MissionControlPlugin(CommandPlugin):
    """Starts, checks, resumes (with confirmation), cancels, and lists autonomous missions."""

    def __init__(self, store: MissionStore, runner: MissionRunner) -> None:
        self._store = store
        self._runner = runner
        self._spec = CommandSpec(
            name="mission_control",
            description=(
                "Run a multi-step autonomous mission safely through registered Jarvis tools. "
                "Automatically pauses for verbal confirmation before any CONFIRM or sensitive step "
                "and hard-blocks DISABLED tools."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'start_mission', 'status', 'resume', 'cancel', or 'list'.",
                "goal": "Short description of the mission goal.",
                "steps_json": 'JSON array of steps like [{"tool": "open_app", "args": {"app": "notepad"}}].',
                "mission_id": "Optional mission ID (e.g. 'M001'); defaults to latest.",
                "confirmed": "Boolean; set true ONLY after verbal confirmation when resuming a paused mission.",
            },
            examples=["start a mission to prep study notes", "mission status"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return []

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "status").strip().lower()
        mission_id = str(args.get("mission_id") or "").strip() or None

        if action == "list":
            items = self._store.list_recent(8)
            if not items:
                return CommandResult(success=True, spoken_response="No missions recorded yet, sir.", data={"missions": []})
            return CommandResult(
                success=True,
                spoken_response=f"Latest mission {items[0]['id']} is {items[0]['status']}, sir.",
                data={"missions": items},
            )

        if action == "status":
            rec = self._store.get(mission_id)
            if rec is None:
                return CommandResult(success=True, spoken_response="There is no active mission, sir.")
            return CommandResult(
                success=True,
                spoken_response=f"Mission {rec.id} ({rec.goal}) is {rec.status}: {rec.current_index} of {len(rec.steps)} steps done, sir.",
                data={"id": rec.id, "goal": rec.goal, "status": rec.status, "done": rec.current_index, "total": len(rec.steps), "pending_prompt": rec.pending_prompt},
            )

        if action == "cancel":
            rec = self._runner.cancel(mission_id)
            if rec is None:
                return CommandResult(success=False, spoken_response="No matching mission to cancel, sir.")
            return CommandResult(success=True, spoken_response=f"Cancelled mission {rec.id}, sir.", data={"id": rec.id, "status": rec.status})

        if action == "resume":
            rec = self._runner.resume(mission_id, confirmed=args.get("confirmed") is True)
            if rec is None:
                return CommandResult(success=False, spoken_response="No matching mission to resume, sir.")
            if rec.status == "paused_for_confirmation":
                return CommandResult(
                    success=False,
                    spoken_response=rec.pending_prompt,
                    data={"needs_confirmation": True, "prompt": rec.pending_prompt, "id": rec.id, "status": rec.status},
                )
            ok = rec.status == "completed"
            return CommandResult(
                success=ok,
                spoken_response=f"Mission {rec.id} finished with status {rec.status}, sir.",
                data={"id": rec.id, "status": rec.status, "done": rec.current_index, "total": len(rec.steps)},
            )

        if action == "start_mission":
            goal = str(args.get("goal") or "").strip()
            raw_steps = args.get("steps_json")
            if isinstance(raw_steps, list):
                steps = raw_steps
            elif isinstance(raw_steps, str) and raw_steps.strip():
                try:
                    steps = json.loads(raw_steps)
                except json.JSONDecodeError as exc:
                    return CommandResult(success=False, spoken_response=f"Invalid steps_json, sir: {exc.msg}.")
            else:
                return CommandResult(success=False, spoken_response="Please provide steps_json for the mission, sir.")
            if not isinstance(steps, list) or not steps:
                return CommandResult(success=False, spoken_response="Mission steps must be a non-empty list, sir.")

            rec = self._runner.start(goal or "Autonomous mission", steps)
            if rec.status == "paused_for_confirmation":
                return CommandResult(
                    success=False,
                    spoken_response=rec.pending_prompt,
                    data={"needs_confirmation": True, "prompt": rec.pending_prompt, "id": rec.id, "status": rec.status, "done": rec.current_index, "total": len(rec.steps)},
                )
            ok = rec.status == "completed"
            return CommandResult(
                success=ok,
                spoken_response=f"Mission {rec.id} is {rec.status} ({rec.current_index}/{len(rec.steps)} steps), sir.",
                data={"id": rec.id, "status": rec.status, "done": rec.current_index, "total": len(rec.steps), "results": rec.results},
            )

        return CommandResult(success=False, spoken_response="Unknown mission_control action, sir.")
