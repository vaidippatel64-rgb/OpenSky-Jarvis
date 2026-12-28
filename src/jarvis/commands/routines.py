"""Voice routine / multi-step macro execution plugin (SAFE tools only)."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.memory.routines import RoutineStore

logger = logging.getLogger(__name__)

_MODE_RUN_RE = re.compile(r"^(?:activate|start|run|enable)\s+(.+?\s+mode)$")
_ROUTINE_RUN_RE = re.compile(r"^run\s+routine\s+(.+)$")
_ROUTINE_LIST_RE = re.compile(r"^list\s+(?:my\s+)?routines$")


class RoutineControlPlugin(CommandPlugin):
    """Runs, saves, lists, and deletes multi-step SAFE routines."""

    def __init__(
        self,
        store: RoutineStore,
        registry_getter: Callable[[], Any],
    ) -> None:
        self._store = store
        self._get_registry = registry_getter
        self._spec = CommandSpec(
            name="routine_control",
            description=(
                "Run, save, list, or delete multi-step voice routines/modes "
                "(e.g. 'study mode', 'coding mode'). Only SAFE commands are allowed inside routines."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'run', 'save', 'list', or 'delete'.",
                "name": "Routine name (e.g. 'study mode', 'coding mode').",
                "steps_json": "JSON array of safe steps like '[{\"tool\": \"open_app\", \"args\": {\"app\": \"obsidian\"}}]' for action='save'.",
                "description": "Optional short description of what the routine does.",
            },
            examples=["activate study mode", "run routine coding mode", "list my routines"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_MODE_RUN_RE,
                extractor=lambda m: {"action": "run", "name": m.group(1).strip().lower()},
            ),
            CommandPattern(
                regex=_ROUTINE_RUN_RE,
                extractor=lambda m: {"action": "run", "name": m.group(1).strip().lower()},
            ),
            CommandPattern(
                regex=_ROUTINE_LIST_RE,
                extractor=lambda _m: {"action": "list"},
            ),
        ]

    def can_handle_direct(self, args: dict[str, Any]) -> bool:
        if args.get("action") == "list":
            return True
        name = str(args.get("name") or "").strip().lower()
        return bool(name and self._store.get(name) is not None)

    def _validate_safe_steps(self, steps: list[dict[str, Any]]) -> tuple[bool, str]:
        registry = self._get_registry()
        for step in steps:
            if not isinstance(step, dict):
                return (False, "Each routine step must be a JSON object.")
            tool_name = str(step.get("tool") or "").strip()
            if not tool_name:
                return (False, "Each routine step must specify a 'tool' name.")
            if tool_name == "routine_control":
                return (False, "Routines cannot call routine_control recursively.")
            plugin = registry.get(tool_name)
            if plugin is None:
                return (False, f"Unknown tool '{tool_name}' in routine.")
            if plugin.spec.risk != RiskLevel.SAFE:
                return (
                    False,
                    f"Tool '{tool_name}' requires confirmation or is disabled, so it cannot run in a routine.",
                )
        return (True, "")

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "list").strip().lower()
        name = str(args.get("name") or "").strip().lower()

        if action == "list":
            routines = self._store.list_routines()
            if not routines:
                return CommandResult(
                    success=True,
                    spoken_response="You don't have any saved routines yet, sir.",
                    data={"routines": [], "count": 0},
                )
            names = ", ".join(r.name.title() for r in routines[:6])
            return CommandResult(
                success=True,
                spoken_response=f"You have {len(routines)} routines: {names}, sir.",
                data={"count": len(routines), "routines": [r.to_dict() for r in routines]},
            )

        if action == "delete":
            if not name:
                return CommandResult(success=False, spoken_response="Which routine should I delete, sir?")
            removed = self._store.delete(name)
            if removed is None:
                return CommandResult(success=False, spoken_response=f"I couldn't find a routine named {name}, sir.")
            return CommandResult(
                success=True,
                spoken_response=f"Deleted routine '{removed.name}', sir.",
                data={"deleted": removed.name},
            )

        if action == "save":
            if not name:
                return CommandResult(success=False, spoken_response="What should I name this routine, sir?")
            raw_steps = args.get("steps_json")
            if isinstance(raw_steps, list):
                steps = raw_steps
            else:
                try:
                    steps = json.loads(str(raw_steps or "[]"))
                except json.JSONDecodeError:
                    return CommandResult(
                        success=False,
                        spoken_response="I couldn't parse the routine steps JSON, sir.",
                    )
            if not isinstance(steps, list) or not steps:
                return CommandResult(
                    success=False,
                    spoken_response="Please provide at least one step for the routine, sir.",
                )
            ok, err = self._validate_safe_steps(steps)
            if not ok:
                return CommandResult(success=False, spoken_response=err)
            desc = str(args.get("description") or "").strip()
            saved = self._store.save(name, steps, description=desc)
            return CommandResult(
                success=True,
                spoken_response=f"Saved routine '{saved.name.title()}' with {len(saved.steps)} steps, sir.",
                data=saved.to_dict(),
            )

        if action == "run":
            if not name:
                return CommandResult(success=False, spoken_response="Which routine should I run, sir?")
            routine = self._store.get(name)
            if routine is None:
                return CommandResult(
                    success=False,
                    spoken_response=f"I don't have a saved routine called {name}, sir.",
                )
            ok, err = self._validate_safe_steps(routine.steps)
            if not ok:
                return CommandResult(success=False, spoken_response=err)
            registry = self._get_registry()
            executed: list[dict[str, Any]] = []
            for step in routine.steps:
                t_name = str(step["tool"]).strip()
                t_args = dict(step.get("args") or {})
                plugin = registry.get(t_name)
                try:
                    res = plugin.execute(t_args)
                    executed.append({"tool": t_name, "ok": res.success, "message": res.spoken_response})
                except Exception as exc:
                    logger.warning("Routine %r step %r failed: %s", routine.name, t_name, exc)
                    executed.append({"tool": t_name, "ok": False, "error": str(exc)})
            ok_count = sum(1 for item in executed if item["ok"])
            return CommandResult(
                success=ok_count > 0,
                spoken_response=f"Activated {routine.name.title()} ({ok_count} of {len(executed)} steps ready), sir.",
                data={"routine": routine.name, "results": executed},
            )

        return CommandResult(
            success=False,
            spoken_response="Unknown routine action, sir. Use run, save, list, or delete.",
        )
