"""Focus / Lock-In Mode command plugin."""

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
from jarvis.services.focus_guard import FocusGuardService

_LOCK_IN_RE = re.compile(r"^(?:start\s+)?(?:lock[- ]in|focus)\s+mode(?:\s+for\s+(\d+)\s+min(?:ute)?s?)?$")
_STOP_FOCUS_RE = re.compile(r"^stop\s+(?:lock[- ]in|focus)\s+mode$")


class FocusModePlugin(CommandPlugin):
    """Controls Lock-In distraction monitoring sessions."""

    def __init__(self, service: FocusGuardService) -> None:
        self._service = service
        self._spec = CommandSpec(
            name="focus_mode",
            description=(
                "Start or stop 'Lock-In Mode' (distraction guard) that gently nudges you if distracting "
                "windows open while allowing study/coding exceptions."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'start', 'stop', 'status', 'add_block', or 'allow_keyword'.",
                "duration_minutes": "Integer focus duration in minutes for 'start' (default 25).",
                "goal": "Optional focus session label.",
                "keyword": "Keyword for 'add_block' or 'allow_keyword'.",
            },
            examples=["start lock-in mode for 45 minutes", "stop focus mode"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_LOCK_IN_RE,
                extractor=lambda m: {"action": "start", "duration_minutes": int(m.group(1) or 25)},
            ),
            CommandPattern(regex=_STOP_FOCUS_RE, extractor=lambda _m: {"action": "stop"}),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "status").strip().lower()
        if action == "start":
            try:
                mins = int(args.get("duration_minutes", 25))
            except (TypeError, ValueError):
                mins = 25
            goal = str(args.get("goal") or "Deep Focus").strip()
            st = self._service.start_session(mins, goal=goal)
            return CommandResult(
                success=True,
                spoken_response=f"Lock-In Mode active for {mins} minutes, sir. I'll keep distractions off your screen.",
                data=st,
            )
        if action == "stop":
            st = self._service.stop_session()
            return CommandResult(
                success=True,
                spoken_response=f"Focus mode ended with {st['strikes']} distraction strike(s), sir.",
                data=st,
            )
        if action == "add_block":
            kw = str(args.get("keyword") or "").strip()
            if not kw:
                return CommandResult(success=False, spoken_response="Which distraction keyword should I block, sir?")
            items = self._service.add_blocked(kw)
            return CommandResult(success=True, spoken_response=f"Added '{kw}' to focus blocklist, sir.", data={"blocked_keywords": items})
        if action == "allow_keyword":
            kw = str(args.get("keyword") or "").strip()
            if not kw:
                return CommandResult(success=False, spoken_response="Which keyword should I allow during focus mode, sir?")
            items = self._service.add_allowed(kw)
            return CommandResult(success=True, spoken_response=f"Added '{kw}' to focus allowlist, sir.", data={"allowed_keywords": items})
        if action == "status":
            st = self._service.status()
            if st["active"]:
                msg = f"Lock-In Mode active: {st['remaining_minutes']} minutes left, {st['strikes']} strike(s), sir."
            else:
                msg = "Focus mode is currently off, sir."
            return CommandResult(success=True, spoken_response=msg, data=st)
        return CommandResult(success=False, spoken_response="Unknown focus_mode action, sir.")
