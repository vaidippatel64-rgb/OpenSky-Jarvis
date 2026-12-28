"""Command plugin delegating complex multi-step visual tasks to VisionActionAgent."""

from __future__ import annotations

from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.vision.vision_agent import VisionActionAgent


class DoScreenTaskPlugin(CommandPlugin):
    """Two-brain handoff: delegates tricky/multi-step UI workflows to a dedicated Vision agent."""

    def __init__(self, agent: VisionActionAgent) -> None:
        self._agent = agent
        self._spec = CommandSpec(
            name="do_screen_task",
            description=(
                "Delegate a complex or multi-step visual desktop task to Jarvis's dedicated "
                "full-resolution Vision/Action sub-agent (observes screen with hybrid SoM+OCR, "
                "executes steps, verifies every click, and self-corrects). Use this for multi-step "
                "UI workflows like comparing items in Notepad, navigating multi-screen settings, "
                "or clicking tricky layouts."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "goal": "Clear description of the end goal to accomplish on screen.",
                "max_steps": "Integer maximum observe-act-verify steps (1-8, default 6).",
                "mode": "'drive' (default, executes actions) or 'guide' (draws annotations only, never clicks).",
                "confirmed": "Boolean; set true ONLY after user verbally confirms a sensitive step.",
            },
            examples=["compare top 3 phones on Amazon in Notepad"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return []

    def execute(self, args: dict[str, Any]) -> CommandResult:
        goal = str(args.get("goal") or "").strip()
        try:
            max_steps = int(args.get("max_steps", 6))
        except (TypeError, ValueError):
            max_steps = 6
        confirmed = args.get("confirmed") is True
        mode = str(args.get("mode") or "drive").strip().lower()
        return self._agent.run(goal=goal, max_steps=max_steps, confirmed=confirmed, mode=mode)
