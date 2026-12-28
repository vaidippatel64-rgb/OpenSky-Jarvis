"""Opt-in Photographic Screen Memory command plugin."""

from __future__ import annotations

from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.services.screen_memory import ScreenMemoryService


class ScreenMemoryPlugin(CommandPlugin):
    """Search, view recent snapshots, enable/disable, or wipe local screen memory."""

    def __init__(self, service: ScreenMemoryService) -> None:
        self._service = service
        self._spec = CommandSpec(
            name="screen_memory",
            description=(
                "Search your local opt-in photographic screen memory (SQLite FTS5, 7-day auto-prune, "
                "privacy blocklist). Disabled by default until enabled via voice or tray."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'search', 'recent', 'enable', 'disable', 'status', or 'wipe_all'.",
                "query": "Keyword or phrase to search inside past screen text or window titles.",
                "days": "Integer lookback window in days (default 7).",
                "confirmed": "Boolean; MUST be true after verbal confirmation before 'wipe_all'.",
            },
            examples=["search my screen memory for invoice", "enable screen memory"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return []

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "status").strip().lower()
        query = str(args.get("query") or "").strip()
        try:
            days = max(1, int(args.get("days", 7)))
        except (TypeError, ValueError):
            days = 7

        if action == "enable":
            self._service.set_enabled(True)
            return CommandResult(
                success=True,
                spoken_response="Screen memory enabled, sir. Private apps stay blocked automatically.",
                data=self._service.stats(),
            )
        if action == "disable":
            self._service.set_enabled(False)
            return CommandResult(
                success=True,
                spoken_response="Screen memory paused, sir.",
                data=self._service.stats(),
            )
        if action == "status":
            st = self._service.stats()
            word = "enabled" if st["enabled"] else "disabled"
            return CommandResult(
                success=True,
                spoken_response=f"Screen memory is {word} with {st['snapshots']} snapshot(s) saved, sir.",
                data=st,
            )
        if action == "recent":
            rows = self._service.recent(8)
            if not rows:
                return CommandResult(success=True, spoken_response="No screen snapshots saved yet, sir.", data={"matches": []})
            return CommandResult(
                success=True,
                spoken_response=f"Showing {len(rows)} recent screen snapshot(s), latest from {rows[0]['window_title'] or 'desktop'}, sir.",
                data={"matches": rows},
            )
        if action == "search":
            rows = self._service.search(query, days=days, limit=8)
            if not rows:
                return CommandResult(
                    success=True,
                    spoken_response=f"No screen memory matched '{query}', sir.",
                    data={"matches": []},
                )
            return CommandResult(
                success=True,
                spoken_response=f"Found {len(rows)} screen snapshot(s) mentioning '{query}', latest in {rows[0]['window_title'] or 'desktop'}, sir.",
                data={"matches": rows},
            )
        if action == "wipe_all":
            if args.get("confirmed") is not True:
                prompt = "Shall I permanently wipe all saved screen memory snapshots, sir?"
                return CommandResult(
                    success=False,
                    spoken_response=prompt,
                    data={
                        "needs_confirmation": True,
                        "prompt": prompt,
                        "instruction": "Ask the user verbally first, then re-call screen_memory with action='wipe_all' and confirmed=true.",
                    },
                )
            removed = self._service.wipe_all()
            return CommandResult(
                success=True,
                spoken_response=f"Wiped {removed} screen memory snapshot(s), sir.",
                data={"removed": removed},
            )
        return CommandResult(success=False, spoken_response="Unknown screen_memory action, sir.")
