"""Guardian Watchers command plugin."""

from __future__ import annotations

from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.services.watchers import GuardianWatcherService


class GuardianWatcherPlugin(CommandPlugin):
    """Add, list, remove, or clear proactive background alert rules."""

    def __init__(self, service: GuardianWatcherService) -> None:
        self._service = service
        self._spec = CommandSpec(
            name="guardian_watcher",
            description=(
                "Create background guardian alerts that speak up when screen text appears, "
                "a process finishes/exits, a web page changes, or a file appears."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'add', 'list', 'remove', or 'clear'.",
                "kind": "For 'add': 'screen_text', 'process_exit', 'web_change', or 'file_appear'.",
                "target": "Text, process name (e.g. 'python.exe'), URL, or file path.",
                "label": "Optional human-friendly label for the alert.",
                "rule_id": "Rule ID (e.g. 'W001') for 'remove'.",
                "one_shot": "Boolean; disarm automatically after first alert (default true).",
            },
            examples=["watch for download complete on screen", "list my watchers"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return []

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "list").strip().lower()
        if action == "add":
            try:
                rule = self._service.add_rule(
                    kind=str(args.get("kind") or ""),
                    target=str(args.get("target") or ""),
                    label=str(args.get("label") or ""),
                    one_shot=bool(args.get("one_shot", True)),
                )
            except ValueError as exc:
                return CommandResult(success=False, spoken_response=str(exc))
            return CommandResult(
                success=True,
                spoken_response=f"Watcher {rule.id} armed for {rule.label}, sir.",
                data={"id": rule.id, "kind": rule.kind, "target": rule.target},
            )
        if action == "list":
            rules = self._service.list_rules()
            if not rules:
                return CommandResult(success=True, spoken_response="No active guardian watchers right now, sir.", data={"rules": []})
            names = ", ".join(f"{r['id']}: {r['label']}" for r in rules[:4])
            return CommandResult(success=True, spoken_response=f"Active watchers: {names}, sir.", data={"rules": rules})
        if action == "remove":
            rid = str(args.get("rule_id") or args.get("target") or "").strip()
            ok = self._service.remove_rule(rid)
            return CommandResult(
                success=ok,
                spoken_response=f"Removed watcher {rid}, sir." if ok else f"I didn't find watcher {rid}, sir.",
            )
        if action == "clear":
            count = self._service.clear()
            return CommandResult(success=True, spoken_response=f"Cleared {count} watcher(s), sir.", data={"cleared": count})
        return CommandResult(success=False, spoken_response="Unknown guardian_watcher action, sir.")
