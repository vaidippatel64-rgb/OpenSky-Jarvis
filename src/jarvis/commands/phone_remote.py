"""Phone-to-Laptop Wi-Fi Remote command plugin."""

from __future__ import annotations

from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.services.phone_remote import PhoneRemoteServer


class PhoneRemotePlugin(CommandPlugin):
    """Starts, stops, and checks status of the PIN-protected LAN Phone Remote."""

    def __init__(self, server: PhoneRemoteServer) -> None:
        self._server = server
        self._spec = CommandSpec(
            name="phone_remote",
            description=(
                "Start, stop, or inspect the PIN-protected Wi-Fi Phone Remote web server so your phone "
                "can send commands safely on your local network."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'start', 'stop', or 'status'.",
            },
            examples=["start phone remote", "stop phone remote"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return []

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "status").strip().lower()
        if action == "start":
            st = self._server.start()
            return CommandResult(
                success=True,
                spoken_response=f"Phone remote online at {st['url']}, sir. PIN is {' '.join(st['pin'])}.",
                data=st,
            )
        if action == "stop":
            self._server.stop()
            return CommandResult(success=True, spoken_response="Phone remote shut down, sir.", data=self._server.status())
        if action == "status":
            st = self._server.status()
            msg = f"Phone remote is running at {st['url']}, sir." if st["running"] else "Phone remote is currently off, sir."
            return CommandResult(success=True, spoken_response=msg, data=st)
        return CommandResult(success=False, spoken_response="Unknown phone_remote action, sir.")
