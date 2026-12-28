"""System information, utilities, and guarded power-control plugins."""

from __future__ import annotations

import ctypes
import logging
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil
from PIL import ImageGrab

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)

logger = logging.getLogger(__name__)

_TIME_RE = re.compile(
    r"^(?:what\s+time\s+is\s+it|what(?:'s| is)\s+the\s+time|tell\s+me\s+the\s+time|current\s+time|time\s+please|time)$"
)
_DATE_RE = re.compile(
    r"^(?:what(?:'s| is)\s+(?:today'?s?\s+)?date|what\s+day\s+is\s+it|today'?s?\s+date|current\s+date|date)$"
)
_BATTERY_RE = re.compile(
    r"^(?:battery(?:\s+status|\s+level|\s+percentage)?|how\s+much\s+battery(?:\s+is\s+left|\s+do\s+i\s+have)?|check\s+battery)$"
)
_SCREENSHOT_RE = re.compile(
    r"^(?:take\s+a?\s*screenshot|capture\s+(?:the\s+)?screen|screenshot)$"
)
_LOCK_RE = re.compile(
    r"^(?:lock\s+(?:my\s+|the\s+)?(?:screen|computer|pc|laptop|workstation)|lock\s+up)$"
)
_POWER_RE = re.compile(
    r"^(?:shut\s*down|power\s+off|turn\s+off\s+(?:the\s+)?(?:pc|computer|laptop)|restart|reboot|sleep|put\s+(?:the\s+)?(?:pc|computer|laptop)\s+to\s+sleep)(?:\s+(?:the\s+)?(?:pc|computer|laptop|system))?$"
)


def _default_lock_screen() -> None:
    ctypes.windll.user32.LockWorkStation()


class DateTimePlugin(CommandPlugin):
    """Reports the current local time or date."""

    def __init__(self, now_fn: Callable[[], datetime] = datetime.now) -> None:
        self._now = now_fn
        self._spec = CommandSpec(
            name="date_time",
            description="Tell the current local time or today's date.",
            risk=RiskLevel.SAFE,
            parameters={"kind": "'time' or 'date'"},
            examples=["what time is it", "what's today's date"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(regex=_TIME_RE, extractor=lambda _m: {"kind": "time"}),
            CommandPattern(regex=_DATE_RE, extractor=lambda _m: {"kind": "date"}),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        now = self._now()
        kind = str(args.get("kind", "time")).lower()
        if kind == "date":
            formatted = now.strftime("%A, %B %d, %Y").replace(" 0", " ")
            return CommandResult(
                success=True,
                spoken_response=f"Today is {formatted}, sir.",
                data={"kind": "date", "value": formatted},
            )
        formatted = now.strftime("%I:%M %p").lstrip("0")
        return CommandResult(
            success=True,
            spoken_response=f"It's {formatted}, sir.",
            data={"kind": "time", "value": formatted},
        )


class BatteryPlugin(CommandPlugin):
    """Reports current laptop battery percentage and charging state."""

    def __init__(self, battery_fn: Callable[[], Any] = psutil.sensors_battery) -> None:
        self._battery_fn = battery_fn
        self._spec = CommandSpec(
            name="battery_status",
            description="Check the laptop battery level and charging status.",
            risk=RiskLevel.SAFE,
            parameters={},
            examples=["battery status", "how much battery is left"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [CommandPattern(regex=_BATTERY_RE, extractor=lambda _m: {})]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        battery = self._battery_fn()
        if battery is None:
            return CommandResult(
                success=False,
                spoken_response="I couldn't detect a battery on this system, sir.",
            )
        pct = round(battery.percent)
        status = "and charging" if battery.power_plugged else "on battery power"
        return CommandResult(
            success=True,
            spoken_response=f"Battery is at {pct} percent, {status}, sir.",
            data={"percent": pct, "plugged_in": bool(battery.power_plugged)},
        )


class ScreenshotPlugin(CommandPlugin):
    """Captures the primary display into ~/Pictures/Jarvis/."""

    def __init__(
        self,
        save_dir: Path | None = None,
        grab_fn: Callable[[], Any] = ImageGrab.grab,
        now_fn: Callable[[], datetime] = datetime.now,
    ) -> None:
        self._save_dir = save_dir or (Path.home() / "Pictures" / "Jarvis")
        self._grab = grab_fn
        self._now = now_fn
        self._spec = CommandSpec(
            name="take_screenshot",
            description="Take a screenshot and save it to Pictures/Jarvis.",
            risk=RiskLevel.SAFE,
            parameters={},
            examples=["take a screenshot", "capture the screen"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [CommandPattern(regex=_SCREENSHOT_RE, extractor=lambda _m: {})]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        try:
            self._save_dir.mkdir(parents=True, exist_ok=True)
            filename = f"screenshot_{self._now().strftime('%Y%m%d_%H%M%S')}.png"
            out_path = self._save_dir / filename
            img = self._grab()
            img.save(out_path)
        except Exception as exc:
            logger.warning("Screenshot failed: %s", exc)
            return CommandResult(
                success=False,
                spoken_response="I wasn't able to capture the screen, sir.",
            )
        return CommandResult(
            success=True,
            spoken_response="Screenshot saved to your Jarvis pictures folder, sir.",
            data={"path": str(out_path)},
        )


class LockScreenPlugin(CommandPlugin):
    """Locks the Windows workstation."""

    def __init__(self, lock_fn: Callable[[], None] = _default_lock_screen) -> None:
        self._lock_fn = lock_fn
        self._spec = CommandSpec(
            name="lock_screen",
            description="Lock the Windows computer screen.",
            risk=RiskLevel.SAFE,
            parameters={},
            examples=["lock my screen", "lock computer"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [CommandPattern(regex=_LOCK_RE, extractor=lambda _m: {})]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        try:
            self._lock_fn()
        except Exception as exc:
            logger.warning("Lock screen failed: %s", exc)
            return CommandResult(
                success=False,
                spoken_response="I couldn't lock the workstation, sir.",
            )
        return CommandResult(
            success=True,
            spoken_response="Locking your workstation now, sir.",
        )


class PowerControlPlugin(CommandPlugin):
    """Guards shutdown, restart, and sleep commands (disabled by default)."""

    def __init__(self, allow_power_commands: bool = False) -> None:
        self._allow = allow_power_commands
        self._spec = CommandSpec(
            name="power_control",
            description="Shut down, restart, or sleep the computer (disabled by default).",
            risk=RiskLevel.CONFIRM if allow_power_commands else RiskLevel.DISABLED,
            parameters={"action": "'shutdown', 'restart', or 'sleep'"},
            examples=["shut down", "restart computer", "sleep"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        def _extract(m: re.Match[str]) -> dict[str, str]:
            text = m.group(0)
            if "restart" in text or "reboot" in text:
                return {"action": "restart"}
            if "sleep" in text:
                return {"action": "sleep"}
            return {"action": "shutdown"}

        return [CommandPattern(regex=_POWER_RE, extractor=_extract)]

    def confirm_prompt(self, args: dict[str, Any]) -> str:
        action = str(args.get("action", "shut down"))
        return f"Are you certain you want me to {action} the computer, sir?"

    def execute(self, args: dict[str, Any]) -> CommandResult:
        if not self._allow:
            return CommandResult(
                success=False,
                spoken_response=(
                    "Power controls are disabled for safety, sir. "
                    "You can enable them in config.yaml if you wish."
                ),
            )
        return CommandResult(
            success=False,
            spoken_response="Power action execution is not configured yet, sir.",
        )
