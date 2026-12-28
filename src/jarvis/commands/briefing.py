"""Tony Stark style Morning Briefing aggregating time, weather, battery, reminders, email & calendar."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime
from typing import Any

import psutil

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.commands.web_intel import fetch_weather

_BRIEFING_RE = re.compile(r"^(?:good\s+morning|morning\s+briefing|daily\s+briefing)$")


class MorningBriefingPlugin(CommandPlugin):
    """Compiles a crisp spoken briefing of time, weather, battery, reminders, email & calendar."""

    def __init__(
        self,
        reminder_manager: Any = None,
        google_client: Any = None,
        weather_fn: Callable[[str], dict[str, Any]] = fetch_weather,
        battery_fn: Callable[[], Any] = psutil.sensors_battery,
        now_fn: Callable[[], datetime] = datetime.now,
    ) -> None:
        self._reminders = reminder_manager
        self._google = google_client
        self._weather_fn = weather_fn
        self._battery_fn = battery_fn
        self._now_fn = now_fn
        self._spec = CommandSpec(
            name="morning_briefing",
            description=(
                "Deliver a concise spoken morning/daily briefing with current time & date, "
                "live weather, battery level, active reminders, and Gmail/Calendar highlights when connected."
            ),
            risk=RiskLevel.SAFE,
            parameters={"city": "Optional city name for weather."},
            examples=["good morning", "morning briefing", "daily briefing"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [CommandPattern(regex=_BRIEFING_RE, extractor=lambda _m: {})]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        city = str(args.get("city") or "").strip()
        now = self._now_fn()
        time_str = now.strftime("%I:%M %p").lstrip("0")
        date_str = now.strftime("%A, %B %d")

        hour = now.hour
        greeting = "Good morning" if hour < 12 else ("Good afternoon" if hour < 17 else "Good evening")
        parts: list[str] = [f"{greeting}, sir. It is {time_str} on {date_str}."]
        data: dict[str, Any] = {"time": time_str, "date": date_str}

        # Weather (best-effort)
        try:
            w = self._weather_fn(city)
            parts.append(f"In {w['location']}, it's {w['temp_c']}°C and {str(w['condition']).lower()}.")
            data["weather"] = w
        except Exception:
            pass

        # Battery
        try:
            bat = self._battery_fn()
            if bat is not None:
                pct = round(bat.percent)
                plug = "and charging" if bat.power_plugged else "on battery"
                parts.append(f"Battery is at {pct} percent {plug}.")
                data["battery_pct"] = pct
        except Exception:
            pass

        # Reminders
        if self._reminders is not None:
            try:
                active = self._reminders.list_active()
                data["reminder_count"] = len(active)
                if active:
                    parts.append(f"You have {len(active)} active reminder{'s' if len(active) != 1 else ''}, next up: {active[0].label}.")
            except Exception:
                pass

        # Google Calendar & Gmail (only if configured)
        if self._google is not None and getattr(self._google, "is_configured", False):
            try:
                events = self._google.list_upcoming_events(max_results=3)
                if events:
                    parts.append(f"Next calendar event: {events[0].get('summary', 'Event')}.")
                    data["events"] = events
            except Exception:
                pass
            try:
                mails = self._google.list_emails(max_results=5)
                if mails:
                    parts.append(f"You have {len(mails)} recent emails, latest from {mails[0].get('from', 'a sender').split('<')[0].strip()}.")
                    data["emails"] = len(mails)
            except Exception:
                pass

        return CommandResult(
            success=True,
            spoken_response=" ".join(parts),
            data=data,
        )
