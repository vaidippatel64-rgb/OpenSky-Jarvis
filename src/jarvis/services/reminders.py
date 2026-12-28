"""Persistent background timer, alarm, and Pomodoro reminder scheduler."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from jarvis.memory.learner import _write_text_atomic

logger = logging.getLogger(__name__)

_TIME_RE = re.compile(r"^\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*$", re.IGNORECASE)


@dataclass
class Reminder:
    """A single scheduled timer, alarm, or Pomodoro reminder."""

    id: str
    label: str
    trigger_ts: float
    kind: str = "timer"  # "timer" | "alarm" | "pomodoro"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Reminder:
        return cls(
            id=str(raw.get("id") or "T1"),
            label=str(raw.get("label") or "Reminder"),
            trigger_ts=float(raw.get("trigger_ts") or 0.0),
            kind=str(raw.get("kind") or "timer"),
        )


def parse_alarm_time(time_str: str, now_dt: datetime | None = None) -> datetime:
    """Parse '7:30 am', '14:45', or '6 pm' into the next upcoming datetime."""
    match = _TIME_RE.match(time_str or "")
    if not match:
        raise ValueError(f"Could not understand alarm time: {time_str!r}")
    hour = int(match.group(1))
    minute = int(match.group(2) or 0)
    ampm = (match.group(3) or "").lower()

    if ampm == "pm" and hour < 12:
        hour += 12
    elif ampm == "am" and hour == 12:
        hour = 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid alarm time: {time_str!r}")

    base = now_dt or datetime.now()
    target = base.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= base:
        target += timedelta(days=1)
    return target


class ReminderManager:
    """Thread-safe persistent reminder scheduler firing callbacks on due times."""

    def __init__(
        self,
        storage_path: Path,
        on_fire: Callable[[Reminder], None] | None = None,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self._path = Path(storage_path)
        self._on_fire = on_fire
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._counter = 0
        self._items: list[Reminder] = self._load()

    def _load(self) -> list[Reminder]:
        if not self._path.exists():
            return []
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read reminders from %s: %s", self._path, exc)
            return []
        if not isinstance(raw, list):
            return []
        now = self._clock()
        loaded: list[Reminder] = []
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            item = Reminder.from_dict(entry)
            if item.trigger_ts > now - 30.0:
                loaded.append(item)
                m = re.match(r"^T(\d+)$", item.id)
                if m:
                    self._counter = max(self._counter, int(m.group(1)))
        return loaded

    def _save_unlocked(self) -> None:
        payload = json.dumps([r.to_dict() for r in self._items], indent=2)
        try:
            _write_text_atomic(self._path, payload + "\n")
        except Exception as exc:
            logger.warning("Could not save reminders to %s: %s", self._path, exc)

    def _next_id_unlocked(self) -> str:
        self._counter += 1
        return f"T{self._counter}"

    def add_timer(self, label: str, delay_seconds: float, kind: str = "timer") -> Reminder:
        secs = max(1.0, float(delay_seconds))
        clean_label = (label or "").strip() or ("Pomodoro complete" if kind == "pomodoro" else "Timer finished")
        with self._lock:
            item = Reminder(
                id=self._next_id_unlocked(),
                label=clean_label,
                trigger_ts=self._clock() + secs,
                kind=kind,
            )
            self._items.append(item)
            self._save_unlocked()
            return item

    def add_alarm(self, label: str, time_str: str, now_dt: datetime | None = None) -> Reminder:
        target = parse_alarm_time(time_str, now_dt=now_dt)
        clean_label = (label or "").strip() or f"Alarm for {time_str.strip()}"
        with self._lock:
            item = Reminder(
                id=self._next_id_unlocked(),
                label=clean_label,
                trigger_ts=target.timestamp(),
                kind="alarm",
            )
            self._items.append(item)
            self._save_unlocked()
            return item

    def list_active(self) -> list[Reminder]:
        with self._lock:
            return sorted(self._items, key=lambda r: r.trigger_ts)

    def cancel(self, query_or_id: str) -> Reminder | None:
        needle = (query_or_id or "").strip().lower()
        with self._lock:
            if not self._items:
                return None
            if not needle:
                removed = self._items.pop(0)
                self._save_unlocked()
                return removed
            for idx, r in enumerate(self._items):
                if r.id.lower() == needle:
                    removed = self._items.pop(idx)
                    self._save_unlocked()
                    return removed
            for idx, r in enumerate(self._items):
                if needle in r.label.lower() or needle in r.kind.lower():
                    removed = self._items.pop(idx)
                    self._save_unlocked()
                    return removed
        return None

    def check_due(self) -> list[Reminder]:
        """Pop and fire any reminders whose trigger timestamp has passed."""
        now = self._clock()
        due: list[Reminder] = []
        with self._lock:
            remaining: list[Reminder] = []
            for item in self._items:
                if item.trigger_ts <= now:
                    due.append(item)
                else:
                    remaining.append(item)
            if due:
                self._items = remaining
                self._save_unlocked()

        for item in due:
            if self._on_fire is not None:
                try:
                    self._on_fire(item)
                except Exception as exc:
                    logger.warning("Reminder callback failed for %s: %s", item.id, exc)
        return due

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop, name="JarvisReminders", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _loop(self) -> None:
        while not self._stop_event.wait(1.0):
            try:
                self.check_due()
            except Exception as exc:
                logger.debug("Reminder loop tick error: %s", exc)
