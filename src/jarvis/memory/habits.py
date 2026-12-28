"""Persistent habit streak tracker and daily journal markdown store."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    for attempt in range(5):
        try:
            tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, path)
            return
        except OSError:
            if attempt == 4:
                path.write_text(content, encoding="utf-8")
                tmp.unlink(missing_ok=True)
                return
            time.sleep(0.05 * (attempt + 1))


@dataclass
class HabitRecord:
    name: str
    streak: int = 0
    best_streak: int = 0
    last_done_date: str = ""
    history: list[str] = field(default_factory=list)


def _compute_streak(dates: list[str], today: date) -> int:
    if not dates:
        return 0
    parsed = sorted({date.fromisoformat(d) for d in dates if d}, reverse=True)
    if not parsed:
        return 0
    if parsed[0] < today - timedelta(days=1):
        return 0
    streak = 1
    for i in range(1, len(parsed)):
        if parsed[i - 1] - parsed[i] == timedelta(days=1):
            streak += 1
        else:
            break
    return streak


class HabitStore:
    """Stores habits, consecutive-day streaks, and daily wrap-up journals."""

    def __init__(self, memory_dir: Path) -> None:
        self._mem_dir = Path(memory_dir)
        self._json_path = self._mem_dir / "habits" / "habits.json"
        self._md_path = self._mem_dir / "HABITS.md"
        self._journal_dir = self._mem_dir / "journal"
        self._lock = threading.Lock()
        self._habits: dict[str, HabitRecord] = {}
        self._load()

    def _load(self) -> None:
        if not self._json_path.exists():
            return
        try:
            raw = json.loads(self._json_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, dict) and item.get("name"):
                        key = str(item["name"]).strip().lower()
                        self._habits[key] = HabitRecord(
                            name=str(item["name"]).strip(),
                            streak=int(item.get("streak", 0)),
                            best_streak=int(item.get("best_streak", 0)),
                            last_done_date=str(item.get("last_done_date") or ""),
                            history=list(item.get("history") or []),
                        )
        except Exception as exc:
            logger.debug("Could not load habits.json (%s).", exc)

    def _save_locked(self) -> None:
        ordered = sorted(self._habits.values(), key=lambda h: h.name.lower())
        _write_text_atomic(self._json_path, json.dumps([asdict(h) for h in ordered], indent=2, ensure_ascii=False))
        lines = ["# Daily Habits & Streaks", ""]
        if not ordered:
            lines.append("_No habits tracked yet._")
        for h in ordered:
            lines.append(f"- **{h.name}** — streak: **{h.streak}** day(s) (best: {h.best_streak}, last: {h.last_done_date or 'never'})")
        _write_text_atomic(self._md_path, "\n".join(lines) + "\n")

    def add_habit(self, name: str) -> HabitRecord:
        clean = " ".join((name or "").strip().split())
        if not clean:
            raise ValueError("Habit name cannot be empty.")
        key = clean.lower()
        with self._lock:
            if key in self._habits:
                return self._habits[key]
            rec = HabitRecord(name=clean)
            self._habits[key] = rec
            self._save_locked()
            return rec

    def check_in(self, name: str, today: date | None = None) -> HabitRecord:
        clean = " ".join((name or "").strip().split())
        if not clean:
            raise ValueError("Habit name cannot be empty.")
        day = today or date.today()
        iso = day.isoformat()
        key = clean.lower()
        with self._lock:
            rec = self._habits.get(key)
            if rec is None:
                rec = HabitRecord(name=clean)
                self._habits[key] = rec
            if iso not in rec.history:
                rec.history.append(iso)
                rec.history = sorted(set(rec.history))[-365:]
            rec.last_done_date = iso
            rec.streak = _compute_streak(rec.history, day)
            rec.best_streak = max(rec.best_streak, rec.streak)
            self._save_locked()
            return rec

    def delete_habit(self, name: str) -> bool:
        key = (name or "").strip().lower()
        with self._lock:
            removed = self._habits.pop(key, None) is not None
            if removed:
                self._save_locked()
            return removed

    def list_habits(self, today: date | None = None) -> list[dict[str, Any]]:
        day = today or date.today()
        with self._lock:
            out: list[dict[str, Any]] = []
            for h in sorted(self._habits.values(), key=lambda r: r.name.lower()):
                live_streak = _compute_streak(h.history, day)
                out.append(
                    {
                        "name": h.name,
                        "streak": live_streak,
                        "best_streak": max(h.best_streak, live_streak),
                        "last_done_date": h.last_done_date,
                        "done_today": day.isoformat() in h.history,
                    }
                )
            return out

    def write_daily_wrapup(self, notes: str = "", today: date | None = None) -> tuple[Path, dict[str, Any]]:
        day = today or date.today()
        habits = self.list_habits(today=day)
        done = [h["name"] for h in habits if h["done_today"]]
        missed = [h["name"] for h in habits if not h["done_today"]]
        lines = [
            f"# Daily Wrap-Up — {day.isoformat()}",
            "",
            f"- **Completed habits ({len(done)}):** {', '.join(done) if done else 'None yet'}",
            f"- **Remaining habits ({len(missed)}):** {', '.join(missed) if missed else 'All done!'}",
            "",
            "## Reflection & Notes",
            (notes.strip() if notes.strip() else "No additional notes recorded."),
            "",
        ]
        path = self._journal_dir / f"{day.isoformat()}.md"
        _write_text_atomic(path, "\n".join(lines))
        return (path, {"date": day.isoformat(), "completed": done, "remaining": missed, "journal_path": str(path)})
