"""Persistent voice routines / multi-step macro store."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from jarvis.memory.learner import _write_text_atomic

logger = logging.getLogger(__name__)


def _now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


@dataclass
class Routine:
    """Named sequence of safe Jarvis command calls."""

    name: str
    description: str
    steps: list[dict[str, Any]]
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Routine:
        raw_steps = raw.get("steps")
        steps = [dict(s) for s in raw_steps if isinstance(s, dict) and s.get("tool")] if isinstance(raw_steps, list) else []
        return cls(
            name=str(raw.get("name") or "").strip().lower(),
            description=str(raw.get("description") or "").strip(),
            steps=steps,
            updated_at=str(raw.get("updated_at") or _now_stamp()).strip(),
        )


def _render_routines_md(routines: list[Routine]) -> str:
    lines = [
        "# Jarvis Voice Routines",
        "",
        "Multi-step safe routines synced automatically from `routines/routines.json`.",
        "",
    ]
    if not routines:
        lines.append("_No routines saved yet. Say 'save a routine' or configure one via Jarvis._")
        lines.append("")
        return "\n".join(lines)
    for r in sorted(routines, key=lambda x: x.name):
        lines.append(f"## {r.name.title()}")
        if r.description:
            lines.append(f"- **Description:** {r.description}")
        lines.append(f"- **Updated:** {r.updated_at}")
        for idx, step in enumerate(r.steps, start=1):
            lines.append(f"  {idx}. `{step.get('tool')}` {json.dumps(step.get('args') or {})}")
        lines.append("")
    return "\n".join(lines)


class RoutineStore:
    """Thread-safe JSON + Markdown store for voice-activated routines."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.routines_dir = self.root_dir / "routines"
        self.json_path = self.routines_dir / "routines.json"
        self.markdown_path = self.root_dir / "ROUTINES.md"
        self._raw_dir = self.root_dir / "_raw"
        self._lock = threading.Lock()

    def _assert_safe(self, target: Path) -> None:
        resolved = target.resolve()
        raw_res = self._raw_dir.resolve()
        if resolved == raw_res or raw_res in resolved.parents:
            raise ValueError(f"Refusing to write inside _raw/: {target}")

    def ensure_initialized(self) -> None:
        with self._lock:
            self._assert_safe(self.json_path)
            self.routines_dir.mkdir(parents=True, exist_ok=True)

    def _load_unlocked(self) -> list[Routine]:
        if not self.json_path.exists():
            return []
        try:
            data = json.loads(self.json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read routines store %s: %s", self.json_path, exc)
            return []
        if not isinstance(data, list):
            return []
        return [Routine.from_dict(item) for item in data if isinstance(item, dict) and item.get("name")]

    def _save_unlocked(self, routines: list[Routine]) -> None:
        self._assert_safe(self.json_path)
        self._assert_safe(self.markdown_path)
        self.routines_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps([r.to_dict() for r in routines], indent=2, ensure_ascii=False)
        _write_text_atomic(self.json_path, payload + "\n")
        _write_text_atomic(self.markdown_path, _render_routines_md(routines))

    def save(self, name: str, steps: list[dict[str, Any]], description: str = "") -> Routine:
        clean_name = (name or "").strip().lower()
        if not clean_name:
            raise ValueError("Routine name cannot be empty")
        clean_steps = [
            {"tool": str(s["tool"]).strip(), "args": dict(s.get("args") or {})}
            for s in steps
            if isinstance(s, dict) and str(s.get("tool") or "").strip()
        ]
        if not clean_steps:
            raise ValueError("Routine must contain at least one step")

        stamp = _now_stamp()
        with self._lock:
            routines = self._load_unlocked()
            for item in routines:
                if item.name == clean_name:
                    item.steps = clean_steps
                    if description.strip():
                        item.description = description.strip()
                    item.updated_at = stamp
                    self._save_unlocked(routines)
                    return item
            created = Routine(
                name=clean_name,
                description=description.strip(),
                steps=clean_steps,
                updated_at=stamp,
            )
            routines.append(created)
            self._save_unlocked(routines)
            return created

    def get(self, name: str) -> Routine | None:
        clean = (name or "").strip().lower()
        if not clean:
            return None
        with self._lock:
            routines = self._load_unlocked()
        for r in routines:
            if r.name == clean:
                return r
        for r in routines:
            if clean in r.name or r.name in clean:
                return r
        return None

    def list_routines(self) -> list[Routine]:
        with self._lock:
            return sorted(self._load_unlocked(), key=lambda r: r.name)

    def delete(self, name: str) -> Routine | None:
        clean = (name or "").strip().lower()
        if not clean:
            return None
        with self._lock:
            routines = self._load_unlocked()
            for idx, r in enumerate(routines):
                if r.name == clean:
                    removed = routines.pop(idx)
                    self._save_unlocked(routines)
                    return removed
        return None

    def format_for_prompt(self, max_chars: int = 1200) -> str:
        routines = self.list_routines()
        if not routines:
            return ""
        lines: list[str] = []
        used = 0
        for r in routines:
            summary = r.description or f"{len(r.steps)} steps"
            line = f"- {r.name}: {summary}"
            extra = len(line) + (1 if lines else 0)
            if used + extra > max_chars:
                break
            lines.append(line)
            used += extra
        return "\n".join(lines)
