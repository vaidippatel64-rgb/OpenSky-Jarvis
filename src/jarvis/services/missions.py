"""Autonomous Mission Mode store and sequential safety-gated runner."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jarvis.commands.base import RiskLevel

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
class MissionRecord:
    id: str
    goal: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    current_index: int = 0
    status: str = "pending"  # pending | running | paused_for_confirmation | completed | aborted | cancelled | failed
    results: list[dict[str, Any]] = field(default_factory=list)
    pending_prompt: str = ""
    created_at: str = ""
    updated_at: str = ""


class MissionStore:
    """Persists mission state atomically to memory/missions/missions.json + memory/MISSIONS.md."""

    def __init__(self, memory_dir: Path) -> None:
        self._mem_dir = Path(memory_dir)
        self._json_path = self._mem_dir / "missions" / "missions.json"
        self._md_path = self._mem_dir / "MISSIONS.md"
        self._lock = threading.Lock()
        self._missions: list[MissionRecord] = []
        self._next_num = 1
        self._load()

    def _load(self) -> None:
        if not self._json_path.exists():
            return
        try:
            raw = json.loads(self._json_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, dict) and item.get("id"):
                        self._missions.append(
                            MissionRecord(
                                id=str(item["id"]),
                                goal=str(item.get("goal") or ""),
                                steps=list(item.get("steps") or []),
                                current_index=int(item.get("current_index", 0)),
                                status=str(item.get("status") or "pending"),
                                results=list(item.get("results") or []),
                                pending_prompt=str(item.get("pending_prompt") or ""),
                                created_at=str(item.get("created_at") or ""),
                                updated_at=str(item.get("updated_at") or ""),
                            )
                        )
                nums = [int(m.id[1:]) for m in self._missions if m.id.startswith("M") and m.id[1:].isdigit()]
                if nums:
                    self._next_num = max(nums) + 1
        except Exception as exc:
            logger.debug("Could not load missions.json (%s).", exc)

    def _save_locked(self) -> None:
        payload = [asdict(m) for m in self._missions[-30:]]
        _write_text_atomic(self._json_path, json.dumps(payload, indent=2, ensure_ascii=False))
        lines = ["# Autonomous Missions", ""]
        if not self._missions:
            lines.append("_No missions recorded yet._")
        for m in reversed(self._missions[-15:]):
            lines.append(f"- **{m.id}** [{m.status}] — {m.goal} ({m.current_index}/{len(m.steps)} steps)")
        _write_text_atomic(self._md_path, "\n".join(lines) + "\n")

    def create(self, goal: str, steps: list[dict[str, Any]]) -> MissionRecord:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            rec = MissionRecord(
                id=f"M{self._next_num:03d}",
                goal=goal.strip() or "Untitled mission",
                steps=list(steps),
                status="pending",
                created_at=now,
                updated_at=now,
            )
            self._next_num += 1
            self._missions.append(rec)
            self._save_locked()
            return rec

    def update(self, record: MissionRecord) -> None:
        record.updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            for idx, existing in enumerate(self._missions):
                if existing.id == record.id:
                    self._missions[idx] = record
                    break
            else:
                self._missions.append(record)
            self._save_locked()

    def get(self, mission_id: str | None = None) -> MissionRecord | None:
        with self._lock:
            if not self._missions:
                return None
            if not mission_id:
                return self._missions[-1]
            target = mission_id.strip().upper()
            for m in reversed(self._missions):
                if m.id.upper() == target:
                    return m
            return None

    def list_recent(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(m) for m in reversed(self._missions[-max(1, int(limit)) :])]


class MissionRunner:
    """Runs multi-step missions sequentially while pausing on any CONFIRM/sensitive step."""

    def __init__(
        self,
        store: MissionStore,
        registry_getter: Callable[[], Any],
        ui_guard: Any = None,
        max_steps: int = 12,
    ) -> None:
        self._store = store
        self._registry_getter = registry_getter
        self._ui_guard = ui_guard
        self._max_steps = max(1, int(max_steps))

    def start(self, goal: str, steps: list[dict[str, Any]]) -> MissionRecord:
        clipped = list(steps)[: self._max_steps]
        rec = self._store.create(goal, clipped)
        if self._ui_guard is not None and hasattr(self._ui_guard, "clear_takeover"):
            self._ui_guard.clear_takeover()
        return self._run_from_current(rec, confirmed_next=False)

    def resume(self, mission_id: str | None = None, *, confirmed: bool = False) -> MissionRecord | None:
        rec = self._store.get(mission_id)
        if rec is None:
            return None
        if rec.status in ("completed", "cancelled"):
            return rec
        if self._ui_guard is not None and hasattr(self._ui_guard, "clear_takeover"):
            self._ui_guard.clear_takeover()
        return self._run_from_current(rec, confirmed_next=confirmed)

    def cancel(self, mission_id: str | None = None) -> MissionRecord | None:
        rec = self._store.get(mission_id)
        if rec is None:
            return None
        rec.status = "cancelled"
        rec.pending_prompt = ""
        self._store.update(rec)
        return rec

    def _run_from_current(self, rec: MissionRecord, *, confirmed_next: bool) -> MissionRecord:
        registry = self._registry_getter()
        rec.status = "running"
        rec.pending_prompt = ""
        allow_confirm_once = bool(confirmed_next)

        while rec.current_index < len(rec.steps):
            if self._ui_guard is not None and getattr(self._ui_guard, "aborted", False):
                rec.status = "aborted"
                self._store.update(rec)
                return rec

            step = rec.steps[rec.current_index]
            tool_name = str(step.get("tool") or "").strip()
            step_args = dict(step.get("args") or {})
            plugin = registry.get(tool_name) if registry is not None else None
            if plugin is None or tool_name == "mission_control":
                rec.results.append({"step": rec.current_index, "tool": tool_name, "ok": False, "error": "disallowed_or_unknown_tool"})
                rec.status = "failed"
                self._store.update(rec)
                return rec

            if plugin.spec.risk == RiskLevel.DISABLED:
                rec.results.append({"step": rec.current_index, "tool": tool_name, "ok": False, "error": "disabled_for_safety"})
                rec.status = "failed"
                self._store.update(rec)
                return rec

            if plugin.spec.risk == RiskLevel.CONFIRM and not allow_confirm_once:
                rec.status = "paused_for_confirmation"
                rec.pending_prompt = plugin.confirm_prompt(step_args)
                self._store.update(rec)
                return rec

            if allow_confirm_once and "confirmed" not in step_args:
                step_args["confirmed"] = True
            allow_confirm_once = False

            res = plugin.execute(step_args)
            if not res.success and res.data and res.data.get("needs_confirmation"):
                rec.status = "paused_for_confirmation"
                rec.pending_prompt = str(res.data.get("prompt") or res.spoken_response)
                self._store.update(rec)
                return rec

            rec.results.append(
                {
                    "step": rec.current_index,
                    "tool": tool_name,
                    "ok": bool(res.success),
                    "message": res.spoken_response,
                }
            )
            if not res.success:
                rec.status = "failed"
                self._store.update(rec)
                return rec

            rec.current_index += 1
            self._store.update(rec)

        rec.status = "completed"
        rec.pending_prompt = ""
        self._store.update(rec)
        return rec
