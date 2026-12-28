"""Persistent teachable knowledge store for Jarvis/Ultron rules, corrections, and workflows."""

from __future__ import annotations

import difflib
import json
import logging
import os
import re
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

VALID_CATEGORIES: frozenset[str] = frozenset({"rule", "workflow", "correction"})
_ID_RE = re.compile(r"^L(\d+)$", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9]+")


def _now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def _normalize_category(category: str) -> str:
    low = (category or "").strip().lower()
    return low if low in VALID_CATEGORIES else "rule"


def _normalize_app(app: str) -> str:
    low = (app or "").strip().lower()
    return low if low else "general"


def _derive_title(instruction: str) -> str:
    words = [w for w in re.split(r"\s+", instruction.strip()) if w]
    return " ".join(words[:5]).rstrip(".,!?;:") or "Learned rule"


@dataclass
class Lesson:
    """A single persistent rule, correction, or step-by-step workflow taught by the user."""

    id: str
    category: str
    title: str
    app: str
    trigger: str
    instruction: str
    mistake: str
    created_at: str
    updated_at: str
    reinforcements: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Lesson:
        return cls(
            id=str(raw.get("id") or "L000").strip(),
            category=_normalize_category(str(raw.get("category") or "rule")),
            title=str(raw.get("title") or "Learned rule").strip(),
            app=_normalize_app(str(raw.get("app") or "general")),
            trigger=str(raw.get("trigger") or "").strip(),
            instruction=str(raw.get("instruction") or "").strip(),
            mistake=str(raw.get("mistake") or "").strip(),
            created_at=str(raw.get("created_at") or _now_stamp()).strip(),
            updated_at=str(raw.get("updated_at") or _now_stamp()).strip(),
            reinforcements=max(1, int(raw.get("reinforcements", 1) or 1)),
        )


def _write_text_atomic(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}_", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        last_exc: OSError | None = None
        for attempt in range(5):
            try:
                os.replace(tmp_name, target)
                return
            except PermissionError as exc:
                last_exc = exc
                time.sleep(0.05 * (attempt + 1))
        # OneDrive can briefly lock renames of synced files; fall back to in-place write.
        try:
            target.write_text(content, encoding="utf-8")
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            return
        except OSError:
            if last_exc is not None:
                raise last_exc
            raise
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _render_markdown(lessons: list[Lesson]) -> str:
    lines: list[str] = [
        "# Jarvis Learned Rules & Workflows",
        "",
        "This file is automatically synced from `learned/lessons.json` whenever you teach Jarvis something new.",
        "Jarvis reads these rules on every session start and hot-reloads them mid-session.",
        "",
    ]
    if not lessons:
        lines.append("_No learned rules yet. Tell Jarvis how you want something done and it will save it here._")
        lines.append("")
        return "\n".join(lines)

    ordered = sorted(
        lessons, key=lambda item: (item.updated_at, item.reinforcements, item.id), reverse=True
    )
    for item in ordered:
        lines.append(f"## {item.id} — {item.title}")
        lines.append(f"- **Category:** {item.category}")
        lines.append(f"- **App:** {item.app}")
        if item.trigger:
            lines.append(f"- **When:** {item.trigger}")
        lines.append(f"- **Do this:** {item.instruction}")
        if item.mistake:
            lines.append(f"- **Avoid mistake:** {item.mistake}")
        lines.append(f"- **Updated:** {item.updated_at} (reinforced {item.reinforcements}x)")
        lines.append("")
    return "\n".join(lines)


class LearningStore:
    """Thread-safe JSON + Markdown store for persistent voice-taught lessons."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.learned_dir = self.root_dir / "learned"
        self.json_path = self.learned_dir / "lessons.json"
        self.markdown_path = self.root_dir / "LEARNED.md"
        self._raw_dir = self.root_dir / "_raw"
        self._lock = threading.Lock()

    def _assert_safe_target(self, target: Path) -> None:
        resolved = target.resolve()
        raw_resolved = self._raw_dir.resolve()
        if resolved == raw_resolved or raw_resolved in resolved.parents:
            raise ValueError(f"Refusing to write inside read-only _raw directory: {target}")

    def ensure_initialized(self) -> None:
        with self._lock:
            self._assert_safe_target(self.json_path)
            self._assert_safe_target(self.markdown_path)
            self.learned_dir.mkdir(parents=True, exist_ok=True)

    def _load_unlocked(self) -> list[Lesson]:
        if not self.json_path.exists():
            return []
        try:
            raw = json.loads(self.json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read lessons store %s: %s", self.json_path, exc)
            return []
        if not isinstance(raw, list):
            return []
        lessons: list[Lesson] = []
        for entry in raw:
            if isinstance(entry, dict) and str(entry.get("instruction") or "").strip():
                lessons.append(Lesson.from_dict(entry))
        return lessons

    def _save_unlocked(self, lessons: list[Lesson]) -> None:
        self._assert_safe_target(self.json_path)
        self._assert_safe_target(self.markdown_path)
        self.learned_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps([item.to_dict() for item in lessons], indent=2, ensure_ascii=False)
        _write_text_atomic(self.json_path, payload + "\n")
        _write_text_atomic(self.markdown_path, _render_markdown(lessons))

    def _next_id(self, lessons: list[Lesson]) -> str:
        max_num = 0
        for item in lessons:
            match = _ID_RE.match(item.id.strip())
            if match:
                max_num = max(max_num, int(match.group(1)))
        return f"L{max_num + 1:03d}"

    def learn(
        self,
        title: str,
        instruction: str,
        *,
        category: str = "rule",
        app: str = "general",
        trigger: str = "",
        mistake: str = "",
    ) -> tuple[Lesson, bool]:
        """Create a new lesson or reinforce/update an existing matching lesson."""
        clean_instruction = (instruction or "").strip()
        if not clean_instruction:
            raise ValueError("Lesson instruction cannot be empty")
        clean_title = (title or "").strip() or _derive_title(clean_instruction)
        norm_category = _normalize_category(category)
        norm_app = _normalize_app(app)
        clean_trigger = (trigger or "").strip()
        clean_mistake = (mistake or "").strip()
        stamp = _now_stamp()

        with self._lock:
            lessons = self._load_unlocked()
            new_key = f"{clean_title} {clean_trigger}".strip().lower()
            new_title_low = clean_title.lower()

            match_item: Lesson | None = None
            for existing in lessons:
                if existing.app != norm_app:
                    continue
                existing_title_low = existing.title.strip().lower()
                if existing_title_low == new_title_low:
                    match_item = existing
                    break
                title_ratio = difflib.SequenceMatcher(None, existing_title_low, new_title_low).ratio()
                if title_ratio >= 0.78:
                    match_item = existing
                    break
                existing_key = f"{existing.title} {existing.trigger}".strip().lower()
                if new_key and existing_key:
                    ratio = difflib.SequenceMatcher(None, existing_key, new_key).ratio()
                    if ratio >= 0.78:
                        match_item = existing
                        break

            if match_item is not None:
                match_item.category = norm_category
                match_item.instruction = clean_instruction
                if clean_trigger:
                    match_item.trigger = clean_trigger
                if clean_mistake:
                    match_item.mistake = clean_mistake
                match_item.updated_at = stamp
                match_item.reinforcements += 1
                self._save_unlocked(lessons)
                return (match_item, False)

            lesson = Lesson(
                id=self._next_id(lessons),
                category=norm_category,
                title=clean_title,
                app=norm_app,
                trigger=clean_trigger,
                instruction=clean_instruction,
                mistake=clean_mistake,
                created_at=stamp,
                updated_at=stamp,
                reinforcements=1,
            )
            lessons.append(lesson)
            self._save_unlocked(lessons)
            return (lesson, True)

    def list_lessons(self, app: str = "", query: str = "") -> list[Lesson]:
        """List stored lessons filtered by optional app and keyword query."""
        app_filter = (app or "").strip().lower()
        q_filter = (query or "").strip().lower()
        q_tokens = _WORD_RE.findall(q_filter) if q_filter else []

        with self._lock:
            lessons = self._load_unlocked()

        filtered: list[Lesson] = []
        for item in lessons:
            if app_filter and app_filter not in item.app.lower():
                continue
            if q_filter:
                haystack = " ".join(
                    (item.id, item.category, item.title, item.app, item.trigger, item.instruction, item.mistake)
                ).lower()
                if q_filter not in haystack and not (q_tokens and all(tok in haystack for tok in q_tokens)):
                    continue
            filtered.append(item)

        filtered.sort(
            key=lambda item: (item.updated_at, item.reinforcements, item.id),
            reverse=True,
        )
        return filtered

    def forget(self, query: str) -> Lesson | None:
        """Delete a lesson by exact ID (e.g. 'L001') or best matching keywords."""
        clean = (query or "").strip()
        if not clean:
            return None
        needle = clean.lower()
        tokens = _WORD_RE.findall(needle)

        with self._lock:
            lessons = self._load_unlocked()
            if not lessons:
                return None

            # 1. Exact ID match first.
            for idx, item in enumerate(lessons):
                if item.id.lower() == needle:
                    removed = lessons.pop(idx)
                    self._save_unlocked(lessons)
                    return removed

            # 2. Best positive match on title, trigger, app, or instruction.
            best_idx = -1
            best_score = 0.0
            for idx, item in enumerate(lessons):
                title_low = item.title.lower()
                blob = " ".join((item.title, item.trigger, item.app, item.instruction)).lower()
                score = 0.0
                if title_low == needle:
                    score = 10.0
                elif needle in title_low:
                    score = 6.0
                elif needle in blob:
                    score = 4.0
                elif tokens:
                    hits = sum(1 for tok in tokens if tok in blob)
                    if hits > 0:
                        title_hits = sum(1 for tok in tokens if tok in title_low)
                        score = (hits / len(tokens)) * 2.0 + title_hits * 0.8
                if score > best_score:
                    best_score = score
                    best_idx = idx

            if best_idx >= 0 and best_score >= 0.8:
                removed = lessons.pop(best_idx)
                self._save_unlocked(lessons)
                return removed
            return None

    def format_for_prompt(self, max_chars: int = 3500) -> str:
        """Format learned rules as compact high-signal bullets for LLM system instructions."""
        lessons = self.list_lessons()
        if not lessons:
            return ""

        lines: list[str] = []
        used = 0
        for item in lessons:
            when_prefix = f"When {item.trigger} -> " if item.trigger else ""
            mistake_suffix = f" (Avoid: {item.mistake})" if item.mistake else ""
            line = (
                f"- [{item.id} | {item.category} | app:{item.app}] "
                f"{item.title}: {when_prefix}{item.instruction}{mistake_suffix}"
            )
            extra = len(line) + (1 if lines else 0)
            if used + extra > max_chars:
                break
            lines.append(line)
            used += extra
        return "\n".join(lines)
