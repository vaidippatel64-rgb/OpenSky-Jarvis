"""Smart file organizer with category preview, confirmation, and safe Undo history."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)

logger = logging.getLogger(__name__)

_CATEGORY_MAP: dict[str, str] = {
    ".pdf": "PDFs",
    ".png": "Images", ".jpg": "Images", ".jpeg": "Images", ".gif": "Images", ".webp": "Images", ".svg": "Images", ".bmp": "Images",
    ".mp4": "Videos", ".mkv": "Videos", ".mov": "Videos", ".avi": "Videos", ".webm": "Videos",
    ".mp3": "Audio", ".wav": "Audio", ".flac": "Audio", ".m4a": "Audio", ".ogg": "Audio",
    ".doc": "Documents", ".docx": "Documents", ".txt": "Documents", ".md": "Documents", ".rtf": "Documents", ".odt": "Documents",
    ".xls": "Spreadsheets", ".xlsx": "Spreadsheets", ".csv": "Spreadsheets", ".ods": "Spreadsheets",
    ".ppt": "Presentations", ".pptx": "Presentations", ".odp": "Presentations",
    ".zip": "Archives", ".rar": "Archives", ".7z": "Archives", ".tar": "Archives", ".gz": "Archives",
    ".exe": "Installers", ".msi": "Installers", ".msix": "Installers", ".dmg": "Installers",
    ".py": "Code", ".js": "Code", ".ts": "Code", ".html": "Code", ".css": "Code", ".json": "Code", ".yaml": "Code", ".yml": "Code", ".cpp": "Code", ".c": "Code", ".java": "Code",
}
_PROTECTED_NAMES: frozenset[str] = frozenset({".env", "desktop.ini", "thumbs.db", "google_credentials.json", "google_token.json"})

_ORGANIZE_PREVIEW_RE = re.compile(r"^(?:preview\s+organizing|organize\s+preview)\s+(?:my\s+)?(downloads|desktop|documents)$")
_UNDO_ORGANIZE_RE = re.compile(r"^undo\s+(?:last\s+)?file\s+organiz(?:e|ing|ation)$")


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(data, indent=2, ensure_ascii=False)
    for attempt in range(5):
        try:
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
            return
        except OSError:
            if attempt == 4:
                path.write_text(text, encoding="utf-8")
                tmp.unlink(missing_ok=True)
                return
            time.sleep(0.05 * (attempt + 1))


def _unique_dest(dest: Path) -> Path:
    if not dest.exists():
        return dest
    stem = dest.stem
    suffix = dest.suffix
    parent = dest.parent
    counter = 1
    while True:
        cand = parent / f"{stem} ({counter}){suffix}"
        if not cand.exists():
            return cand
        counter += 1


def _categorize_file(path: Path) -> str:
    return _CATEGORY_MAP.get(path.suffix.lower(), "Other")


class FileOrganizerPlugin(CommandPlugin):
    """Safely sorts loose user files by category with preview, confirmation, and undo."""

    def __init__(
        self,
        *,
        home_dir: Path | None = None,
        undo_path: Path | None = None,
    ) -> None:
        self._home = Path(home_dir) if home_dir is not None else Path.home()
        self._undo_path = Path(undo_path) if undo_path is not None else Path("memory/file_organizer_undo.json")
        self._spec = CommandSpec(
            name="organize_files",
            description=(
                "Sort loose files inside Downloads, Desktop, or Documents into neat category folders "
                "(PDFs, Images, Videos, Documents, Archives, etc.). Supports preview, confirmed organize, and undo."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'preview' (default), 'organize' (requires confirmed=true), or 'undo'.",
                "folder": "Target folder: 'downloads' (default), 'desktop', or 'documents'.",
                "confirmed": "Boolean; MUST be true after verbal confirmation before moving files.",
            },
            examples=["preview organizing my downloads", "undo file organization"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_ORGANIZE_PREVIEW_RE,
                extractor=lambda m: {"action": "preview", "folder": m.group(1).strip()},
            ),
            CommandPattern(
                regex=_UNDO_ORGANIZE_RE,
                extractor=lambda _m: {"action": "undo"},
            ),
        ]

    def _resolve_folder(self, folder: str) -> Path | None:
        f = (folder or "downloads").strip().lower()
        candidates = {
            "downloads": [self._home / "Downloads"],
            "desktop": [self._home / "OneDrive" / "Desktop", self._home / "Desktop"],
            "documents": [self._home / "Documents", self._home / "OneDrive" / "Documents"],
        }.get(f, [])
        for cand in candidates:
            if cand.exists() and cand.is_dir():
                return cand
        return None

    def _plan_moves(self, target_dir: Path) -> list[tuple[Path, str]]:
        moves: list[tuple[Path, str]] = []
        for entry in sorted(target_dir.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file():
                continue
            low = entry.name.lower()
            if low.startswith(".") or low in _PROTECTED_NAMES or low.startswith(".env"):
                continue
            if "secrets" in low:
                continue
            moves.append((entry, _categorize_file(entry)))
        return moves

    def _load_undo_stack(self) -> list[dict[str, Any]]:
        if not self._undo_path.exists():
            return []
        try:
            raw = json.loads(self._undo_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, list) else []
        except Exception:
            return []

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "preview").strip().lower()
        folder = str(args.get("folder") or "downloads").strip().lower()

        if action == "undo":
            stack = self._load_undo_stack()
            if not stack:
                return CommandResult(
                    success=False,
                    spoken_response="There is no recent file organization batch to undo, sir.",
                )
            batch = stack.pop()
            restored = 0
            for item in reversed(batch.get("moves") or []):
                src = Path(item.get("src", ""))
                dst = Path(item.get("dst", ""))
                if not dst.exists():
                    continue
                target = _unique_dest(src)
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.move(str(dst), str(target))
                    restored += 1
                except OSError as exc:
                    logger.debug("Undo move failed for %s: %s", dst, exc)
            _write_json_atomic(self._undo_path, stack)
            return CommandResult(
                success=True,
                spoken_response=f"Undid the last cleanup and restored {restored} files, sir.",
                data={"restored": restored, "folder": batch.get("folder", "")},
            )

        target_dir = self._resolve_folder(folder)
        if target_dir is None:
            return CommandResult(
                success=False,
                spoken_response=f"I couldn't find your {folder} folder, sir.",
            )

        plan = self._plan_moves(target_dir)
        counts: dict[str, int] = {}
        for _src, cat in plan:
            counts[cat] = counts.get(cat, 0) + 1

        if action == "preview":
            if not plan:
                return CommandResult(
                    success=True,
                    spoken_response=f"Your {folder} folder is already clean, sir.",
                    data={"folder": str(target_dir), "count": 0, "categories": {}},
                )
            summary = ", ".join(f"{v} {k}" for k, v in sorted(counts.items()))
            return CommandResult(
                success=True,
                spoken_response=f"I would sort {len(plan)} files in {folder}: {summary}, sir.",
                data={
                    "folder": str(target_dir),
                    "count": len(plan),
                    "categories": counts,
                    "sample": [f"{p.name} -> {cat}/" for p, cat in plan[:12]],
                },
            )

        if action == "organize":
            if not plan:
                return CommandResult(
                    success=True,
                    spoken_response=f"Your {folder} folder has no loose files to sort, sir.",
                    data={"moved": 0, "categories": {}},
                )
            if args.get("confirmed") is not True:
                prompt = f"Shall I organize {len(plan)} files in {folder} into category folders, sir?"
                return CommandResult(
                    success=False,
                    spoken_response=prompt,
                    data={
                        "needs_confirmation": True,
                        "prompt": prompt,
                        "instruction": "Ask the user for verbal confirmation first, then re-call organize_files with action='organize' and confirmed=true.",
                        "count": len(plan),
                        "categories": counts,
                    },
                )
            moved_records: list[dict[str, str]] = []
            for src, cat in plan:
                dest_dir = target_dir / cat
                dest_dir.mkdir(parents=True, exist_ok=True)
                dst = _unique_dest(dest_dir / src.name)
                try:
                    shutil.move(str(src), str(dst))
                    moved_records.append({"src": str(src), "dst": str(dst)})
                except OSError as exc:
                    logger.warning("Failed to move %s -> %s: %s", src, dst, exc)
            if moved_records:
                stack = self._load_undo_stack()
                stack.append(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "folder": str(target_dir),
                        "moves": moved_records,
                    }
                )
                _write_json_atomic(self._undo_path, stack[-10:])
            return CommandResult(
                success=True,
                spoken_response=f"Organized {len(moved_records)} files in {folder}. Say undo file organization anytime to revert, sir.",
                data={"moved": len(moved_records), "categories": counts, "folder": str(target_dir)},
            )

        return CommandResult(
            success=False,
            spoken_response="Unknown action for organize_files, sir. Use preview, organize, or undo.",
        )
