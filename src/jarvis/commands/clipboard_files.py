"""Clipboard read/write and safe local document/PDF finder & reader."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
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

_SKIP_DIRS: frozenset[str] = frozenset({".venv", "node_modules", ".git", "__pycache__", "secrets"})
_READABLE_TEXT_EXTS: frozenset[str] = frozenset({".txt", ".md", ".csv", ".json", ".py", ".log", ".yaml", ".yml"})
_BLOCKED_FILENAMES: frozenset[str] = frozenset({".env", "google_credentials.json", "google_token.json"})

_READ_CLIP_RE = re.compile(r"^(?:read\s+my\s+clipboard|what(?:'s| is)\s+(?:on|in)\s+my\s+clipboard)$")
_CLIP_HISTORY_RE = re.compile(r"^(?:clipboard\s+history|what\s+did\s+i\s+copy(?:\s+earlier)?)$")
_SEARCH_CLIP_RE = re.compile(r"^search\s+(?:my\s+)?clipboard\s+for\s+(.+)$")
_FIND_FILE_RE = re.compile(r"^find\s+(?:my\s+)?file\s+(.+)$")
_OPEN_FOLDER_RE = re.compile(
    r"^open\s+(?:the\s+)?(.+?)\s+folder(?:\s+in\s+(desktop|downloads|documents))?$"
)


def _default_open_path(path: str) -> None:
    if hasattr(os, "startfile"):
        os.startfile(path)  # type: ignore[attr-defined]


def _default_read_clipboard() -> str:
    import win32clipboard
    import win32con

    win32clipboard.OpenClipboard()
    try:
        if win32clipboard.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT):
            return str(win32clipboard.GetClipboardData(win32con.CF_UNICODETEXT) or "")
        return ""
    finally:
        win32clipboard.CloseClipboard()


def _default_write_clipboard(text: str) -> None:
    import win32clipboard
    import win32con

    win32clipboard.OpenClipboard()
    try:
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardData(win32con.CF_UNICODETEXT, text)
    finally:
        win32clipboard.CloseClipboard()


def _is_blocked_path(target: Path, home_dir: Path) -> bool:
    try:
        resolved = target.resolve()
        home_resolved = home_dir.resolve()
    except OSError:
        return True
    if home_resolved not in resolved.parents and resolved != home_resolved:
        return True
    low_name = resolved.name.lower()
    if low_name in _BLOCKED_FILENAMES or low_name.startswith(".env"):
        return True
    if any(part.lower() == "secrets" for part in resolved.parts):
        return True
    return False


class ClipboardAndFilesPlugin(CommandPlugin):
    """Handles Windows clipboard read/write and safe Desktop/Downloads/Documents search & reading."""

    def __init__(
        self,
        home_dir: Path | None = None,
        read_clip_fn: Callable[[], str] = _default_read_clipboard,
        write_clip_fn: Callable[[str], None] = _default_write_clipboard,
        open_path_fn: Callable[[str], None] = _default_open_path,
        clipboard_history: Any = None,
    ) -> None:
        self._home = Path(home_dir) if home_dir is not None else Path.home()
        self._read_clip = read_clip_fn
        self._write_clip = write_clip_fn
        self._open_path = open_path_fn
        self._clip_history = clipboard_history
        self._spec = CommandSpec(
            name="clipboard_and_files",
            description=(
                "Read/write the Windows clipboard, browse/search/restore clipboard history, or find, open, and read "
                "recent folders/documents/PDFs from Desktop, OneDrive Desktop, Downloads, and Documents "
                "(always prefers unzipped folders over .zip archives)."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": (
                    "'read_clipboard', 'write_clipboard', 'clipboard_history', 'search_clipboard', "
                    "'restore_clipboard', 'clear_clipboard_history', 'find_files', 'open_folder', 'open_file', or 'read_document'."
                ),
                "text": "Text to copy when action is 'write_clipboard'.",
                "query": "Filename, folder name (or nested path like 'Study Vault/PHYSICS'), clipboard keyword, or 1-based history index.",
                "folder": "Optional folder filter: 'desktop', 'downloads', or 'documents'.",
            },
            examples=[
                "read my clipboard",
                "open Study Vault folder in downloads",
                "find my file resume",
                "read pdf invoice",
            ],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(regex=_READ_CLIP_RE, extractor=lambda _m: {"action": "read_clipboard"}),
            CommandPattern(regex=_CLIP_HISTORY_RE, extractor=lambda _m: {"action": "clipboard_history"}),
            CommandPattern(
                regex=_SEARCH_CLIP_RE,
                extractor=lambda m: {"action": "search_clipboard", "query": m.group(1).strip()},
            ),
            CommandPattern(
                regex=_FIND_FILE_RE,
                extractor=lambda m: {"action": "find_files", "query": m.group(1).strip()},
            ),
            CommandPattern(
                regex=_OPEN_FOLDER_RE,
                extractor=lambda m: {
                    "action": "open_folder",
                    "query": m.group(1).strip(),
                    "folder": (m.group(2) or "").strip(),
                },
            ),
        ]

    def _search_roots(self, folder: str) -> list[Path]:
        f = (folder or "").strip().lower()
        mapping = {
            "desktop": [self._home / "Desktop", self._home / "OneDrive" / "Desktop"],
            "downloads": [self._home / "Downloads"],
            "documents": [self._home / "Documents", self._home / "OneDrive" / "Documents"],
        }
        candidates = mapping.get(
            f,
            mapping["desktop"] + mapping["downloads"] + mapping["documents"],
        )
        return [p for p in candidates if p.exists() and p.is_dir()]

    def _scan_entries(
        self,
        query: str,
        folder: str,
        *,
        include_files: bool = True,
        include_dirs: bool = True,
        max_results: int = 8,
    ) -> list[Path]:
        raw_q = (query or "").strip().replace("\\", "/")
        needle = raw_q.lower()
        nested_parts = [p for p in raw_q.split("/") if p]
        hits: list[tuple[int, float, Path]] = []

        for root in self._search_roots(folder):
            if len(nested_parts) > 1:
                # Support direct nested queries like 'Study Vault/PHYSICS'.
                first_matches = self._scan_entries(
                    nested_parts[0],
                    folder,
                    include_files=False,
                    include_dirs=True,
                    max_results=3,
                )
                for base in first_matches:
                    sub = base.joinpath(*nested_parts[1:])
                    if sub.exists() and not _is_blocked_path(sub, self._home):
                        is_dir = sub.is_dir()
                        if (is_dir and include_dirs) or (not is_dir and include_files):
                            hits.append((0 if is_dir else 1, sub.stat().st_mtime, sub))
                if hits:
                    hits.sort(key=lambda t: (t[0], -t[1]))
                    return [p for _, _, p in hits[:max_results]]

            root_depth = len(root.parts)
            for dirpath, dirnames, filenames in os.walk(root):
                cur_depth = len(Path(dirpath).parts) - root_depth
                if cur_depth >= 3:
                    dirnames[:] = []
                else:
                    dirnames[:] = [d for d in dirnames if d.lower() not in _SKIP_DIRS]
                if include_dirs:
                    for dname in dirnames:
                        dpath = Path(dirpath) / dname
                        if _is_blocked_path(dpath, self._home):
                            continue
                        if needle and needle not in dname.lower():
                            continue
                        try:
                            mtime = dpath.stat().st_mtime
                        except OSError:
                            continue
                        # Rank unzipped folders ahead of matching .zip archives.
                        hits.append((0, mtime, dpath))
                if include_files:
                    for fname in filenames:
                        fpath = Path(dirpath) / fname
                        if _is_blocked_path(fpath, self._home):
                            continue
                        if needle and needle not in fname.lower():
                            continue
                        try:
                            mtime = fpath.stat().st_mtime
                        except OSError:
                            continue
                        is_zip = fpath.suffix.lower() in (".zip", ".rar", ".7z")
                        hits.append((2 if is_zip else 1, mtime, fpath))

        # Sort priority: folders (0) > regular files (1) > archives (2), then newest first.
        hits.sort(key=lambda triple: (triple[0], -triple[1]))
        return [p for _, _, p in hits[:max_results]]

    def _scan_files(self, query: str, folder: str, max_results: int = 8) -> list[Path]:
        return self._scan_entries(
            query,
            folder,
            include_files=True,
            include_dirs=False,
            max_results=max_results,
        )

    def _read_file_text(self, path: Path) -> str:
        ext = path.suffix.lower()
        if ext == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            chunks: list[str] = []
            for page in reader.pages[:8]:
                txt = page.extract_text() or ""
                if txt.strip():
                    chunks.append(txt.strip())
                if sum(len(c) for c in chunks) >= 3800:
                    break
            return "\n\n".join(chunks)[:3800]
        if ext in _READABLE_TEXT_EXTS:
            return path.read_text(encoding="utf-8", errors="replace")[:3800]
        raise ValueError(f"Unsupported file format: {ext or 'unknown'}")

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "read_clipboard").strip().lower()
        query = str(args.get("query") or "").strip()
        folder = str(args.get("folder") or "").strip()

        if action == "read_clipboard":
            try:
                content = self._read_clip().strip()
            except Exception as exc:
                logger.warning("Clipboard read failed: %s", exc)
                return CommandResult(success=False, spoken_response="I couldn't read your clipboard right now, sir.")
            if not content:
                return CommandResult(success=True, spoken_response="Your clipboard is currently empty, sir.", data={"text": ""})
            preview = content[:180]
            return CommandResult(
                success=True,
                spoken_response=f"Your clipboard contains: {preview}",
                data={"text": content[:3800], "length": len(content)},
            )

        if action == "write_clipboard":
            text = str(args.get("text") or "")
            if not text:
                return CommandResult(success=False, spoken_response="What text should I copy to your clipboard, sir?")
            try:
                self._write_clip(text)
            except Exception as exc:
                logger.warning("Clipboard write failed: %s", exc)
                return CommandResult(success=False, spoken_response="I couldn't write to your clipboard, sir.")
            return CommandResult(
                success=True,
                spoken_response="Copied to your clipboard, sir.",
                data={"length": len(text)},
            )

        if action == "clipboard_history":
            if self._clip_history is None:
                return CommandResult(success=False, spoken_response="Clipboard history is unavailable right now, sir.")
            entries = self._clip_history.list_recent(10)
            if not entries:
                return CommandResult(success=True, spoken_response="Your clipboard history is empty, sir.", data={"entries": []})
            preview = "; ".join(f"{i+1}: {e['text'][:40]}" for i, e in enumerate(entries[:3]))
            return CommandResult(
                success=True,
                spoken_response=f"Recent clipboard items: {preview}",
                data={"entries": entries, "count": len(entries)},
            )

        if action == "search_clipboard":
            if self._clip_history is None:
                return CommandResult(success=False, spoken_response="Clipboard history is unavailable right now, sir.")
            matches = self._clip_history.search(query)
            if not matches:
                return CommandResult(success=True, spoken_response=f"No clipboard items matched '{query}', sir.", data={"entries": []})
            return CommandResult(
                success=True,
                spoken_response=f"Found {len(matches)} clipboard match(es), starting with: {matches[0]['text'][:80]}",
                data={"entries": matches, "count": len(matches)},
            )

        if action == "restore_clipboard":
            if self._clip_history is None:
                return CommandResult(success=False, spoken_response="Clipboard history is unavailable right now, sir.")
            ref = query or str(args.get("text") or "1")
            entry = self._clip_history.restore(ref)
            if entry is None:
                return CommandResult(success=False, spoken_response=f"I couldn't find clipboard item '{ref}', sir.")
            return CommandResult(
                success=True,
                spoken_response=f"Restored to your clipboard: {entry.text[:80]}",
                data={"id": entry.id, "text": entry.text},
            )

        if action == "clear_clipboard_history":
            if self._clip_history is None:
                return CommandResult(success=False, spoken_response="Clipboard history is unavailable right now, sir.")
            removed = self._clip_history.clear()
            return CommandResult(
                success=True,
                spoken_response=f"Cleared {removed} clipboard history entries, sir.",
                data={"cleared": removed},
            )

        if action == "find_files":
            entries = self._scan_entries(query, folder, include_files=True, include_dirs=True)
            if not entries:
                label = f" matching '{query}'" if query else ""
                return CommandResult(
                    success=True,
                    spoken_response=f"I didn't find any files or folders{label}, sir.",
                    data={"files": [], "entries": []},
                )
            names = ", ".join(p.name for p in entries[:4])
            return CommandResult(
                success=True,
                spoken_response=f"I found {len(entries)} items, starting with {names}, sir.",
                data={
                    "files": [str(p) for p in entries],
                    "entries": [
                        {"path": str(p), "name": p.name, "type": "folder" if p.is_dir() else "file"}
                        for p in entries
                    ],
                    "count": len(entries),
                },
            )

        if action in ("open_folder", "open_file"):
            if not query:
                return CommandResult(success=False, spoken_response="Which folder or file should I open, sir?")
            candidate = Path(query)
            if candidate.is_absolute() and candidate.exists():
                target = candidate
            else:
                want_dirs = action == "open_folder"
                matches = self._scan_entries(
                    query,
                    folder,
                    include_files=not want_dirs,
                    include_dirs=want_dirs,
                    max_results=1,
                )
                if not matches and want_dirs:
                    matches = self._scan_entries(query, folder, include_files=True, include_dirs=True, max_results=1)
                if not matches:
                    return CommandResult(
                        success=False,
                        spoken_response=f"I couldn't find '{query}', sir.",
                    )
                target = matches[0]
            if _is_blocked_path(target, self._home):
                return CommandResult(
                    success=False,
                    spoken_response="That path is protected and cannot be opened, sir.",
                )
            try:
                self._open_path(str(target))
            except Exception as exc:
                logger.warning("Failed to open path %s: %s", target, exc)
                return CommandResult(
                    success=False,
                    spoken_response=f"I found {target.name}, but Windows couldn't open it, sir.",
                )
            return CommandResult(
                success=True,
                spoken_response=f"Opened {target.name}, sir.",
                data={"path": str(target), "name": target.name, "is_dir": target.is_dir()},
            )

        if action == "read_document":
            if not query:
                return CommandResult(success=False, spoken_response="Which document should I read, sir?")
            candidate = Path(query)
            if candidate.is_absolute() and candidate.exists():
                target = candidate
            else:
                matches = self._scan_files(query, folder, max_results=1)
                if not matches:
                    return CommandResult(
                        success=False,
                        spoken_response=f"I couldn't find a document matching '{query}', sir.",
                    )
                target = matches[0]
            if _is_blocked_path(target, self._home):
                return CommandResult(
                    success=False,
                    spoken_response="That file is protected and cannot be read, sir.",
                )
            try:
                content = self._read_file_text(target)
            except Exception as exc:
                logger.warning("Document read failed (%s): %s", target, exc)
                return CommandResult(
                    success=False,
                    spoken_response=f"I couldn't read {target.name}, sir.",
                )
            return CommandResult(
                success=True,
                spoken_response=f"I've read {target.name}, sir. {content[:200]}",
                data={"path": str(target), "name": target.name, "content": content},
            )

        return CommandResult(
            success=False,
            spoken_response="Unknown action for clipboard_and_files, sir.",
        )
