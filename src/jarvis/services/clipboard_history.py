"""Time-travel clipboard history service with secret redaction and Win32 fast polling."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SUPPRESS_LOCK = threading.Lock()
_SUPPRESS_UNTIL = 0.0


def suppress_clipboard_history(duration_seconds: float = 0.6) -> None:
    """Temporarily ignore clipboard changes triggered by internal paste typing."""
    global _SUPPRESS_UNTIL
    deadline = time.monotonic() + max(0.05, float(duration_seconds))
    with _SUPPRESS_LOCK:
        if deadline > _SUPPRESS_UNTIL:
            _SUPPRESS_UNTIL = deadline


def is_clipboard_history_suppressed() -> bool:
    with _SUPPRESS_LOCK:
        return time.monotonic() < _SUPPRESS_UNTIL

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"\bsk-[0-9A-Za-z_\-]{20,}"),
    re.compile(r"\bghp_[0-9A-Za-z]{20,}"),
    re.compile(r"BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY", re.IGNORECASE),
    re.compile(r"\bGEMINI_API_KEYS?\s*=", re.IGNORECASE),
    re.compile(r"\bpassword\s*=", re.IGNORECASE),
)


def is_secret_text(text: str) -> bool:
    sample = text or ""
    return any(pat.search(sample) for pat in _SECRET_PATTERNS)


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
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                return
            time.sleep(0.05 * (attempt + 1))


def _default_seq_number() -> int:
    if sys.platform != "win32":
        return -1
    try:
        return int(ctypes.windll.user32.GetClipboardSequenceNumber())
    except Exception:
        return -1


def _default_read_clip() -> str:
    import win32clipboard
    import win32con

    win32clipboard.OpenClipboard()
    try:
        if win32clipboard.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT):
            return str(win32clipboard.GetClipboardData(win32con.CF_UNICODETEXT) or "")
        return ""
    finally:
        win32clipboard.CloseClipboard()


def _default_write_clip(text: str) -> None:
    import win32clipboard
    import win32con

    win32clipboard.OpenClipboard()
    try:
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardData(win32con.CF_UNICODETEXT, text)
    finally:
        win32clipboard.CloseClipboard()


def _default_active_window() -> str:
    if sys.platform != "win32":
        return ""
    try:
        hwnd = ctypes.windll.user32.GetForegroundWindow()
        if not hwnd:
            return ""
        length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        ctypes.windll.user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value.strip()
    except Exception:
        return ""


@dataclass(frozen=True)
class ClipboardEntry:
    id: int
    text: str
    timestamp: str
    source_window: str = ""


class ClipboardHistoryService:
    """Monitors clipboard changes silently and persists up to 50 non-secret entries."""

    def __init__(
        self,
        store_path: Path,
        *,
        max_entries: int = 50,
        poll_interval: float = 1.2,
        seq_fn: Callable[[], int] = _default_seq_number,
        read_fn: Callable[[], str] = _default_read_clip,
        write_fn: Callable[[str], None] = _default_write_clip,
        window_fn: Callable[[], str] = _default_active_window,
    ) -> None:
        self._path = Path(store_path)
        self._max_entries = max(5, int(max_entries))
        self._poll_interval = max(0.2, float(poll_interval))
        self._seq_fn = seq_fn
        self._read_fn = read_fn
        self._write_fn = write_fn
        self._window_fn = window_fn

        self._lock = threading.Lock()
        self._entries: list[ClipboardEntry] = []
        self._next_id = 1
        self._last_seq = -1
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                loaded: list[ClipboardEntry] = []
                for item in data[-self._max_entries :]:
                    if isinstance(item, dict) and item.get("text"):
                        loaded.append(
                            ClipboardEntry(
                                id=int(item.get("id", len(loaded) + 1)),
                                text=str(item["text"]),
                                timestamp=str(item.get("timestamp") or ""),
                                source_window=str(item.get("source_window") or ""),
                            )
                        )
                self._entries = loaded
                if loaded:
                    self._next_id = max(e.id for e in loaded) + 1
        except Exception as exc:
            logger.debug("Could not load clipboard history (%s); starting fresh.", exc)

    def _save_locked(self) -> None:
        payload = [asdict(e) for e in self._entries]
        _write_text_atomic(self._path, json.dumps(payload, indent=2, ensure_ascii=False))

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._last_seq = self._seq_fn()
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop, name="JarvisClipboardHistory", daemon=True
            )
            self._thread.start()

    def stop(self, timeout: float = 1.5) -> None:
        self._stop_event.set()
        with self._lock:
            t = self._thread
            self._thread = None
        if t is not None:
            t.join(timeout=timeout)

    def poll_once(self) -> bool:
        seq = self._seq_fn()
        if seq != -1 and seq == self._last_seq:
            return False
        self._last_seq = seq
        if is_clipboard_history_suppressed():
            return False
        try:
            text = self._read_fn()
        except Exception:
            return False
        if not text:
            return False
        return self.record_text(text, source_window=self._window_fn())

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.poll_once()
            except Exception as exc:
                logger.debug("Clipboard poll error: %s", exc)
            self._stop_event.wait(self._poll_interval)

    def record_text(self, text: str, source_window: str = "") -> bool:
        cleaned = (text or "").strip()
        if not cleaned or len(cleaned) > 8000:
            return False
        if is_secret_text(cleaned):
            logger.debug("Skipped clipboard entry matching secret pattern.")
            return False
        with self._lock:
            if self._entries and self._entries[0].text == cleaned:
                return False
            entry = ClipboardEntry(
                id=self._next_id,
                text=cleaned,
                timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                source_window=(source_window or "").strip()[:100],
            )
            self._next_id += 1
            self._entries.insert(0, entry)
            self._entries = self._entries[: self._max_entries]
            self._save_locked()
            return True

    def list_recent(self, limit: int = 10) -> list[dict[str, Any]]:
        cap = max(1, min(self._max_entries, int(limit)))
        with self._lock:
            return [asdict(e) for e in self._entries[:cap]]

    def search(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        needle = (query or "").strip().lower()
        if not needle:
            return self.list_recent(limit)
        with self._lock:
            matches = [
                asdict(e)
                for e in self._entries
                if needle in e.text.lower() or needle in e.source_window.lower()
            ]
        return matches[: max(1, int(limit))]

    def restore(self, ref: str | int) -> ClipboardEntry | None:
        target: ClipboardEntry | None = None
        with self._lock:
            if not self._entries:
                return None
            if isinstance(ref, int) or (isinstance(ref, str) and ref.strip().isdigit()):
                idx = int(ref) - 1
                if 0 <= idx < len(self._entries):
                    target = self._entries[idx]
            else:
                needle = str(ref or "").strip().lower()
                for e in self._entries:
                    if needle in e.text.lower() or needle in e.source_window.lower():
                        target = e
                        break
        if target is None:
            return None
        self._write_fn(target.text)
        return target

    def clear(self) -> int:
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            self._save_locked()
            return count
