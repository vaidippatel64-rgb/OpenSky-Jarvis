"""Opt-in local Photographic Screen Memory (SQLite FTS5, privacy blocklist, 7-day auto-prune)."""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageGrab

from jarvis.vision.ocr import ScreenOCREngine
from jarvis.vision.screen import ScreenDeltaDetector

logger = logging.getLogger(__name__)

_PRIVACY_WINDOW_KEYWORDS: tuple[str, ...] = (
    "password",
    "1password",
    "bitwarden",
    "keepass",
    "incognito",
    "inprivate",
    "bank",
    "upi",
    "paytm",
    "gpay",
    "otp",
    "secrets",
    ".env",
)


def is_private_window_title(title: str) -> bool:
    low = (title or "").strip().lower()
    return any(kw in low for kw in _PRIVACY_WINDOW_KEYWORDS)


class ScreenMemoryService:
    """Indexes changed desktop snapshots locally in SQLite FTS5 (OFF by default)."""

    def __init__(
        self,
        memory_dir: Path,
        *,
        enabled: bool = False,
        interval_seconds: float = 10.0,
        retention_days: int = 7,
        save_thumbnails: bool = True,
        ocr_engine: ScreenOCREngine | None = None,
        grab_fn: Callable[[], Image.Image] = ImageGrab.grab,
        window_title_fn: Callable[[], str] | None = None,
    ) -> None:
        self._mem_dir = Path(memory_dir)
        self._db_path = self._mem_dir / "timeline.db"
        self._thumbs_dir = self._mem_dir / "timeline_thumbs"
        self._enabled = bool(enabled)
        self._interval = max(2.0, float(interval_seconds))
        self._retention_days = max(1, int(retention_days))
        self._save_thumbs = bool(save_thumbnails)
        self._ocr = ocr_engine
        self._grab_fn = grab_fn
        self._window_title_fn = window_title_fn
        self._delta = ScreenDeltaDetector(threshold=4.0, heartbeat_seconds=120.0)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._ensure_db()

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS snapshots (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts_iso TEXT NOT NULL,
                        ts_epoch REAL NOT NULL,
                        window_title TEXT NOT NULL DEFAULT '',
                        ocr_text TEXT NOT NULL DEFAULT '',
                        thumb_path TEXT NOT NULL DEFAULT ''
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS snapshots_fts
                    USING fts5(window_title, ocr_text, content='snapshots', content_rowid='id')
                    """
                )
                conn.commit()
            finally:
                conn.close()

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> bool:
        with self._lock:
            self._enabled = bool(enabled)
        logger.info("Photographic Screen Memory set to %s.", self._enabled)
        return self._enabled

    def start(self) -> None:
        self.prune()
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop, name="JarvisScreenMemory", daemon=True
            )
            self._thread.start()

    def stop(self, timeout: float = 1.5) -> None:
        self._stop_event.set()
        with self._lock:
            t = self._thread
            self._thread = None
        if t is not None:
            t.join(timeout=timeout)

    def _active_window_title(self) -> str:
        if self._window_title_fn is not None:
            return self._window_title_fn()
        try:
            import ctypes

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

    def capture_once(
        self,
        *,
        image: Image.Image | None = None,
        window_title: str | None = None,
        ocr_text: str | None = None,
        ts_epoch: float | None = None,
        force: bool = False,
    ) -> int | None:
        title = self._active_window_title() if window_title is None else window_title
        if is_private_window_title(title):
            logger.debug("Screen memory skipped private window: %r", title)
            return None
        try:
            img = image if image is not None else self._grab_fn()
        except Exception as exc:
            logger.debug("Screen memory grab skipped: %s", exc)
            return None
        if not force and not self._delta.should_send(img):
            return None
        if ocr_text is None:
            if self._ocr is not None:
                ocr_text = self._ocr.recognize_image(img).text
            else:
                ocr_text = ""
        cleaned_ocr = (ocr_text or "").strip()[:5000]
        now_ep = time.time() if ts_epoch is None else float(ts_epoch)
        now_iso = datetime.fromtimestamp(now_ep, tz=timezone.utc).isoformat(timespec="seconds")

        thumb_path = ""
        if self._save_thumbs:
            self._thumbs_dir.mkdir(parents=True, exist_ok=True)
            thumb = img.convert("RGB")
            thumb.thumbnail((480, 270))
            fname = f"snap_{int(now_ep * 1000)}.jpg"
            dest = self._thumbs_dir / fname
            thumb.save(dest, format="JPEG", quality=62)
            thumb_path = str(dest)

        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "INSERT INTO snapshots (ts_iso, ts_epoch, window_title, ocr_text, thumb_path) VALUES (?, ?, ?, ?, ?)",
                    (now_iso, now_ep, title, cleaned_ocr, thumb_path),
                )
                row_id = int(cur.lastrowid)
                conn.execute(
                    "INSERT INTO snapshots_fts (rowid, window_title, ocr_text) VALUES (?, ?, ?)",
                    (row_id, title, cleaned_ocr),
                )
                conn.commit()
                return row_id
            finally:
                conn.close()

    def search(self, query: str, days: int = 7, limit: int = 8) -> list[dict[str, Any]]:
        clean = " ".join((query or "").strip().split())
        if not clean:
            return self.recent(limit=limit)
        cutoff = time.time() - max(1, int(days)) * 86400.0
        safe_q = '"' + clean.replace('"', '""') + '"'
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT s.id, s.ts_iso, s.window_title, s.ocr_text, s.thumb_path
                    FROM snapshots_fts f
                    JOIN snapshots s ON s.id = f.rowid
                    WHERE snapshots_fts MATCH ? AND s.ts_epoch >= ?
                    ORDER BY s.ts_epoch DESC
                    LIMIT ?
                    """,
                    (safe_q, cutoff, max(1, int(limit))),
                ).fetchall()
                return [dict(r) for r in rows]
            except sqlite3.OperationalError:
                like = f"%{clean}%"
                rows = conn.execute(
                    """
                    SELECT id, ts_iso, window_title, ocr_text, thumb_path
                    FROM snapshots
                    WHERE (window_title LIKE ? OR ocr_text LIKE ?) AND ts_epoch >= ?
                    ORDER BY ts_epoch DESC
                    LIMIT ?
                    """,
                    (like, like, cutoff, max(1, int(limit))),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def recent(self, limit: int = 8) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT id, ts_iso, window_title, ocr_text, thumb_path FROM snapshots ORDER BY ts_epoch DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def prune(self, now_epoch: float | None = None) -> int:
        ref = time.time() if now_epoch is None else float(now_epoch)
        cutoff = ref - self._retention_days * 86400.0
        removed = 0
        with self._lock:
            conn = self._connect()
            try:
                old_rows = conn.execute(
                    "SELECT id, window_title, ocr_text, thumb_path FROM snapshots WHERE ts_epoch < ?",
                    (cutoff,),
                ).fetchall()
                for row in old_rows:
                    conn.execute(
                        "INSERT INTO snapshots_fts (snapshots_fts, rowid, window_title, ocr_text) VALUES ('delete', ?, ?, ?)",
                        (row["id"], row["window_title"], row["ocr_text"]),
                    )
                    conn.execute("DELETE FROM snapshots WHERE id = ?", (row["id"],))
                    tp = row["thumb_path"]
                    if tp:
                        try:
                            Path(tp).unlink(missing_ok=True)
                        except OSError:
                            pass
                    removed += 1
                conn.commit()
            finally:
                conn.close()
        return removed

    def stats(self) -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                cnt = int(conn.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0])
            finally:
                conn.close()
        return {
            "enabled": self.enabled,
            "snapshots": cnt,
            "retention_days": self._retention_days,
            "db_path": str(self._db_path),
        }

    def wipe_all(self) -> int:
        with self._lock:
            conn = self._connect()
            try:
                cnt = int(conn.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0])
                conn.execute("DELETE FROM snapshots")
                conn.execute("DELETE FROM snapshots_fts")
                conn.commit()
            finally:
                conn.close()
        if self._thumbs_dir.exists():
            for p in self._thumbs_dir.glob("*.jpg"):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
        self._delta.reset()
        return cnt

    def _loop(self) -> None:
        last_prune = time.monotonic()
        while not self._stop_event.is_set():
            if self.enabled:
                try:
                    self.capture_once()
                    if time.monotonic() - last_prune >= 3600.0:
                        self.prune()
                        last_prune = time.monotonic()
                except Exception as exc:
                    logger.debug("Screen memory tick error: %s", exc)
            self._stop_event.wait(self._interval)
