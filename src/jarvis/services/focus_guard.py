"""Focus / Distraction Police ('Lock-In Mode') background guard."""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_BLOCKED: tuple[str, ...] = (
    "instagram",
    "reddit",
    "twitter",
    "netflix",
    "twitch",
    "youtube shorts",
    "reels",
    "discord",
)
_DEFAULT_ALLOWED: tuple[str, ...] = (
    "lecture",
    "tutorial",
    "physics",
    "math",
    "python",
    "coding",
    "course",
    "study",
    "jee",
    "documentation",
)


def _default_foreground_title() -> str:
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


def _default_minimize_foreground() -> None:
    if sys.platform != "win32":
        return
    try:
        hwnd = ctypes.windll.user32.GetForegroundWindow()
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, 6)  # SW_MINIMIZE
    except Exception:
        pass


class FocusGuardService:
    """Monitors active window titles during opt-in Lock-In sessions and nudges gently."""

    def __init__(
        self,
        *,
        window_title_fn: Callable[[], str] = _default_foreground_title,
        minimize_fn: Callable[[], None] = _default_minimize_foreground,
        on_nudge: Callable[[str], None] | None = None,
        on_complete: Callable[[int], None] | None = None,
        poll_interval: float = 3.0,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._title_fn = window_title_fn
        self._minimize_fn = minimize_fn
        self._on_nudge = on_nudge
        self._on_complete = on_complete
        self._poll_interval = max(0.5, float(poll_interval))
        self._clock = clock_fn

        self._lock = threading.Lock()
        self._active = False
        self._end_ts = 0.0
        self._duration_min = 0
        self._goal = "Deep Focus"
        self._strikes = 0
        self._last_nudge_ts = 0.0
        self._minimize_on_repeat = True
        self._blocked: list[str] = list(_DEFAULT_BLOCKED)
        self._allowed: list[str] = list(_DEFAULT_ALLOWED)

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start_session(
        self,
        duration_minutes: int = 25,
        goal: str = "Deep Focus",
        *,
        minimize_on_repeat: bool = True,
    ) -> dict[str, Any]:
        mins = max(1, min(240, int(duration_minutes)))
        now = self._clock()
        with self._lock:
            self._active = True
            self._duration_min = mins
            self._end_ts = now + mins * 60.0
            self._goal = (goal or "Deep Focus").strip()[:80]
            self._strikes = 0
            self._last_nudge_ts = 0.0
            self._minimize_on_repeat = bool(minimize_on_repeat)
        return self.status()

    def stop_session(self) -> dict[str, Any]:
        with self._lock:
            was_active = self._active
            strikes = self._strikes
            goal = self._goal
            self._active = False
            self._end_ts = 0.0
        return {"active": False, "was_active": was_active, "strikes": strikes, "goal": goal}

    def add_blocked(self, keyword: str) -> list[str]:
        kw = (keyword or "").strip().lower()
        with self._lock:
            if kw and kw not in self._blocked:
                self._blocked.append(kw)
            return list(self._blocked)

    def add_allowed(self, keyword: str) -> list[str]:
        kw = (keyword or "").strip().lower()
        with self._lock:
            if kw and kw not in self._allowed:
                self._allowed.append(kw)
            return list(self._allowed)

    def status(self) -> dict[str, Any]:
        now = self._clock()
        with self._lock:
            remaining_s = max(0.0, self._end_ts - now) if self._active else 0.0
            return {
                "active": self._active,
                "goal": self._goal,
                "remaining_minutes": round(remaining_s / 60.0, 1),
                "strikes": self._strikes,
                "blocked_keywords": list(self._blocked),
                "allowed_keywords": list(self._allowed),
            }

    def check_once(self) -> str | None:
        now = self._clock()
        with self._lock:
            if not self._active:
                return None
            if now >= self._end_ts:
                self._active = False
                mins = self._duration_min
                complete_cb = self._on_complete
                done_flag = True
            else:
                done_flag = False
                mins = self._duration_min
                complete_cb = None
                blocked = list(self._blocked)
                allowed = list(self._allowed)
                last_nudge = self._last_nudge_ts
                goal = self._goal
                minimize_repeat = self._minimize_on_repeat

        if done_flag:
            if complete_cb is not None:
                try:
                    complete_cb(mins)
                except Exception:
                    pass
            return "completed"

        title = (self._title_fn() or "").strip()
        low = title.lower()
        if not low:
            return None
        if any(ak in low for ak in allowed):
            return None
        hit = next((bk for bk in blocked if bk in low), None)
        if hit is None:
            return None
        if last_nudge > 0.0 and (now - last_nudge) < 20.0:
            return None

        with self._lock:
            self._strikes += 1
            strikes = self._strikes
            self._last_nudge_ts = now

        if strikes >= 2 and minimize_repeat:
            try:
                self._minimize_fn()
            except Exception:
                pass
        msg = f"Focus check, sir — '{hit}' looks distracting during {goal} (strike {strikes})."
        if self._on_nudge is not None:
            try:
                self._on_nudge(msg)
            except Exception:
                pass
        return f"nudge:{hit}"

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop, name="JarvisFocusGuard", daemon=True
            )
            self._thread.start()

    def stop(self, timeout: float = 1.5) -> None:
        self._stop_event.set()
        with self._lock:
            t = self._thread
            self._thread = None
        if t is not None:
            t.join(timeout=timeout)

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.check_once()
            except Exception as exc:
                logger.debug("Focus guard tick error: %s", exc)
            self._stop_event.wait(self._poll_interval)
