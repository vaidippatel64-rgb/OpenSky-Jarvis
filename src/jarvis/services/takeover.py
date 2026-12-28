"""Instant human takeover monitor (double-Esc + physical mouse override)."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import logging
import math
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from jarvis.commands.ui_control import UIAutomationGuard, win32_release_modifiers
from jarvis.vision.ui_tree import _ensure_dpi_awareness, _screen_dimensions

logger = logging.getLogger(__name__)

VK_ESCAPE = 0x1B


def _default_cursor_pos() -> tuple[int, int] | None:
    if sys.platform != "win32":
        return None
    try:
        _ensure_dpi_awareness()
        pt = wintypes.POINT()
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return (int(pt.x), int(pt.y))
    except Exception:
        pass
    return None


def _default_key_down(vk: int) -> bool:
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(int(vk)) & 0x8000)
    except Exception:
        return False


class HumanTakeoverMonitor:
    """Monitors double-Esc and physical mouse movement to immediately abort UI automation."""

    def __init__(
        self,
        guard: UIAutomationGuard,
        on_takeover: Callable[[str], None] | None = None,
        *,
        cursor_pos_fn: Callable[[], tuple[int, int] | None] = _default_cursor_pos,
        key_down_fn: Callable[[int], bool] = _default_key_down,
        release_keys_fn: Callable[[], None] = win32_release_modifiers,
        screen_size_fn: Callable[[], tuple[int, int]] = _screen_dimensions,
        double_esc_window: float = 0.45,
        mouse_threshold_px: int = 45,
        bot_grace_seconds: float = 0.15,
        poll_interval: float = 1.0 / 30.0,
        mouse_override_enabled: bool = True,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._guard = guard
        self._on_takeover = on_takeover
        self._cursor_pos_fn = cursor_pos_fn
        self._key_down_fn = key_down_fn
        self._release_keys_fn = release_keys_fn
        self._screen_size_fn = screen_size_fn
        self._double_esc_window = max(0.15, float(double_esc_window))
        self._mouse_threshold_px = max(10, int(mouse_threshold_px))
        self._bot_grace_seconds = max(0.0, float(bot_grace_seconds))
        self._poll_interval = max(0.01, float(poll_interval))
        self._mouse_override_enabled = bool(mouse_override_enabled)
        self._clock = clock_fn

        self._lock = threading.Lock()
        self._active_ui_count = 0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._esc_was_down = False
        self._last_esc_ts = 0.0
        self._last_seen_cursor: tuple[int, int] | None = None
        self._last_bot_ts_seen = 0.0

    @property
    def is_ui_active(self) -> bool:
        with self._lock:
            return self._active_ui_count > 0

    @property
    def mouse_override_enabled(self) -> bool:
        with self._lock:
            return self._mouse_override_enabled

    def set_mouse_override_enabled(self, enabled: bool) -> bool:
        with self._lock:
            self._mouse_override_enabled = bool(enabled)
            if not self._mouse_override_enabled:
                self._last_seen_cursor = None
        logger.info("Takeover mouse_override_enabled set to %s.", enabled)
        return self._mouse_override_enabled

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop, name="JarvisHumanTakeover", daemon=True
            )
            self._thread.start()

    def stop(self, timeout: float = 1.5) -> None:
        self._stop_event.set()
        thread: threading.Thread | None
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None:
            thread.join(timeout=timeout)

    def begin_ui_activity(self) -> None:
        pos = self._cursor_pos_fn()
        with self._lock:
            self._active_ui_count += 1
            if self._active_ui_count == 1:
                self._last_seen_cursor = pos

    def end_ui_activity(self) -> None:
        with self._lock:
            self._active_ui_count = max(0, self._active_ui_count - 1)
            if self._active_ui_count == 0:
                self._last_seen_cursor = None

    @contextmanager
    def activity_scope(self) -> Iterator[None]:
        self.begin_ui_activity()
        try:
            yield
        finally:
            self.end_ui_activity()

    def _fire_takeover(self, reason: str) -> None:
        self._guard.trigger_takeover(reason)
        try:
            self._release_keys_fn()
        except Exception as exc:
            logger.debug("Modifier release during takeover failed: %s", exc)
        if self._on_takeover is not None:
            try:
                self._on_takeover(reason)
            except Exception as exc:
                logger.debug("Takeover callback failed: %s", exc)

    def poll_once(self) -> str | None:
        """Execute a single monitor check; returns takeover reason if triggered."""
        now = self._clock()
        triggered: str | None = None

        # 1. Double-Esc edge detector (works anytime to release stuck modifiers / abort).
        esc_now = False
        try:
            esc_now = bool(self._key_down_fn(VK_ESCAPE))
        except Exception:
            esc_now = False

        with self._lock:
            if esc_now and not self._esc_was_down:
                if self._last_esc_ts > 0.0 and (now - self._last_esc_ts) <= self._double_esc_window:
                    self._last_esc_ts = 0.0
                    triggered = "double_esc"
                else:
                    self._last_esc_ts = now
            self._esc_was_down = esc_now
            active = self._active_ui_count > 0

        if triggered is not None:
            self._fire_takeover(triggered)
            return triggered

        # 2. Physical mouse override detector (ONLY while active AND enabled).
        if not active or self._guard.aborted or not self.mouse_override_enabled:
            return None

        pos = self._cursor_pos_fn()
        if pos is None:
            return None

        bx_norm, by_norm, bts = self._guard.last_bot_cursor()
        with self._lock:
            if bts > 0.0 and 0.0 <= (now - bts) < self._bot_grace_seconds:
                self._last_bot_ts_seen = max(self._last_bot_ts_seen, bts)
                self._last_seen_cursor = pos
                return None

            if bts > self._last_bot_ts_seen:
                self._last_bot_ts_seen = bts
                sw, sh = self._screen_size_fn()
                bot_px_x = round(bx_norm * sw / 1000.0)
                bot_px_y = round(by_norm * sh / 1000.0)
                if math.hypot(pos[0] - bot_px_x, pos[1] - bot_px_y) <= 12.0:
                    self._last_seen_cursor = pos
                    return None

            prev = self._last_seen_cursor
            self._last_seen_cursor = pos
            if prev is None:
                return None
            dist = math.hypot(pos[0] - prev[0], pos[1] - prev[1])

        if dist > self._mouse_threshold_px:
            self._fire_takeover("mouse_override")
            return "mouse_override"
        return None

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.poll_once()
            except Exception as exc:
                logger.debug("Takeover monitor tick error: %s", exc)
            self._stop_event.wait(self._poll_interval)
