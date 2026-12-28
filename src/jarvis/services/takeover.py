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

from jarvis.commands.ui_control import (
    JARVIS_INPUT_MAGIC,
    UIAutomationGuard,
    win32_release_modifiers,
)
from jarvis.vision.ui_tree import _ensure_dpi_awareness, _screen_dimensions

logger = logging.getLogger(__name__)

VK_ESCAPE = 0x1B
WH_KEYBOARD_LL = 13
WH_MOUSE_LL = 14
WM_QUIT = 0x0012
WM_KEYDOWN = 0x0100
WM_SYSKEYDOWN = 0x0104
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_RBUTTONDOWN = 0x0204
WM_MBUTTONDOWN = 0x0207


class _MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("pt", wintypes.POINT),
        ("mouseData", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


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
        pointer_quiet_ms: int = 350,
        click_quiet_ms: int = 600,
        keyboard_quiet_ms: int = 500,
        use_low_level_hooks: bool = False,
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
        self._quiet_durations: dict[str, float] = {
            "pointer": max(0, int(pointer_quiet_ms)) / 1000.0,
            "click": max(0, int(click_quiet_ms)) / 1000.0,
            "keyboard": max(0, int(keyboard_quiet_ms)) / 1000.0,
        }
        self._last_human_event_ts: dict[str, float] = {
            "pointer": -1.0,
            "click": -1.0,
            "keyboard": -1.0,
        }
        self._use_low_level_hooks = bool(use_low_level_hooks)
        self._clock = clock_fn

        self._lock = threading.Lock()
        self._active_ui_count = 0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._hook_thread: threading.Thread | None = None
        self._hook_thread_id: int = 0
        self._hook_refs: list[object] = []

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

    def is_in_quiet_period(self, scope: str | None = None) -> bool:
        """Return True while within the configured quiet window after real human input."""
        now = self._clock()
        with self._lock:
            scopes = [scope] if scope in self._quiet_durations else list(self._quiet_durations)
            for s in scopes:
                last_ts = self._last_human_event_ts.get(s, -1.0)
                if last_ts >= 0.0 and (now - last_ts) < self._quiet_durations[s]:
                    return True
            return False

    def quiet_remaining_ms(self) -> int:
        now = self._clock()
        best = 0.0
        with self._lock:
            for s, dur in self._quiet_durations.items():
                last_ts = self._last_human_event_ts.get(s, -1.0)
                if last_ts >= 0.0:
                    rem = dur - (now - last_ts)
                    if rem > best:
                        best = rem
        return max(0, int(round(best * 1000.0)))

    def record_human_event(
        self,
        scope: str,
        *,
        extra_info: int = 0,
        vk: int | None = None,
    ) -> str | None:
        """Process an OS input event; ignores Jarvis synthetic events tagged with JARVIS_INPUT_MAGIC."""
        if int(extra_info) == JARVIS_INPUT_MAGIC:
            return None
        clean_scope = scope if scope in self._quiet_durations else "pointer"
        now = self._clock()
        triggered: str | None = None
        with self._lock:
            self._last_human_event_ts[clean_scope] = now
            active = self._active_ui_count > 0
            override_on = self._mouse_override_enabled
            if clean_scope == "keyboard" and vk == VK_ESCAPE:
                esc_win = max(self._double_esc_window, 1.0)
                if self._last_esc_ts > 0.0 and (now - self._last_esc_ts) <= esc_win:
                    self._last_esc_ts = 0.0
                    triggered = "double_esc"
                else:
                    self._last_esc_ts = now

        if triggered is not None:
            self._fire_takeover(triggered)
            return triggered

        if not active or self._guard.aborted or not override_on:
            return None

        reason_map = {
            "pointer": "mouse_override",
            "click": "human_click",
            "keyboard": "human_keyboard",
        }
        reason = reason_map.get(clean_scope, "mouse_override")
        self._fire_takeover(reason)
        return reason

    def start(self) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._stop_event.clear()
                self._thread = threading.Thread(
                    target=self._loop, name="JarvisHumanTakeover", daemon=True
                )
                self._thread.start()
            if (
                self._use_low_level_hooks
                and sys.platform == "win32"
                and (self._hook_thread is None or not self._hook_thread.is_alive())
            ):
                self._hook_thread = threading.Thread(
                    target=self._hook_loop, name="JarvisInputHooks", daemon=True
                )
                self._hook_thread.start()

    def stop(self, timeout: float = 1.5) -> None:
        self._stop_event.set()
        thread: threading.Thread | None
        hook_thread: threading.Thread | None
        hook_tid: int
        with self._lock:
            thread = self._thread
            self._thread = None
            hook_thread = self._hook_thread
            self._hook_thread = None
            hook_tid = self._hook_thread_id
            self._hook_thread_id = 0
        if hook_tid and sys.platform == "win32":
            try:
                ctypes.windll.user32.PostThreadMessageW(hook_tid, WM_QUIT, 0, 0)
            except Exception:
                pass
        if thread is not None:
            thread.join(timeout=timeout)
        if hook_thread is not None:
            hook_thread.join(timeout=timeout)

    def _hook_loop(self) -> None:
        if sys.platform != "win32":
            return
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        LRESULT = ctypes.c_ssize_t
        HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

        user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
        user32.SetWindowsHookExW.restype = wintypes.HHOOK
        user32.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
        user32.CallNextHookEx.restype = LRESULT
        user32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
        user32.UnhookWindowsHookEx.restype = wintypes.BOOL
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD

        with self._lock:
            self._hook_thread_id = int(kernel32.GetCurrentThreadId())

        mouse_hook = None
        kbd_hook = None

        def _mouse_proc(n_code: int, w_param: int, l_param: int) -> int:
            if n_code >= 0 and l_param:
                try:
                    info = ctypes.cast(l_param, ctypes.POINTER(_MSLLHOOKSTRUCT)).contents
                    if int(info.dwExtraInfo) != JARVIS_INPUT_MAGIC:
                        if w_param in (WM_LBUTTONDOWN, WM_RBUTTONDOWN, WM_MBUTTONDOWN):
                            self.record_human_event("click", extra_info=int(info.dwExtraInfo))
                        elif w_param == WM_MOUSEMOVE:
                            self.record_human_event("pointer", extra_info=int(info.dwExtraInfo))
                except Exception:
                    pass
            return int(user32.CallNextHookEx(mouse_hook, n_code, w_param, l_param))

        def _kbd_proc(n_code: int, w_param: int, l_param: int) -> int:
            if n_code >= 0 and l_param and w_param in (WM_KEYDOWN, WM_SYSKEYDOWN):
                try:
                    info = ctypes.cast(l_param, ctypes.POINTER(_KBDLLHOOKSTRUCT)).contents
                    if int(info.dwExtraInfo) != JARVIS_INPUT_MAGIC:
                        self.record_human_event(
                            "keyboard",
                            extra_info=int(info.dwExtraInfo),
                            vk=int(info.vkCode),
                        )
                except Exception:
                    pass
            return int(user32.CallNextHookEx(kbd_hook, n_code, w_param, l_param))

        mouse_cb = HOOKPROC(_mouse_proc)
        kbd_cb = HOOKPROC(_kbd_proc)
        self._hook_refs = [mouse_cb, kbd_cb]

        try:
            mouse_hook = user32.SetWindowsHookExW(WH_MOUSE_LL, mouse_cb, None, 0)
            kbd_hook = user32.SetWindowsHookExW(WH_KEYBOARD_LL, kbd_cb, None, 0)
            if not mouse_hook and not kbd_hook:
                logger.debug("Low-level Win32 input hooks unavailable; using polling fallback.")
                return
            msg = wintypes.MSG()
            while not self._stop_event.is_set():
                ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if ret <= 0:
                    break
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        except Exception as exc:
            logger.debug("Low-level input hook loop stopped (%s).", exc)
        finally:
            if mouse_hook:
                try:
                    user32.UnhookWindowsHookEx(mouse_hook)
                except Exception:
                    pass
            if kbd_hook:
                try:
                    user32.UnhookWindowsHookEx(kbd_hook)
                except Exception:
                    pass
            self._hook_refs = []
            with self._lock:
                self._hook_thread_id = 0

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
