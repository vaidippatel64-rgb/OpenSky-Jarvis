"""Watch-Me-Do-It demonstration recorder turning real clicks/shortcuts into learned workflows."""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from jarvis.vision.ui_tree import UIElementMatch, get_element_at_point

logger = logging.getLogger(__name__)

_VK_LBUTTON = 0x01
_VK_RBUTTON = 0x02
_VK_CONTROL = 0x11
_VK_WATCH_SINGLE: tuple[tuple[int, str], ...] = (
    (0x0D, "enter"),
    (0x1B, "escape"),
    (0x09, "tab"),
    (0x2E, "delete"),
)
_VK_WATCH_CTRL: tuple[tuple[int, str], ...] = (
    (0x46, "ctrl+f"),
    (0x43, "ctrl+c"),
    (0x56, "ctrl+v"),
    (0x41, "ctrl+a"),
    (0x57, "ctrl+w"),
    (0x54, "ctrl+t"),
)


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


@dataclass(frozen=True)
class RecordedStep:
    """A single user-demonstrated UI step captured during Watch-Me-Do-It mode."""

    action: str  # "click" | "right_click" | "key"
    target_name: str = ""
    control_type: str = ""
    window_title: str = ""
    x: int = 0
    y: int = 0
    keys: str = ""


def format_steps_as_instruction(steps: list[RecordedStep]) -> tuple[str, str]:
    """Infer the primary app name and produce concise numbered steps for LearningStore."""
    if not steps:
        return ("general", "")

    app_counts: dict[str, int] = {}
    lines: list[str] = []
    for idx, step in enumerate(steps, start=1):
        win = step.window_title.strip()
        if win:
            low = win.lower()
            for candidate in ("whatsapp", "brave", "edge", "chrome", "obsidian", "discord", "spotify", "settings"):
                if candidate in low:
                    app_counts[candidate] = app_counts.get(candidate, 0) + 1
                    break
            else:
                token = low.split(" - ")[-1].strip()[:24]
                if token and token not in ("jarvis", "ultron"):
                    app_counts[token] = app_counts.get(token, 0) + 1

        if step.action in ("click", "right_click"):
            verb = "Right-click" if step.action == "right_click" else "Click"
            if step.target_name:
                ct_note = f" ({step.control_type})" if step.control_type else ""
                win_note = f" in {step.window_title}" if step.window_title else ""
                lines.append(
                    f"{idx}. {verb} '{step.target_name}'{ct_note}{win_note} near ({step.x}, {step.y})."
                )
            else:
                lines.append(f"{idx}. {verb} near ({step.x}, {step.y}).")
        elif step.action == "key" and step.keys:
            lines.append(f"{idx}. Press {step.keys}.")

    inferred_app = max(app_counts, key=app_counts.get) if app_counts else "general"  # type: ignore[arg-type]
    return (inferred_app, " ".join(lines))


def _default_cursor_pos() -> tuple[int, int]:
    pt = _POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
    return (int(pt.x), int(pt.y))


def _default_key_down(vk: int) -> bool:
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


class DemoRecorder:
    """Lightweight 30 Hz background watcher recording user clicks and shortcuts safely."""

    def __init__(
        self,
        point_inspector: Callable[[int, int], UIElementMatch | None] = get_element_at_point,
        cursor_pos_fn: Callable[[], tuple[int, int]] = _default_cursor_pos,
        key_down_fn: Callable[[int], bool] = _default_key_down,
        max_duration_seconds: float = 90.0,
    ) -> None:
        self._inspect = point_inspector
        self._cursor_pos = cursor_pos_fn
        self._key_down = key_down_fn
        self._max_duration = float(max_duration_seconds)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._steps: list[RecordedStep] = []
        self._title = ""
        self._app = ""

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    @property
    def pending_meta(self) -> tuple[str, str]:
        with self._lock:
            return (self._title, self._app)

    def start(self, title: str = "", app: str = "") -> bool:
        if sys.platform != "win32":
            return False
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._steps = []
            self._title = (title or "").strip()
            self._app = (app or "").strip().lower()
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._poll_loop, name="JarvisDemoRecorder", daemon=True
            )
            self._thread.start()
            logger.info("Watch-Me-Do-It recorder started (title=%r, app=%r).", self._title, self._app)
            return True

    def stop(self) -> list[RecordedStep]:
        with self._lock:
            t = self._thread
            self._stop_event.set()
        if t is not None:
            t.join(timeout=1.0)
        with self._lock:
            self._thread = None
            steps = list(self._steps)
            self._steps = []
        logger.info("Watch-Me-Do-It recorder stopped (%d steps).", len(steps))
        return steps

    def cancel(self) -> None:
        self.stop()

    def _poll_loop(self) -> None:
        deadline = time.monotonic() + self._max_duration
        prev_down: dict[int, bool] = {}
        last_click_time = 0.0
        last_click_sig: tuple[str, int, int] = ("", -1, -1)

        all_vks = [_VK_LBUTTON, _VK_RBUTTON] + [vk for vk, _ in _VK_WATCH_SINGLE] + [vk for vk, _ in _VK_WATCH_CTRL]
        for vk in all_vks:
            try:
                prev_down[vk] = self._key_down(vk)
            except Exception:
                prev_down[vk] = False

        while not self._stop_event.is_set() and time.monotonic() < deadline:
            time.sleep(0.033)
            try:
                for vk, action in ((_VK_LBUTTON, "click"), (_VK_RBUTTON, "right_click")):
                    down = self._key_down(vk)
                    if down and not prev_down.get(vk, False):
                        px, py = self._cursor_pos()
                        now = time.monotonic()
                        info = self._inspect(px, py)
                        if info is not None and info.window_title.strip().lower() in ("jarvis", "ultron"):
                            prev_down[vk] = down
                            continue
                        x_norm = info.x if info else 0
                        y_norm = info.y if info else 0
                        sig = (action, x_norm // 15, y_norm // 15)
                        if (now - last_click_time) > 0.25 or sig != last_click_sig:
                            last_click_time = now
                            last_click_sig = sig
                            step = RecordedStep(
                                action=action,
                                target_name=info.name if info else "",
                                control_type=info.control_type if info else "",
                                window_title=info.window_title if info else "",
                                x=x_norm,
                                y=y_norm,
                            )
                            with self._lock:
                                self._steps.append(step)
                    prev_down[vk] = down

                ctrl_down = self._key_down(_VK_CONTROL)
                if ctrl_down:
                    for vk, combo in _VK_WATCH_CTRL:
                        down = self._key_down(vk)
                        if down and not prev_down.get(vk, False):
                            with self._lock:
                                self._steps.append(RecordedStep(action="key", keys=combo))
                        prev_down[vk] = down
                else:
                    for vk, key_name in _VK_WATCH_SINGLE:
                        down = self._key_down(vk)
                        if down and not prev_down.get(vk, False):
                            with self._lock:
                                self._steps.append(RecordedStep(action="key", keys=key_name))
                        prev_down[vk] = down
                    for vk, _combo in _VK_WATCH_CTRL:
                        prev_down[vk] = self._key_down(vk)
            except Exception as exc:
                logger.debug("DemoRecorder poll error: %s", exc)
