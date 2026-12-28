"""Native Win32 window manager plugin (focus, snap left/right/split, maximize, minimize)."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import logging
import os
import re
import sys
from collections.abc import Callable
from typing import Any

import psutil

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)

logger = logging.getLogger(__name__)

_SW_RESTORE = 9
_SW_MINIMIZE = 6
_SW_MAXIMIZE = 3
_SWP_SHOWWINDOW = 0x0040
_SPI_GETWORKAREA = 0x0030
_GW_OWNER = 4

_SKIP_TITLES: frozenset[str] = frozenset(
    {"jarvis", "ultron", "program manager", "taskbar", "windows input experience"}
)

_SNAP_SPLIT_RE = re.compile(r"^snap\s+(.+?)\s+left\s+and\s+(.+?)\s+right$")
_SNAP_ONE_RE = re.compile(r"^snap\s+(.+?)\s+(left|right)$")
_FOCUS_RE = re.compile(r"^(?:switch\s+to|focus|bring\s+up)\s+(.+?)(?:\s+window)?$")
_MIN_OTHERS_RE = re.compile(r"^minimize\s+everything\s+except\s+(.+)$")
_MAX_MIN_RE = re.compile(r"^(maximize|minimize)\s+(?:this\s+)?window$")


def _get_work_area() -> tuple[int, int, int, int]:
    rect = wintypes.RECT()
    ok = ctypes.windll.user32.SystemParametersInfoW(_SPI_GETWORKAREA, 0, ctypes.byref(rect), 0)
    if ok:
        return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
    w = int(ctypes.windll.user32.GetSystemMetrics(0))
    h = int(ctypes.windll.user32.GetSystemMetrics(1))
    return (0, 0, w, h)


def list_visible_windows() -> list[tuple[int, str]]:
    """List (hwnd, title) of user desktop windows excluding Jarvis, Taskbar, and Program Manager."""
    if sys.platform != "win32":
        return []
    user32 = ctypes.windll.user32
    own_pid = os.getpid()
    found: list[tuple[int, str]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _enum_cb(hwnd: int, _lp: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        if user32.GetWindow(hwnd, _GW_OWNER):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title or title.lower() in _SKIP_TITLES:
            return True
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if int(pid.value) == own_pid:
            return True
        found.append((int(hwnd), title))
        return True

    user32.EnumWindows(_enum_cb, 0)
    return found


def _get_window_process_name(hwnd: int) -> str:
    """Return lowercase executable stem (e.g. 'antigravity') for a window handle, or ''."""
    if sys.platform != "win32":
        return ""
    try:
        pid = ctypes.c_ulong(0)
        ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value:
            return ""
        name = psutil.Process(int(pid.value)).name() or ""
        return name.strip().lower().removesuffix(".exe")
    except Exception:
        return ""


def _get_foreground_window(pool: list[tuple[int, str]]) -> tuple[int, str] | None:
    if sys.platform == "win32":
        try:
            fg = int(ctypes.windll.user32.GetForegroundWindow())
            for hwnd, title in pool:
                if hwnd == fg:
                    return (hwnd, title)
        except Exception:
            pass
    return pool[0] if pool else None


def _match_window(
    query: str,
    windows: list[tuple[int, str]] | None = None,
    proc_name_fn: Callable[[int], str] = _get_window_process_name,
) -> tuple[int, str] | None:
    pool = windows if windows is not None else list_visible_windows()
    q = (query or "").strip().lower()
    if not q or q in ("this", "current", "active", "focused", "this window", "current window"):
        return _get_foreground_window(pool)
    exact = [w for w in pool if w[1].lower() == q]
    if exact:
        return exact[0]
    contains = [w for w in pool if q in w[1].lower()]
    if contains:
        return contains[0]
    q_clean = re.sub(r"[\s._-]+", "", q.removesuffix(".exe"))
    if q_clean:
        for hwnd, title in pool:
            if q_clean in re.sub(r"[\s._-]+", "", title.lower()):
                return (hwnd, title)
        for hwnd, title in pool:
            proc_name = proc_name_fn(hwnd) or ""
            proc_clean = re.sub(r"[\s._-]+", "", proc_name.lower().removesuffix(".exe"))
            if proc_clean and (
                q_clean == proc_clean
                or q_clean in proc_clean
                or (len(proc_clean) >= 4 and proc_clean in q_clean)
            ):
                return (hwnd, title)
    return None


def focus_window(query: str) -> str | None:
    """Restore and bring the matching desktop window to the foreground."""
    if sys.platform != "win32":
        return None
    hit = _match_window(query)
    if hit is None:
        return None
    hwnd, title = hit
    user32 = ctypes.windll.user32
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, _SW_RESTORE)
    user32.SetForegroundWindow(hwnd)
    return title


def snap_window(query: str, side: str) -> str | None:
    """Snap a window to the left or right half of the desktop work area."""
    if sys.platform != "win32":
        return None
    hit = _match_window(query)
    if hit is None:
        return None
    hwnd, title = hit
    user32 = ctypes.windll.user32
    user32.ShowWindow(hwnd, _SW_RESTORE)
    left, top, right, bottom = _get_work_area()
    half_w = (right - left) // 2
    height = bottom - top
    x = left if side == "left" else left + half_w
    user32.SetWindowPos(hwnd, 0, x, top, half_w, height, _SWP_SHOWWINDOW)
    user32.SetForegroundWindow(hwnd)
    return title


def show_window_state(query: str, cmd: int) -> str | None:
    if sys.platform != "win32":
        return None
    hit = _match_window(query)
    if hit is None:
        return None
    hwnd, title = hit
    ctypes.windll.user32.ShowWindow(hwnd, cmd)
    return title


def minimize_other_windows(keep_query: str) -> int:
    if sys.platform != "win32":
        return 0
    windows = list_visible_windows()
    keep = _match_window(keep_query, windows)
    if keep is None:
        return 0
    keep_hwnd = keep[0]
    user32 = ctypes.windll.user32
    count = 0
    for hwnd, _title in windows:
        if hwnd == keep_hwnd:
            user32.ShowWindow(hwnd, _SW_RESTORE)
            user32.SetForegroundWindow(hwnd)
        else:
            user32.ShowWindow(hwnd, _SW_MINIMIZE)
            count += 1
    return count


class WindowControlPlugin(CommandPlugin):
    """Instant native Win32 window focus, snapping, maximize, and minimize controls."""

    def __init__(
        self,
        list_fn: Callable[[], list[tuple[int, str]]] = list_visible_windows,
        focus_fn: Callable[[str], str | None] = focus_window,
        snap_fn: Callable[[str, str], str | None] = snap_window,
        minimize_others_fn: Callable[[str], int] = minimize_other_windows,
        state_fn: Callable[[str, int], str | None] = show_window_state,
    ) -> None:
        self._list_fn = list_fn
        self._focus_fn = focus_fn
        self._snap_fn = snap_fn
        self._min_others_fn = minimize_others_fn
        self._state_fn = state_fn
        self._spec = CommandSpec(
            name="window_control",
            description=(
                "Instantly list, focus, snap left/right/split-screen, maximize, minimize, "
                "or minimize all other desktop windows using native Win32 APIs."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'list', 'focus', 'snap_left', 'snap_right', 'snap_split', 'maximize', 'minimize', or 'minimize_others'.",
                "window": "Window title keyword (e.g. 'Brave', 'WhatsApp', 'VS Code').",
                "second_window": "Right-half window keyword when action is 'snap_split'.",
            },
            examples=[
                "snap Brave left and WhatsApp right",
                "switch to VS Code",
                "minimize everything except Brave",
            ],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_SNAP_SPLIT_RE,
                extractor=lambda m: {
                    "action": "snap_split",
                    "window": m.group(1).strip(),
                    "second_window": m.group(2).strip(),
                },
            ),
            CommandPattern(
                regex=_SNAP_ONE_RE,
                extractor=lambda m: {
                    "action": f"snap_{m.group(2).strip().lower()}",
                    "window": m.group(1).strip(),
                },
            ),
            CommandPattern(
                regex=_MIN_OTHERS_RE,
                extractor=lambda m: {"action": "minimize_others", "window": m.group(1).strip()},
            ),
            CommandPattern(
                regex=_MAX_MIN_RE,
                extractor=lambda m: {"action": m.group(1).strip().lower()},
            ),
            CommandPattern(
                regex=_FOCUS_RE,
                extractor=lambda m: {"action": "focus", "window": m.group(1).strip()},
            ),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "list").strip().lower()
        win = str(args.get("window") or "").strip()
        second = str(args.get("second_window") or "").strip()

        if action == "list":
            wins = self._list_fn()
            titles = [t for _h, t in wins[:10]]
            if not titles:
                return CommandResult(success=True, spoken_response="No open desktop windows detected, sir.", data={"windows": []})
            return CommandResult(
                success=True,
                spoken_response=f"Open windows include {', '.join(titles[:5])}, sir.",
                data={"windows": titles, "count": len(wins)},
            )

        if action == "focus":
            title = self._focus_fn(win)
            if not title:
                return CommandResult(success=False, spoken_response=f"I couldn't find an open window matching '{win}', sir.")
            return CommandResult(success=True, spoken_response=f"Switched to {title}, sir.", data={"window": title})

        if action in ("snap_left", "snap_right"):
            side = "left" if action == "snap_left" else "right"
            title = self._snap_fn(win, side)
            if not title:
                return CommandResult(success=False, spoken_response=f"I couldn't find an open window matching '{win}', sir.")
            return CommandResult(success=True, spoken_response=f"Snapped {title} to the {side}, sir.", data={"window": title, "side": side})

        if action == "snap_split":
            left_t = self._snap_fn(win, "left")
            right_t = self._snap_fn(second, "right")
            if not left_t and not right_t:
                return CommandResult(success=False, spoken_response="I couldn't find either window to snap, sir.")
            return CommandResult(
                success=bool(left_t and right_t),
                spoken_response=f"Snapped {left_t or win} left and {right_t or second} right, sir.",
                data={"left": left_t, "right": right_t},
            )

        if action == "maximize":
            title = self._state_fn(win, _SW_MAXIMIZE)
            if not title:
                return CommandResult(success=False, spoken_response="I couldn't find a window to maximize, sir.")
            return CommandResult(success=True, spoken_response=f"Maximized {title}, sir.", data={"window": title})

        if action == "minimize":
            title = self._state_fn(win, _SW_MINIMIZE)
            if not title:
                return CommandResult(success=False, spoken_response="I couldn't find a window to minimize, sir.")
            return CommandResult(success=True, spoken_response=f"Minimized {title}, sir.", data={"window": title})

        if action == "minimize_others":
            count = self._min_others_fn(win)
            return CommandResult(
                success=True,
                spoken_response=f"Minimized {count} other windows, sir.",
                data={"minimized_count": count, "kept": win},
            )

        return CommandResult(success=False, spoken_response="Unknown window action, sir.")
