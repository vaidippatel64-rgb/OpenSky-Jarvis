"""Safe, DPI-independent Win32 SendInput UI automation plugins for Jarvis."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import difflib
import json
import logging
import re
import sys
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.security.safety_gate import SafetyGate
from jarvis.vision.som import MarkRegistry
from jarvis.vision.ui_tree import UIElementLocator

logger = logging.getLogger(__name__)

# Unique magic tag stamped in Win32 SendInput dwExtraInfo so WH_MOUSE_LL / WH_KEYBOARD_LL
# hooks ignore Jarvis's own synthetic input while detecting real user takeover instantly.
JARVIS_INPUT_MAGIC: int = 0x4A525653  # "JRVS"

# Win32 SendInput constants
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
WHEEL_DELTA = 120

SENSITIVE_TARGET_KEYWORDS: tuple[str, ...] = (
    "delete",
    "remove",
    "uninstall",
    "format",
    "wipe",
    "purchase",
    "buy",
    "pay",
    "checkout",
    "order",
    "add to cart",
    "send email",
    "send message",
    "submit payment",
    "factory reset",
    "reset pc",
    "sign out",
    "log out",
    "shut down",
    "restart",
)

_SENSITIVE_PHRASE_RE = re.compile(
    r"\b(?:delete|remove|uninstall|format|wipe|purchase|buy\s+now|"
    r"place\s+(?:your\s+)?order|proceed\s+to\s+(?:buy|checkout)|pay\s+now|"
    r"checkout|submit\s+payment|add\s+to\s+cart|send\s+email|send\s+message|"
    r"factory\s+reset|reset\s+pc|sign\s+out|log\s+out|shut\s+down|restart)\b"
)
_SENSITIVE_SHORT_RE = re.compile(r"\b(?:buy|pay|order)\b")

ALWAYS_BLOCKED_COMBOS: frozenset[str] = frozenset(
    {"ctrl+alt+del", "ctrl+alt+delete"}
)

CONFIRM_KEY_COMBOS: frozenset[str] = frozenset({"alt+f4", "win+r", "shift+del", "ctrl+shift+del"})

_KEY_VK_MAP: dict[str, int] = {
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "shift": 0x10,
    "win": 0x5B,
    "meta": 0x5B,
    "enter": 0x0D,
    "return": 0x0D,
    "escape": 0x1B,
    "esc": 0x1B,
    "tab": 0x09,
    "backspace": 0x08,
    "space": 0x20,
    "delete": 0x2E,
    "del": 0x2E,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pgup": 0x21,
    "pagedown": 0x22,
    "pgdn": 0x22,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
    "f6": 0x75,
    "f7": 0x76,
    "f8": 0x77,
    "f9": 0x78,
    "f10": 0x79,
    "f11": 0x7A,
    "f12": 0x7B,
}

_TYPE_RE = re.compile(r"^type\s+(.+)$")
_SCROLL_RE = re.compile(
    r"^scroll\s+(up|down)(?:\s+(a\s+little|slightly|a\s+lot|far|\d+))?$"
)
_SCROLL_REPEAT_RE = re.compile(r"^(?:scroll\s+again|again|more)$")
_SCROLL_HALF_REPEAT_RE = re.compile(r"^(?:a\s+little\s+more|slightly\s+more)$")
_GUIDE_HIGHLIGHT_RE = re.compile(
    r"^(?:show\s+me\s+where|point\s+to|highlight|circle)\s+(?:the\s+)?(.+?)(?:\s+is)?$",
    re.IGNORECASE,
)
_CLEAR_ANNOTATIONS_RE = re.compile(
    r"^clear\s+(?:annotations|highlights|drawings|overlays)$",
    re.IGNORECASE,
)


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("_union",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("_union", _INPUT_UNION),
    ]


class UIAutomationGuard:
    """Thread-safe runtime kill-switch, dry-run/guide toggle, takeover flag, and bot cursor tracker."""

    def __init__(
        self,
        enabled: bool = True,
        dry_run: bool = False,
        guide_mode: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        self._enabled = bool(enabled)
        self._dry_run = bool(dry_run)
        self._guide_mode = bool(guide_mode)
        self._aborted = False
        self._abort_reason = ""
        self._bot_cursor: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> bool:
        with self._lock:
            self._enabled = bool(enabled)
        logger.info("UI automation enabled set to %s.", enabled)
        return self._enabled

    @property
    def dry_run(self) -> bool:
        with self._lock:
            return self._dry_run

    def set_dry_run(self, dry_run: bool) -> bool:
        with self._lock:
            self._dry_run = bool(dry_run)
        logger.info("UI automation dry-run mode set to %s.", dry_run)
        return self._dry_run

    @property
    def guide_mode(self) -> bool:
        with self._lock:
            return self._guide_mode

    def set_guide_mode(self, guide_mode: bool) -> bool:
        with self._lock:
            self._guide_mode = bool(guide_mode)
        logger.info("UI automation guide mode set to %s.", guide_mode)
        return self._guide_mode

    @property
    def aborted(self) -> bool:
        with self._lock:
            return self._aborted

    @property
    def abort_reason(self) -> str:
        with self._lock:
            return self._abort_reason

    def trigger_takeover(self, reason: str) -> None:
        with self._lock:
            self._aborted = True
            self._abort_reason = str(reason or "takeover")
        logger.info("UI automation takeover triggered (%s).", self._abort_reason)

    def clear_takeover(self) -> None:
        with self._lock:
            self._aborted = False
            self._abort_reason = ""

    def record_bot_cursor(self, x_norm: float, y_norm: float) -> None:
        with self._lock:
            self._bot_cursor = (float(x_norm), float(y_norm), time.monotonic())

    def last_bot_cursor(self) -> tuple[float, float, float]:
        with self._lock:
            return self._bot_cursor


def norm_to_abs_mouse(x_norm: float, y_norm: float) -> tuple[int, int]:
    """Map normalized 0..1000 coords to DPI-independent Win32 0..65535 absolute coords."""
    cx = max(0.0, min(1000.0, float(x_norm)))
    cy = max(0.0, min(1000.0, float(y_norm)))
    return (round(cx * 65535.0 / 1000.0), round(cy * 65535.0 / 1000.0))


def norm_to_screen_pixel(
    x_norm: float, y_norm: float, width: int, height: int
) -> tuple[int, int]:
    """Map normalized 0..1000 coords to logical screen pixels."""
    cx = max(0.0, min(1000.0, float(x_norm)))
    cy = max(0.0, min(1000.0, float(y_norm)))
    return (round(cx * width / 1000.0), round(cy * height / 1000.0))


_TASKBAR_INTENT_KEYWORDS: tuple[str, ...] = (
    "taskbar",
    "start",
    "tray",
    "pinned",
    "clock",
    "notification",
    "dock",
)


def _work_area_bottom_norm() -> int:
    """Return the normalized Y bottom edge of the usable desktop work area (above taskbar)."""
    if sys.platform != "win32":
        return 1000
    try:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
        rect = wintypes.RECT()
        ok = ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0)
        h = int(ctypes.windll.user32.GetSystemMetrics(1))
        if ok and h > 0 and 0 < rect.bottom < h:
            return round(rect.bottom * 1000.0 / h)
    except Exception:
        pass
    return 944


def is_sensitive_target(description: str) -> bool:
    lowered = (description or "").strip().lower()
    if not lowered:
        return False
    if _SENSITIVE_PHRASE_RE.search(lowered):
        return True
    # Only flag standalone buy/pay/order on short button labels — not long product titles.
    if len(lowered) <= 35 and _SENSITIVE_SHORT_RE.search(lowered):
        return True
    return False


def _ensure_cursor_in_scrollable_area(
    guard: UIAutomationGuard | None = None,
    target_x: float | None = None,
    target_y: float | None = None,
) -> None:
    """Move cursor to target or screen center before scrolling if hovering over edges, sidebars, tab bar, or taskbar."""
    if sys.platform != "win32":
        return
    try:
        dest_x: float | None = None
        dest_y: float | None = None
        if target_x is not None and target_y is not None:
            dest_x = max(0.0, min(1000.0, float(target_x)))
            dest_y = max(0.0, min(1000.0, float(target_y)))
        else:
            pt = wintypes.POINT()
            if not ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
                return
            w = max(1, int(ctypes.windll.user32.GetSystemMetrics(0)))
            h = max(1, int(ctypes.windll.user32.GetSystemMetrics(1)))
            x_norm = pt.x * 1000.0 / w
            y_norm = pt.y * 1000.0 / h
            if y_norm < 160.0 or y_norm >= 930.0 or x_norm < 120.0 or x_norm > 880.0:
                dest_x = 500.0
                dest_y = 500.0
        if dest_x is not None and dest_y is not None:
            if guard is not None:
                guard.record_bot_cursor(dest_x, dest_y)
            abs_x, abs_y = norm_to_abs_mouse(dest_x, dest_y)
            move_in = INPUT(
                type=INPUT_MOUSE,
                mi=MOUSEINPUT(
                    dx=abs_x,
                    dy=abs_y,
                    mouseData=0,
                    dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE,
                    time=0,
                    dwExtraInfo=JARVIS_INPUT_MAGIC,
                ),
            )
            _send_inputs([move_in])
            time.sleep(0.02)
    except Exception:
        pass


def _send_inputs(inputs: list[INPUT]) -> None:
    if not inputs:
        return
    arr = (INPUT * len(inputs))(*inputs)
    ctypes.windll.user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))


def emit_click_visual(
    callback: Callable[..., None] | None,
    x: float,
    y: float,
    label: str = "",
) -> None:
    """Emit click visual with optional label while remaining compatible with 2-arg callbacks."""
    if callback is None:
        return
    try:
        callback(x, y, label)
    except TypeError:
        callback(x, y)


def emit_highlight_visual(
    callback: Callable[..., None] | None,
    left: float,
    top: float,
    right: float,
    bottom: float,
    shape: str = "box",
    label: str = "",
) -> None:
    """Emit highlight/annotation visual while staying compatible with legacy 4-arg callbacks."""
    if callback is None:
        return
    try:
        callback(left, top, right, bottom, shape, label)
    except TypeError:
        callback(left, top, right, bottom)


def invoke_click_fn(
    click_fn: Callable[..., None],
    guard: UIAutomationGuard | None,
    x_norm: float,
    y_norm: float,
    button: str = "left",
    double_click: bool = False,
) -> None:
    """Invoke win32_click with automatic cursor restoration, or call injected fakes unchanged."""
    if click_fn is win32_click and button.strip().lower() != "right":
        win32_click(
            x_norm,
            y_norm,
            button,
            double_click,
            restore_cursor=True,
            guard=guard,
        )
        return
    click_fn(x_norm, y_norm, button, double_click)


def _name_matches_expected(actual: str, expected: str) -> bool:
    act = " ".join((actual or "").strip().lower().split())
    exp = " ".join((expected or "").strip().lower().split())
    if not act or not exp:
        return False
    if exp in act or (len(act) >= 4 and act in exp):
        return True
    exp_tokens = set(exp.split())
    act_tokens = set(act.split())
    if exp_tokens and act_tokens and (len(exp_tokens & act_tokens) / max(1, len(exp_tokens))) >= 0.5:
        return True
    return difflib.SequenceMatcher(None, exp, act).ratio() >= 0.65


def win32_click(
    x_norm: float,
    y_norm: float,
    button: str = "left",
    double_click: bool = False,
    *,
    restore_cursor: bool = False,
    guard: UIAutomationGuard | None = None,
) -> None:
    """Move cursor smoothly to normalized coordinates and click via SendInput."""
    is_right = button.strip().lower() == "right"
    saved_px: tuple[int, int] | None = None
    if restore_cursor and sys.platform == "win32" and not is_right:
        try:
            pt = wintypes.POINT()
            if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
                saved_px = (int(pt.x), int(pt.y))
        except Exception:
            saved_px = None

    if guard is not None:
        guard.record_bot_cursor(x_norm, y_norm)
    abs_x, abs_y = norm_to_abs_mouse(x_norm, y_norm)
    move_in = INPUT(
        type=INPUT_MOUSE,
        mi=MOUSEINPUT(
            dx=abs_x,
            dy=abs_y,
            mouseData=0,
            dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE,
            time=0,
            dwExtraInfo=JARVIS_INPUT_MAGIC,
        ),
    )
    _send_inputs([move_in])
    time.sleep(0.025)  # Allow hover states in Windows Settings / browsers to settle.

    down_flag = MOUSEEVENTF_RIGHTDOWN if is_right else MOUSEEVENTF_LEFTDOWN
    up_flag = MOUSEEVENTF_RIGHTUP if is_right else MOUSEEVENTF_LEFTUP
    clicks = 2 if double_click else 1
    for i in range(clicks):
        down = INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(abs_x, abs_y, 0, down_flag | MOUSEEVENTF_ABSOLUTE, 0, JARVIS_INPUT_MAGIC))
        up = INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(abs_x, abs_y, 0, up_flag | MOUSEEVENTF_ABSOLUTE, 0, JARVIS_INPUT_MAGIC))
        _send_inputs([down, up])
        if i + 1 < clicks:
            time.sleep(0.04)

    if saved_px is not None:
        try:
            time.sleep(0.02)
            sw = max(1, int(ctypes.windll.user32.GetSystemMetrics(0)))
            sh = max(1, int(ctypes.windll.user32.GetSystemMetrics(1)))
            orig_x_norm = max(0.0, min(1000.0, saved_px[0] * 1000.0 / sw))
            orig_y_norm = max(0.0, min(1000.0, saved_px[1] * 1000.0 / sh))
            if guard is not None:
                guard.record_bot_cursor(orig_x_norm, orig_y_norm)
            if saved_px[0] < 0 or saved_px[0] >= sw or saved_px[1] < 0 or saved_px[1] >= sh:
                ctypes.windll.user32.SetCursorPos(saved_px[0], saved_px[1])
            else:
                rx, ry = norm_to_abs_mouse(orig_x_norm, orig_y_norm)
                restore_in = INPUT(
                    type=INPUT_MOUSE,
                    mi=MOUSEINPUT(
                        dx=rx,
                        dy=ry,
                        mouseData=0,
                        dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE,
                        time=0,
                        dwExtraInfo=JARVIS_INPUT_MAGIC,
                    ),
                )
                _send_inputs([restore_in])
        except Exception:
            pass


def win32_scroll(direction: str = "down", amount: int = 3) -> None:
    """Scroll vertically via SendInput MOUSEEVENTF_WHEEL."""
    clamped = max(1, min(10, int(amount)))
    sign = 1 if direction.strip().lower() == "up" else -1
    delta = sign * WHEEL_DELTA * clamped
    inp = INPUT(
        type=INPUT_MOUSE,
        mi=MOUSEINPUT(0, 0, delta & 0xFFFFFFFF, MOUSEEVENTF_WHEEL, 0, JARVIS_INPUT_MAGIC),
    )
    _send_inputs([inp])


def _open_clipboard_with_retry(attempts: int = 3) -> Any:
    import win32clipboard

    for i in range(max(1, attempts)):
        try:
            win32clipboard.OpenClipboard()
            return win32clipboard
        except Exception:
            if i + 1 == attempts:
                raise
            time.sleep(0.02)
    raise RuntimeError("Could not open clipboard")


def _paste_text_preserving_clipboard(text: str, press_enter: bool = False) -> bool:
    """Paste longer or multi-line text reliably via Ctrl+V while preserving clipboard."""
    try:
        from jarvis.services.clipboard_history import suppress_clipboard_history

        suppress_clipboard_history(0.8)
    except Exception:
        pass

    crlf_text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")
    had_text = False
    saved_text = ""
    try:
        import win32con

        cb = _open_clipboard_with_retry(3)
        try:
            if cb.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT):
                saved_text = str(cb.GetClipboardData(win32con.CF_UNICODETEXT) or "")
                had_text = True
            cb.EmptyClipboard()
            cb.SetClipboardData(win32con.CF_UNICODETEXT, crlf_text)
        finally:
            cb.CloseClipboard()
    except Exception as exc:
        logger.debug("Clipboard paste setup failed; falling back to keystroke pacing: %s", exc)
        return False

    try:
        time.sleep(0.025)
        win32_press_key("ctrl+v")
        time.sleep(0.065)
        if press_enter:
            vk_enter = _KEY_VK_MAP["enter"]
            _send_inputs(
                [
                    INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(vk_enter, 0, 0, 0, JARVIS_INPUT_MAGIC)),
                    INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(vk_enter, 0, KEYEVENTF_KEYUP, 0, JARVIS_INPUT_MAGIC)),
                ]
            )
        return True
    except Exception as exc:
        logger.debug("Clipboard Ctrl+V failed: %s", exc)
        return False
    finally:
        if had_text:
            try:
                import win32con

                cb = _open_clipboard_with_retry(3)
                try:
                    cb.EmptyClipboard()
                    cb.SetClipboardData(win32con.CF_UNICODETEXT, saved_text)
                finally:
                    cb.CloseClipboard()
            except Exception as exc:
                logger.debug("Clipboard restore skipped: %s", exc)


def win32_type_text(text: str, press_enter: bool = False) -> None:
    """Type text reliably via clipboard-preserving Ctrl+V (long/multi-line) or paced SendInput."""
    normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    if sys.platform == "win32" and ("\n" in normalized or len(normalized) > 20):
        if _paste_text_preserving_clipboard(normalized, press_enter=press_enter):
            return

    vk_enter = _KEY_VK_MAP["enter"]
    for ch in normalized:
        if ch == "\n":
            _send_inputs(
                [
                    INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(vk_enter, 0, 0, 0, JARVIS_INPUT_MAGIC)),
                    INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(vk_enter, 0, KEYEVENTF_KEYUP, 0, JARVIS_INPUT_MAGIC)),
                ]
            )
        else:
            code = ord(ch)
            _send_inputs(
                [
                    INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(0, code, KEYEVENTF_UNICODE, 0, JARVIS_INPUT_MAGIC)),
                    INPUT(
                        type=INPUT_KEYBOARD,
                        ki=KEYBDINPUT(0, code, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, 0, JARVIS_INPUT_MAGIC),
                    ),
                ]
            )
        time.sleep(0.005)
    if press_enter:
        _send_inputs(
            [
                INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(vk_enter, 0, 0, 0, JARVIS_INPUT_MAGIC)),
                INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(vk_enter, 0, KEYEVENTF_KEYUP, 0, JARVIS_INPUT_MAGIC)),
            ]
        )


def _normalize_combo(keys: str) -> str:
    parts = [p.strip().lower() for p in keys.split("+") if p.strip()]
    canonical = []
    for part in parts:
        if part == "control":
            canonical.append("ctrl")
        elif part == "meta":
            canonical.append("win")
        elif part == "delete":
            canonical.append("del")
        elif part == "return":
            canonical.append("enter")
        elif part == "escape":
            canonical.append("esc")
        else:
            canonical.append(part)
    return "+".join(canonical)


def _parse_vk_combo(keys: str) -> list[int]:
    parts = [p.strip().lower() for p in keys.split("+") if p.strip()]
    if not parts:
        raise ValueError("Key combo cannot be empty")
    vks: list[int] = []
    for part in parts:
        if part in _KEY_VK_MAP:
            vks.append(_KEY_VK_MAP[part])
        elif len(part) == 1 and part.isalnum():
            vks.append(ord(part.upper()))
        else:
            raise ValueError(f"Unsupported key token: {part!r}")
    return vks


def win32_release_modifiers() -> None:
    """Force-release Ctrl, Alt, Shift, and Win keys so no modifier stays stuck after abort."""
    if sys.platform != "win32":
        return
    modifier_vks = (0x11, 0x12, 0x10, 0x5B)  # ctrl, alt, shift, left win
    inputs = [
        INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(vk, 0, KEYEVENTF_KEYUP, 0, JARVIS_INPUT_MAGIC))
        for vk in modifier_vks
    ]
    _send_inputs(inputs)


def win32_press_key(keys: str) -> None:
    """Press a key or modifier combination (e.g. 'enter', 'ctrl+c', 'alt+tab')."""
    vks = _parse_vk_combo(keys)
    inputs: list[INPUT] = []
    for vk in vks:
        inputs.append(INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(vk, 0, 0, 0, JARVIS_INPUT_MAGIC)))
    for vk in reversed(vks):
        inputs.append(INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(vk, 0, KEYEVENTF_KEYUP, 0, JARVIS_INPUT_MAGIC)))
    _send_inputs(inputs)


class ClickScreenPlugin(CommandPlugin):
    """Clicks a UI element at normalized 0..1000 coordinates with safety checks."""

    def __init__(
        self,
        guard: UIAutomationGuard,
        click_fn: Callable[[float, float, str, bool], None] = win32_click,
        on_click_visual: Callable[[float, float], None] | None = None,
        on_highlight_visual: Callable[[float, float, float, float], None] | None = None,
        safety_gate: SafetyGate | None = None,
    ) -> None:
        self._guard = guard
        self._click_fn = click_fn
        self._on_click_visual = on_click_visual
        self._on_highlight_visual = on_highlight_visual
        self._safety_gate = safety_gate if safety_gate is not None else SafetyGate()
        self._spec = CommandSpec(
            name="click_screen",
            description=(
                "Click a button, tab, link, or UI element on the user's screen "
                "using normalized coordinates from 0 to 1000 (0,0 is top-left; 1000,1000 is bottom-right). "
                "Always call look_at_screen first if you haven't seen the current screen."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "x": "Integer horizontal coordinate 0-1000 from the left edge of the screen.",
                "y": "Integer vertical coordinate 0-1000 from the top edge of the screen.",
                "target_description": "Short description of the UI element being clicked (e.g. 'Gaming tab').",
                "button": "'left' (default) or 'right'.",
                "double_click": "Boolean; true to double-click, false (default) for single click.",
                "confirmed": "Boolean; required true ONLY after verbal confirmation for sensitive actions (delete, buy, send, sign out, etc.).",
            },
            examples=["click the Gaming tab"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return []

    def execute(self, args: dict[str, Any]) -> CommandResult:
        if not self._guard.enabled:
            return CommandResult(
                success=False,
                spoken_response="Screen clicks and typing are currently disabled in the tray menu, sir.",
            )
        target_desc = str(args.get("target_description") or "that element").strip()
        if is_sensitive_target(target_desc) and args.get("confirmed") is not True:
            prompt = f"Shall I click {target_desc}, sir?"
            return CommandResult(
                success=False,
                spoken_response=prompt,
                data={
                    "needs_confirmation": True,
                    "prompt": prompt,
                    "instruction": "Ask the user for verbal confirmation first, then re-call click_screen with confirmed=true only if they say yes.",
                },
            )
        raw_x = args.get("x") if args.get("x") is not None else args.get("x_coordinate")
        raw_y = args.get("y") if args.get("y") is not None else args.get("y_coordinate")
        try:
            if raw_x is None or raw_y is None:
                raise KeyError("x/y")
            x = float(raw_x)
            y = float(raw_y)
        except (KeyError, TypeError, ValueError):
            return CommandResult(
                success=False,
                spoken_response="I need valid x and y coordinates between 0 and 1000 to click, sir.",
            )
        button = str(args.get("button") or "left").strip().lower()
        double_click = bool(args.get("double_click", False))
        clamped_above_taskbar = False
        work_bottom = _work_area_bottom_norm()
        desc_low = target_desc.lower()
        if y >= work_bottom and not any(kw in desc_low for kw in _TASKBAR_INTENT_KEYWORDS):
            y = max(0.0, float(work_bottom - 20))
            clamped_above_taskbar = True
            logger.info(
                "Clamped click y safely above taskbar (%d) for target %r -> y=%.0f.",
                work_bottom,
                target_desc,
                y,
            )
        if self._guard.guide_mode:
            if self._on_highlight_visual is not None:
                emit_highlight_visual(
                    self._on_highlight_visual,
                    max(0.0, x - 28.0),
                    max(0.0, y - 28.0),
                    min(1000.0, x + 28.0),
                    min(1000.0, y + 28.0),
                    shape="arrow",
                    label=target_desc,
                )
            elif self._on_click_visual is not None:
                emit_click_visual(self._on_click_visual, x, y, target_desc)
            data = {
                "guide_mode": True,
                "x": x,
                "y": y,
                "target": target_desc,
                "button": button,
            }
            if clamped_above_taskbar:
                data["clamped_above_taskbar"] = True
            return CommandResult(
                success=True,
                spoken_response=f"Guide mode: highlighted {target_desc} without clicking, sir.",
                data=data,
            )
        verdict = self._safety_gate.check_click(
            target_desc, confirmed=(args.get("confirmed") is True)
        )
        if verdict.outcome == "block":
            return CommandResult(
                success=False,
                spoken_response=f"Blocked for safety: {verdict.reason}, sir.",
                data={
                    "blocked_by_safety_gate": True,
                    "reason": verdict.reason,
                    "category": verdict.category,
                },
            )
        if verdict.outcome == "confirm":
            prompt = f"Shall I proceed with {verdict.reason}, sir?"
            return CommandResult(
                success=False,
                spoken_response=prompt,
                data={
                    "needs_confirmation": True,
                    "prompt": prompt,
                    "category": verdict.category,
                    "instruction": "Ask the user for verbal confirmation first, then re-call click_screen with confirmed=true only if they say yes.",
                },
            )
        if self._guard.dry_run:
            if self._on_highlight_visual is not None:
                self._on_highlight_visual(
                    max(0.0, x - 25.0),
                    max(0.0, y - 25.0),
                    min(1000.0, x + 25.0),
                    min(1000.0, y + 25.0),
                )
            elif self._on_click_visual is not None:
                emit_click_visual(self._on_click_visual, x, y, target_desc)
            data = {
                "dry_run": True,
                "x": x,
                "y": y,
                "target": target_desc,
                "button": button,
            }
            if clamped_above_taskbar:
                data["clamped_above_taskbar"] = True
            return CommandResult(
                success=True,
                spoken_response=f"Dry-run preview: would click {target_desc}, sir.",
                data=data,
            )
        try:
            self._guard.record_bot_cursor(x, y)
            emit_click_visual(self._on_click_visual, x, y, target_desc)
            invoke_click_fn(self._click_fn, self._guard, x, y, button, double_click)
        except Exception as exc:
            logger.warning("click_screen failed at (%.1f, %.1f): %s", x, y, exc)
            return CommandResult(
                success=False,
                spoken_response=f"I couldn't click {target_desc}, sir.",
            )
        data: dict[str, Any] = {"x": x, "y": y, "target": target_desc, "button": button}
        if clamped_above_taskbar:
            data["clamped_above_taskbar"] = True
        return CommandResult(
            success=True,
            spoken_response=f"Clicked {target_desc}, sir.",
            data=data,
        )


class TypeTextPlugin(CommandPlugin):
    """Types text into whichever field is currently focused."""

    def __init__(
        self,
        guard: UIAutomationGuard,
        type_fn: Callable[[str, bool], None] = win32_type_text,
        press_fn: Callable[[str], None] = win32_press_key,
        sleep_fn: Callable[[float], None] = time.sleep,
        safety_gate: SafetyGate | None = None,
    ) -> None:
        self._guard = guard
        self._type_fn = type_fn
        self._press_fn = press_fn
        self._sleep = sleep_fn
        self._safety_gate = safety_gate if safety_gate is not None else SafetyGate()
        self._spec = CommandSpec(
            name="type_text",
            description="Type text into the currently focused input box on the user's screen.",
            risk=RiskLevel.SAFE,
            parameters={
                "text": "The text to type.",
                "press_enter": (
                    "Boolean; default false. ONLY set true when the user explicitly says "
                    "'send', 'submit', or 'search' — never auto-send when the user just says 'type' or 'write'."
                ),
                "clear_first": (
                    "Boolean; true to select all (Ctrl+A) and clear existing text before typing "
                    "(great for replacing search bar queries)."
                ),
            },
            examples=["type hello world"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_TYPE_RE,
                extractor=lambda m: {"text": m.group(1).strip(), "press_enter": False},
            )
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        if not self._guard.enabled:
            return CommandResult(
                success=False,
                spoken_response="Screen clicks and typing are currently disabled in the tray menu, sir.",
            )
        text = str(args.get("text") or "")
        if not text:
            return CommandResult(success=False, spoken_response="What would you like me to type, sir?")
        if self._guard.guide_mode:
            return CommandResult(
                success=False,
                spoken_response="Guide mode is active (annotations only — no input sent), sir.",
                data={"guide_mode": True, "blocked_by_guide_mode": True},
            )
        press_enter = bool(args.get("press_enter", False))
        clear_first = bool(args.get("clear_first", False))
        verdict = self._safety_gate.check_text_input(
            text, confirmed=(args.get("confirmed") is True)
        )
        if verdict.outcome == "block":
            return CommandResult(
                success=False,
                spoken_response=f"Blocked for safety: {verdict.reason}, sir.",
                data={
                    "blocked_by_safety_gate": True,
                    "reason": verdict.reason,
                    "category": verdict.category,
                },
            )
        if verdict.outcome == "confirm":
            prompt = f"Hold on, sir — {verdict.reason}. Shall I still type it?"
            return CommandResult(
                success=False,
                spoken_response=prompt,
                data={
                    "needs_confirmation": True,
                    "prompt": prompt,
                    "category": verdict.category,
                    "instruction": "Ask the user for verbal confirmation first, then re-call type_text with confirmed=true only if they say yes.",
                },
            )
        if self._guard.dry_run:
            return CommandResult(
                success=True,
                spoken_response="Dry-run preview: would type that text, sir.",
                data={
                    "dry_run": True,
                    "length": len(text),
                    "press_enter": press_enter,
                    "clear_first": clear_first,
                },
            )
        try:
            if clear_first:
                self._press_fn("ctrl+a")
                self._sleep(0.035)
                self._press_fn("backspace")
                self._sleep(0.035)
            self._type_fn(text, press_enter)
        except Exception as exc:
            logger.warning("type_text failed: %s", exc)
            return CommandResult(success=False, spoken_response="I couldn't type that text, sir.")
        return CommandResult(
            success=True,
            spoken_response="Typed it in, sir.",
            data={"length": len(text), "press_enter": press_enter, "clear_first": clear_first},
        )


class ScrollScreenPlugin(CommandPlugin):
    """Scrolls the active window up or down with stateful instant repeats."""

    def __init__(
        self,
        guard: UIAutomationGuard,
        scroll_fn: Callable[[str, int], None] = win32_scroll,
        *,
        grab_fn: Callable[[], Any] | None = None,
        verify_scroll: bool = False,
        sleep_fn: Callable[[float], None] = time.sleep,
        safety_gate: SafetyGate | None = None,
    ) -> None:
        self._guard = guard
        self._scroll_fn = scroll_fn
        self._grab_fn = grab_fn
        self._verify_scroll = bool(verify_scroll)
        self._sleep = sleep_fn
        self._safety_gate = safety_gate if safety_gate is not None else SafetyGate()
        self._last_scroll: tuple[str, int] | None = None
        self._spec = CommandSpec(
            name="scroll_screen",
            description="Scroll the currently focused window up or down (supports 'again' / 'a little more').",
            risk=RiskLevel.SAFE,
            parameters={
                "direction": "'down' (default) or 'up'.",
                "amount": "Integer scroll steps from 1 to 10 (default 3).",
                "repeat": "Optional 'same' or 'half' to repeat the previous scroll.",
                "x": "Optional integer 0-1000 coordinate to place cursor before scrolling (defaults to recentering if cursor is on an edge/sidebar).",
                "y": "Optional integer 0-1000 coordinate to place cursor before scrolling (defaults to recentering if cursor is on an edge/sidebar).",
            },
            examples=["scroll down", "scroll down a lot", "again", "a little more"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @staticmethod
    def _parse_scroll_amount(token: str | None) -> int:
        if not token:
            return 3
        low = " ".join(token.strip().lower().split())
        if low in ("a little", "slightly"):
            return 1
        if low in ("a lot", "far"):
            return 7
        try:
            return max(1, min(10, int(low)))
        except ValueError:
            return 3

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_SCROLL_RE,
                extractor=lambda m: {
                    "direction": m.group(1),
                    "amount": self._parse_scroll_amount(m.group(2)),
                },
            ),
            CommandPattern(
                regex=_SCROLL_HALF_REPEAT_RE,
                extractor=lambda _m: {"repeat": "half"},
            ),
            CommandPattern(
                regex=_SCROLL_REPEAT_RE,
                extractor=lambda _m: {"repeat": "same"},
            ),
        ]

    def can_handle_direct(self, args: dict[str, Any]) -> bool:
        if "repeat" in args:
            return self._last_scroll is not None
        return True

    def execute(self, args: dict[str, Any]) -> CommandResult:
        if not self._guard.enabled:
            return CommandResult(
                success=False,
                spoken_response="Screen clicks and typing are currently disabled in the tray menu, sir.",
            )
        if self._guard.guide_mode:
            return CommandResult(
                success=False,
                spoken_response="Guide mode is active (annotations only — no input sent), sir.",
                data={"guide_mode": True, "blocked_by_guide_mode": True},
            )
        repeat_mode = str(args.get("repeat") or "").strip().lower()
        if repeat_mode in ("same", "half"):
            if self._last_scroll is None:
                return CommandResult(
                    success=False,
                    spoken_response="There's no previous scroll to repeat yet, sir.",
                )
            prev_dir, prev_amt = self._last_scroll
            direction = prev_dir
            amount = prev_amt if repeat_mode == "same" else max(1, prev_amt // 2)
        else:
            direction = str(args.get("direction") or "down").strip().lower()
            try:
                amount = max(1, min(10, int(args.get("amount", 3))))
            except (TypeError, ValueError):
                amount = 3
        verdict = self._safety_gate.check_foreground()
        if verdict.outcome == "block":
            return CommandResult(
                success=False,
                spoken_response=f"Blocked for safety: {verdict.reason}, sir.",
                data={
                    "blocked_by_safety_gate": True,
                    "reason": verdict.reason,
                    "category": verdict.category,
                },
            )
        tx: float | None = None
        ty: float | None = None
        if args.get("x") not in (None, "") and args.get("y") not in (None, ""):
            try:
                tx = float(args["x"])
                ty = float(args["y"])
            except (TypeError, ValueError):
                tx = None
                ty = None
        if self._guard.dry_run:
            return CommandResult(
                success=True,
                spoken_response=f"Dry-run preview: would scroll {direction}, sir.",
                data={"dry_run": True, "direction": direction, "amount": amount},
            )
        before_img = None
        if self._verify_scroll and (self._grab_fn is not None or sys.platform == "win32"):
            try:
                grab = self._grab_fn
                if grab is None:
                    from PIL import ImageGrab

                    grab = ImageGrab.grab
                before_img = grab()
            except Exception:
                before_img = None
        try:
            if self._scroll_fn is win32_scroll:
                _ensure_cursor_in_scrollable_area(self._guard, target_x=tx, target_y=ty)
            self._scroll_fn(direction, amount)
        except Exception as exc:
            logger.warning("scroll_screen failed: %s", exc)
            return CommandResult(success=False, spoken_response="I couldn't scroll right now, sir.")
        self._last_scroll = (direction, amount)
        data: dict[str, Any] = {"direction": direction, "amount": amount}
        if self._verify_scroll and before_img is not None:
            try:
                from jarvis.vision.outcome import scroll_moved

                self._sleep(0.12)
                grab = self._grab_fn
                if grab is None:
                    from PIL import ImageGrab

                    grab = ImageGrab.grab
                after_img = grab()
                moved = scroll_moved(
                    before_img,
                    after_img,
                    x_norm=tx if tx is not None else 500.0,
                    y_norm=ty if ty is not None else 500.0,
                    direction=direction,
                )
                data["scroll_verified"] = moved
                if not moved:
                    data["hint"] = (
                        "The pane may already be at the end or cursor wasn't over the scrollable list."
                    )
                    return CommandResult(
                        success=True,
                        spoken_response=f"Scrolled {direction}, though the pane didn't visibly move, sir.",
                        data=data,
                    )
            except Exception as exc:
                logger.debug("Scroll verification skipped: %s", exc)
        return CommandResult(
            success=True,
            spoken_response=f"Scrolled {direction}, sir.",
            data=data,
        )


class PressKeyPlugin(CommandPlugin):
    """Presses a single key or shortcut combo with safety guards."""

    def __init__(
        self,
        guard: UIAutomationGuard,
        press_fn: Callable[[str], None] = win32_press_key,
        safety_gate: SafetyGate | None = None,
    ) -> None:
        self._guard = guard
        self._press_fn = press_fn
        self._safety_gate = safety_gate if safety_gate is not None else SafetyGate()
        self._spec = CommandSpec(
            name="press_key",
            description="Press a keyboard key or shortcut combo (e.g. 'enter', 'escape', 'ctrl+c', 'ctrl+t', 'alt+tab', 'win+d').",
            risk=RiskLevel.SAFE,
            parameters={
                "keys": "Key or combo joined with '+' (e.g. 'enter', 'ctrl+c', 'alt+tab').",
                "confirmed": "Boolean; required true for guarded combos such as alt+f4 or win+r.",
            },
            examples=["press enter", "press escape"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return []

    def execute(self, args: dict[str, Any]) -> CommandResult:
        if not self._guard.enabled:
            return CommandResult(
                success=False,
                spoken_response="Screen clicks and typing are currently disabled in the tray menu, sir.",
            )
        raw_keys = str(args.get("keys") or "").strip()
        if not raw_keys:
            return CommandResult(success=False, spoken_response="Which key should I press, sir?")
        if self._guard.guide_mode:
            return CommandResult(
                success=False,
                spoken_response="Guide mode is active (annotations only — no input sent), sir.",
                data={"guide_mode": True, "blocked_by_guide_mode": True},
            )

        combo = _normalize_combo(raw_keys)
        if combo in ALWAYS_BLOCKED_COMBOS:
            return CommandResult(
                success=False,
                spoken_response="That key combination is permanently blocked for safety, sir.",
            )
        verdict = self._safety_gate.check_hotkey(
            combo, confirmed=(args.get("confirmed") is True)
        )
        if verdict.outcome == "block":
            return CommandResult(
                success=False,
                spoken_response=f"Blocked for safety: {verdict.reason}, sir.",
                data={
                    "blocked_by_safety_gate": True,
                    "reason": verdict.reason,
                    "category": verdict.category,
                },
            )
        if verdict.outcome == "confirm" or (combo in CONFIRM_KEY_COMBOS and args.get("confirmed") is not True):
            prompt = f"Shall I press {raw_keys}, sir?"
            return CommandResult(
                success=False,
                spoken_response=prompt,
                data={
                    "needs_confirmation": True,
                    "prompt": prompt,
                    "instruction": "Ask the user for verbal confirmation first, then re-call press_key with confirmed=true only if they say yes.",
                },
            )
        if self._guard.dry_run:
            return CommandResult(
                success=True,
                spoken_response=f"Dry-run preview: would press {raw_keys}, sir.",
                data={"dry_run": True, "keys": combo},
            )
        try:
            self._press_fn(raw_keys)
        except ValueError as exc:
            return CommandResult(success=False, spoken_response=str(exc))
        except Exception as exc:
            logger.warning("press_key(%r) failed: %s", raw_keys, exc)
            return CommandResult(success=False, spoken_response=f"I couldn't press {raw_keys}, sir.")
        return CommandResult(
            success=True,
            spoken_response=f"Pressed {raw_keys}, sir.",
            data={"keys": combo},
        )


class FindUIElementPlugin(CommandPlugin):
    """Finds visible buttons, chats, groups, menus, or inputs via Windows UI Automation."""

    def __init__(self, locator: UIElementLocator) -> None:
        self._locator = locator
        self._spec = CommandSpec(
            name="find_ui_element",
            description=(
                "Find visible UI elements (buttons, chats, groups, menu items, tabs, inputs) "
                "using Windows UI Automation and return exact normalized 0-1000 center coordinates."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "query": "Optional text label to search for (e.g. 'Friend Circle', 'Select messages', 'Search').",
                "window": "Optional window title filter (e.g. 'WhatsApp', 'Brave').",
                "control_type": "Optional element type filter (e.g. 'button', 'listitem', 'menuitem', 'edit').",
            },
            examples=["find the Friend Circle group in WhatsApp", "find the Search box"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return []

    def execute(self, args: dict[str, Any]) -> CommandResult:
        query = str(args.get("query") or "").strip()
        window = str(args.get("window") or "").strip()
        control_type = str(args.get("control_type") or "").strip()
        try:
            matches = self._locator.find_elements(
                query=query,
                window=window,
                control_type=control_type,
                max_results=8,
            )
        except Exception as exc:
            logger.warning("find_ui_element failed: %s", exc)
            return CommandResult(
                success=False,
                spoken_response="I couldn't inspect the window controls right now, sir.",
                data={"matches": []},
            )
        items = [
            {
                "name": m.name,
                "type": m.control_type,
                "x": m.x,
                "y": m.y,
                "window": m.window_title,
            }
            for m in matches
        ]
        if not items:
            target = query or "matching controls"
            return CommandResult(
                success=True,
                spoken_response=f"I didn't find {target} in the active window's UI tree, sir.",
                data={"matches": [], "count": 0},
            )
        top = items[0]
        return CommandResult(
            success=True,
            spoken_response=f"Found {top['name']} at ({top['x']}, {top['y']}), sir.",
            data={"matches": items, "count": len(items)},
        )


class ClickUIElementPlugin(CommandPlugin):
    """Locates and clicks a UI element by its exact Windows UI Automation label."""

    def __init__(
        self,
        guard: UIAutomationGuard,
        locator: UIElementLocator,
        click_fn: Callable[[float, float, str, bool], None] = win32_click,
        on_click_visual: Callable[[float, float], None] | None = None,
        on_highlight_visual: Callable[[float, float, float, float], None] | None = None,
        safety_gate: SafetyGate | None = None,
    ) -> None:
        self._guard = guard
        self._locator = locator
        self._click_fn = click_fn
        self._on_click_visual = on_click_visual
        self._on_highlight_visual = on_highlight_visual
        self._safety_gate = safety_gate if safety_gate is not None else SafetyGate()
        self._spec = CommandSpec(
            name="click_ui_element",
            description=(
                "Locate and click a visible button, chat, group, menu item, tab, or input box "
                "by its exact accessibility label using Windows UI Automation (much more accurate "
                "than guessing coordinates)."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "name": "Exact or partial label of the UI element to click (e.g. 'Friend Circle', 'Select messages').",
                "window": "Optional window title filter (e.g. 'WhatsApp', 'Brave').",
                "control_type": "Optional control type filter (e.g. 'button', 'listitem', 'menuitem', 'edit').",
                "button": "'left' (default) or 'right'.",
                "double_click": "Boolean; true to double-click, false (default) for single click.",
                "confirmed": "Boolean; required true ONLY after verbal confirmation for sensitive actions (delete, buy, send, sign out, etc.).",
            },
            examples=["click Friend Circle in WhatsApp", "click Select messages"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return []

    def execute(self, args: dict[str, Any]) -> CommandResult:
        if not self._guard.enabled:
            return CommandResult(
                success=False,
                spoken_response="Screen clicks and typing are currently disabled in the tray menu, sir.",
            )
        name = str(args.get("name") or "").strip()
        if not name:
            return CommandResult(
                success=False,
                spoken_response="Which button or item would you like me to click, sir?",
            )
        if is_sensitive_target(name) and args.get("confirmed") is not True:
            prompt = f"Shall I click {name}, sir?"
            return CommandResult(
                success=False,
                spoken_response=prompt,
                data={
                    "needs_confirmation": True,
                    "prompt": prompt,
                    "instruction": "Ask the user for verbal confirmation first, then re-call click_ui_element with confirmed=true only if they say yes.",
                },
            )
        window = str(args.get("window") or "").strip()
        control_type = str(args.get("control_type") or "").strip()
        button = str(args.get("button") or "left").strip().lower()
        double_click = bool(args.get("double_click", False))

        try:
            use_fast = not control_type
            try:
                matches = self._locator.find_elements(
                    query=name,
                    window=window,
                    control_type=control_type,
                    max_results=1 if use_fast else 5,
                    fast_first=use_fast,
                )
            except TypeError:
                matches = self._locator.find_elements(
                    query=name,
                    window=window,
                    control_type=control_type,
                    max_results=5,
                )
        except Exception as exc:
            logger.warning("click_ui_element lookup failed for %r: %s", name, exc)
            return CommandResult(
                success=False,
                spoken_response=f"I couldn't search the screen for {name}, sir.",
            )

        if not matches:
            return CommandResult(
                success=False,
                spoken_response=f"I couldn't find '{name}' in the active window controls, sir.",
                data={
                    "matches": [],
                    "hint": (
                        "Element not found via Windows UI tree. Try scrolling, searching with Ctrl+F, "
                        "or using look_at_screen + click_screen with the coordinate grid."
                    ),
                },
            )

        best = matches[0]
        if is_sensitive_target(best.name) and args.get("confirmed") is not True:
            prompt = f"Shall I click {best.name}, sir?"
            return CommandResult(
                success=False,
                spoken_response=prompt,
                data={
                    "needs_confirmation": True,
                    "prompt": prompt,
                    "instruction": "Ask the user for verbal confirmation first, then re-call click_ui_element with confirmed=true only if they say yes.",
                },
            )

        if self._guard.guide_mode:
            half_w = max(18.0, float(best.width) / 2.0)
            half_h = max(18.0, float(best.height) / 2.0)
            if self._on_highlight_visual is not None:
                emit_highlight_visual(
                    self._on_highlight_visual,
                    max(0.0, best.x - half_w),
                    max(0.0, best.y - half_h),
                    min(1000.0, best.x + half_w),
                    min(1000.0, best.y + half_h),
                    shape="arrow",
                    label=best.name,
                )
            elif self._on_click_visual is not None:
                emit_click_visual(self._on_click_visual, best.x, best.y, best.name)
            return CommandResult(
                success=True,
                spoken_response=f"Guide mode: highlighted {best.name} without clicking, sir.",
                data={
                    "guide_mode": True,
                    "x": best.x,
                    "y": best.y,
                    "matched_name": best.name,
                    "control_type": best.control_type,
                    "window": best.window_title,
                    "button": button,
                    "other_matches": [m.name for m in matches[1:4]],
                },
            )
        verdict = self._safety_gate.check_click(
            best.name, confirmed=(args.get("confirmed") is True)
        )
        if verdict.outcome == "block":
            return CommandResult(
                success=False,
                spoken_response=f"Blocked for safety: {verdict.reason}, sir.",
                data={
                    "blocked_by_safety_gate": True,
                    "reason": verdict.reason,
                    "category": verdict.category,
                },
            )
        if verdict.outcome == "confirm":
            prompt = f"Shall I proceed with {verdict.reason}, sir?"
            return CommandResult(
                success=False,
                spoken_response=prompt,
                data={
                    "needs_confirmation": True,
                    "prompt": prompt,
                    "category": verdict.category,
                    "instruction": "Ask the user for verbal confirmation first, then re-call click_ui_element with confirmed=true only if they say yes.",
                },
            )
        if self._guard.dry_run:
            half_w = max(16.0, float(best.width) / 2.0)
            half_h = max(16.0, float(best.height) / 2.0)
            if self._on_highlight_visual is not None:
                self._on_highlight_visual(
                    max(0.0, best.x - half_w),
                    max(0.0, best.y - half_h),
                    min(1000.0, best.x + half_w),
                    min(1000.0, best.y + half_h),
                )
            elif self._on_click_visual is not None:
                emit_click_visual(self._on_click_visual, best.x, best.y, best.name)
            return CommandResult(
                success=True,
                spoken_response=f"Dry-run preview: would click {best.name}, sir.",
                data={
                    "dry_run": True,
                    "x": best.x,
                    "y": best.y,
                    "matched_name": best.name,
                    "control_type": best.control_type,
                    "window": best.window_title,
                    "button": button,
                    "other_matches": [m.name for m in matches[1:4]],
                },
            )

        try:
            self._guard.record_bot_cursor(best.x, best.y)
            emit_click_visual(self._on_click_visual, best.x, best.y, best.name)
            invoke_click_fn(self._click_fn, self._guard, best.x, best.y, button, double_click)
        except Exception as exc:
            logger.warning("click_ui_element click failed at (%d, %d): %s", best.x, best.y, exc)
            return CommandResult(
                success=False,
                spoken_response=f"I found {best.name}, but couldn't click it, sir.",
            )
        return CommandResult(
            success=True,
            spoken_response=f"Clicked {best.name}, sir.",
            data={
                "x": best.x,
                "y": best.y,
                "matched_name": best.name,
                "control_type": best.control_type,
                "window": best.window_title,
                "button": button,
                "other_matches": [m.name for m in matches[1:4]],
            },
        )


_CLICK_MARK_RE = re.compile(
    r"^click\s+(?:mark\s+|badge\s+|number\s+|#)?(\d{1,3})$",
    re.IGNORECASE,
)


class ClickMarkPlugin(CommandPlugin):
    """Clicks a numbered Set-of-Mark target badge ([1], [2], [3]...) shown on the latest screenshot."""

    def __init__(
        self,
        guard: UIAutomationGuard,
        mark_registry: MarkRegistry,
        click_fn: Callable[[float, float, str, bool], None] = win32_click,
        on_click_visual: Callable[..., None] | None = None,
        on_highlight_visual: Callable[[float, float, float, float], None] | None = None,
        ocr_engine: Any = None,
        browser_cdp: Any = None,
        locator: Any = None,
        safety_gate: SafetyGate | None = None,
    ) -> None:
        self._guard = guard
        self._marks = mark_registry
        self._click_fn = click_fn
        self._on_click_visual = on_click_visual
        self._on_highlight_visual = on_highlight_visual
        self._ocr = ocr_engine
        self._browser_cdp = browser_cdp
        self._locator = locator
        self._safety_gate = safety_gate if safety_gate is not None else SafetyGate()
        self._spec = CommandSpec(
            name="click_mark",
            description=(
                "Click a numbered Set-of-Mark target badge ([1], [2], [3]...) shown on the latest screenshot. "
                "ALWAYS prefer click_mark over guessing click_screen coordinates whenever the target has a numbered badge!"
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "mark_id": "Integer badge number (e.g. 12) shown on the screenshot's Set-of-Mark box.",
                "expected_name": (
                    "Short label of the UI element you expect this badge to be (e.g. 'SWIPE', 'Create Invoice'). "
                    "Always pass this — if the badge number was misread, Jarvis automatically corrects to the "
                    "matching badge/DOM/OCR target instead of misclicking!"
                ),
                "button": "'left' (default) or 'right'.",
                "double_click": "Boolean; true to double-click (e.g. folders in File Explorer), false (default).",
                "confirmed": "Boolean; required true ONLY after verbal confirmation for sensitive targets (delete, buy, send, sign out, etc.).",
            },
            examples=["click mark 7", "double click mark 12"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_CLICK_MARK_RE,
                extractor=lambda m: {"mark_id": int(m.group(1))},
            )
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        if not self._guard.enabled:
            return CommandResult(
                success=False,
                spoken_response="Screen clicks and typing are currently disabled in the tray menu, sir.",
            )
        try:
            mark_id = int(args["mark_id"])
        except (KeyError, TypeError, ValueError):
            return CommandResult(
                success=False,
                spoken_response="Please provide a valid integer mark_id from the screenshot badges, sir.",
            )
        mark = self._marks.get(mark_id)
        expected = str(args.get("expected_name") or "").strip()
        button = str(args.get("button") or "left").strip().lower()
        double_click = bool(args.get("double_click", False))
        confirmed = args.get("confirmed") is True
        auto_corrected = False

        if expected and (mark is None or not _name_matches_expected(mark.name, expected)):
            orig_name = mark.name if mark is not None else "missing"
            corrected = self._marks.find_best_by_name(expected)
            if corrected is not None:
                logger.info(
                    "click_mark self-corrected [%d] %r -> [%d] %r for expected_name=%r",
                    mark_id,
                    orig_name,
                    corrected.id,
                    corrected.name,
                    expected,
                )
                mark = corrected
                auto_corrected = True
            else:
                if self._browser_cdp is not None and self._browser_cdp.is_connected():
                    if is_sensitive_target(expected) and not confirmed:
                        prompt = f"Shall I click '{expected}', sir?"
                        return CommandResult(
                            success=False,
                            spoken_response=prompt,
                            data={
                                "needs_confirmation": True,
                                "prompt": prompt,
                                "instruction": "Ask the user for verbal confirmation first, then re-call click_mark with confirmed=true.",
                            },
                        )
                    if self._guard.dry_run:
                        return CommandResult(
                            success=True,
                            spoken_response=f"Dry-run preview: would click '{expected}' via CDP, sir.",
                            data={"dry_run": True, "auto_corrected": True, "via": "cdp", "name": expected},
                        )
                    out = self._browser_cdp.click_element(expected, allow_sensitive=confirmed)
                    if out.get("needs_confirmation"):
                        matched_label = str(out.get("text") or expected)
                        prompt = f"Shall I click '{matched_label}', sir?"
                        return CommandResult(
                            success=False,
                            spoken_response=prompt,
                            data={
                                "needs_confirmation": True,
                                "prompt": prompt,
                                "instruction": "Ask the user for verbal confirmation first, then re-call click_mark with confirmed=true.",
                            },
                        )
                    if out.get("clicked"):
                        cx = float(out.get("x", 0))
                        cy = float(out.get("y", 0))
                        if "x" in out and "y" in out:
                            emit_click_visual(self._on_click_visual, cx, cy, str(out.get("text") or expected))
                        return CommandResult(
                            success=True,
                            spoken_response=f"Clicked {out.get('text', expected)}, sir.",
                            data={"auto_corrected": True, "via": "cdp", **out},
                        )
                if self._ocr is not None:
                    from jarvis.vision.ocr import find_text_matches

                    try:
                        ocr_res = self._ocr.recognize_screen()
                        matches = find_text_matches(ocr_res, expected, max_results=3)
                    except Exception:
                        matches = []
                    if matches:
                        top = matches[0]
                        if (is_sensitive_target(top.text) or is_sensitive_target(expected)) and not confirmed:
                            prompt = f"Shall I click '{top.text}', sir?"
                            return CommandResult(
                                success=False,
                                spoken_response=prompt,
                                data={
                                    "needs_confirmation": True,
                                    "prompt": prompt,
                                    "instruction": "Ask the user for verbal confirmation first, then re-call click_mark with confirmed=true.",
                                },
                            )
                        if self._guard.dry_run:
                            emit_click_visual(self._on_click_visual, top.x, top.y, top.text)
                            return CommandResult(
                                success=True,
                                spoken_response=f"Dry-run preview: would click '{top.text}', sir.",
                                data={"dry_run": True, "auto_corrected": True, "via": "ocr", "x": top.x, "y": top.y, "name": top.text},
                            )
                        try:
                            self._guard.record_bot_cursor(top.x, top.y)
                            emit_click_visual(self._on_click_visual, top.x, top.y, top.text)
                            invoke_click_fn(self._click_fn, self._guard, top.x, top.y, button, double_click)
                        except Exception as exc:
                            logger.warning("click_mark OCR auto-correct click failed: %s", exc)
                            return CommandResult(success=False, spoken_response=f"I found '{top.text}', but couldn't click it, sir.")
                        logger.info("click_mark OCR auto-corrected [%d] %r -> %r at (%d, %d)", mark_id, orig_name, top.text, top.x, top.y)
                        return CommandResult(
                            success=True,
                            spoken_response=f"Clicked '{top.text}', sir.",
                            data={"auto_corrected": True, "via": "ocr", "x": top.x, "y": top.y, "name": top.text},
                        )
                visible = [m["name"] for m in self._marks.compact_legend(limit=12)]
                hint = (
                    "Did not click wrong badge. Retry with a visible label or OCR text."
                    if self._ocr is not None
                    else "Did not click wrong badge. Call look_at_screen or read_screen_text."
                )
                return CommandResult(
                    success=False,
                    spoken_response=f"Badge {mark_id} is '{orig_name}', not '{expected}'. Did not click the wrong item, sir.",
                    data={"hint": hint, "visible_marks": visible},
                )

        if mark is None:
            return CommandResult(
                success=False,
                spoken_response=f"Target badge {mark_id} isn't on the latest snapshot, sir.",
                data={"hint": "Call look_at_screen first to refresh numbered targets."},
            )
        if (is_sensitive_target(mark.name) or (expected and is_sensitive_target(expected))) and not confirmed:
            prompt = f"Shall I click [{mark.id}] {mark.name}, sir?"
            return CommandResult(
                success=False,
                spoken_response=prompt,
                data={
                    "needs_confirmation": True,
                    "prompt": prompt,
                    "instruction": "Ask the user for verbal confirmation first, then re-call click_mark with confirmed=true only if they say yes.",
                },
            )
        if self._guard.guide_mode:
            if self._on_highlight_visual is not None:
                emit_highlight_visual(
                    self._on_highlight_visual,
                    mark.left,
                    mark.top,
                    mark.right,
                    mark.bottom,
                    shape="circle",
                    label=mark.name,
                )
            elif self._on_click_visual is not None:
                emit_click_visual(self._on_click_visual, mark.x, mark.y, mark.name)
            return CommandResult(
                success=True,
                spoken_response=f"Guide mode: highlighted {mark.name} without clicking, sir.",
                data={
                    "guide_mode": True,
                    "mark_id": mark.id,
                    "x": mark.x,
                    "y": mark.y,
                    "name": mark.name,
                    "control_type": mark.control_type,
                    "window": mark.window_title,
                    "button": button,
                    "auto_corrected": auto_corrected,
                },
            )
        verdict = self._safety_gate.check_click(mark.name, confirmed=confirmed)
        if verdict.outcome == "block":
            return CommandResult(
                success=False,
                spoken_response=f"Blocked for safety: {verdict.reason}, sir.",
                data={
                    "blocked_by_safety_gate": True,
                    "reason": verdict.reason,
                    "category": verdict.category,
                },
            )
        if verdict.outcome == "confirm":
            prompt = f"Shall I proceed with {verdict.reason}, sir?"
            return CommandResult(
                success=False,
                spoken_response=prompt,
                data={
                    "needs_confirmation": True,
                    "prompt": prompt,
                    "category": verdict.category,
                    "instruction": "Ask the user for verbal confirmation first, then re-call click_mark with confirmed=true only if they say yes.",
                },
            )
        if self._guard.dry_run:
            if self._on_highlight_visual is not None:
                self._on_highlight_visual(mark.left, mark.top, mark.right, mark.bottom)
            else:
                emit_click_visual(self._on_click_visual, mark.x, mark.y, mark.name)
            return CommandResult(
                success=True,
                spoken_response=f"Dry-run preview: would click {mark.name}, sir.",
                data={
                    "dry_run": True,
                    "mark_id": mark.id,
                    "x": mark.x,
                    "y": mark.y,
                    "name": mark.name,
                    "control_type": mark.control_type,
                    "window": mark.window_title,
                    "button": button,
                    "auto_corrected": auto_corrected,
                },
            )
        if self._locator is not None:
            from jarvis.vision.outcome import verify_mark_target

            verified, reason = verify_mark_target(self._locator, mark)
            if not verified:
                logger.info("click_mark stale target guard rejected [%d] %r: %s", mark.id, mark.name, reason)
                return CommandResult(
                    success=False,
                    spoken_response=f"Stopped before clicking stale badge {mark.id}: {reason}, sir.",
                    data={
                        "stale_target": True,
                        "reason": reason,
                        "hint": "Call look_at_screen to refresh numbered badges before retrying.",
                    },
                )
        try:
            self._guard.record_bot_cursor(mark.x, mark.y)
            emit_click_visual(self._on_click_visual, mark.x, mark.y, mark.name)
            invoke_click_fn(self._click_fn, self._guard, mark.x, mark.y, button, double_click)
        except Exception as exc:
            logger.warning("click_mark(%d) failed at (%d, %d): %s", mark.id, mark.x, mark.y, exc)
            return CommandResult(
                success=False,
                spoken_response=f"I couldn't click {mark.name}, sir.",
            )
        logger.info(
            "click_mark clicked [%d] %r at (%d, %d)%s",
            mark.id,
            mark.name,
            mark.x,
            mark.y,
            " (auto-corrected)" if auto_corrected else "",
        )
        return CommandResult(
            success=True,
            spoken_response=f"Clicked {mark.name}, sir.",
            data={
                "mark_id": mark.id,
                "x": mark.x,
                "y": mark.y,
                "name": mark.name,
                "control_type": mark.control_type,
                "window": mark.window_title,
                "button": button,
                "auto_corrected": auto_corrected,
            },
        )


_BATCH_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "click_mark",
        "click_ui_element",
        "click_screen",
        "type_text",
        "press_key",
        "scroll_screen",
        "highlight_screen",
        "wait_ms",
        "look_at_screen",
    }
)
_MAX_BATCH_STEPS = 12
_MAX_WAIT_STEP_MS = 1500
_BATCH_CLICK_TOOLS: frozenset[str] = frozenset(
    {"click_mark", "click_ui_element", "click_screen"}
)


class HighlightScreenPlugin(CommandPlugin):
    """Highlights a UI element or region with glowing corner brackets without clicking."""

    def __init__(
        self,
        mark_registry: MarkRegistry | None = None,
        locator: UIElementLocator | None = None,
        on_highlight_visual: Callable[[float, float, float, float], None] | None = None,
        on_clear_visual: Callable[[], None] | None = None,
    ) -> None:
        self._marks = mark_registry
        self._locator = locator
        self._on_highlight_visual = on_highlight_visual
        self._on_clear_visual = on_clear_visual
        self._spec = CommandSpec(
            name="highlight_screen",
            description=(
                "Show the user where an option, button, chat, or area is by drawing a glowing "
                "click-through spotlight box, circle, arrow, or platter on screen WITHOUT clicking it ('Guide / Show Me' mode)."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "Optional 'clear' to clear existing screen annotations.",
                "mark_id": "Optional integer Set-of-Mark badge number from the latest screenshot.",
                "name": "Optional visible UI element label to locate via Windows UI Automation.",
                "window": "Optional window title filter when searching by name.",
                "x": "Optional fallback horizontal coordinate 0-1000.",
                "y": "Optional fallback vertical coordinate 0-1000.",
                "shape": "'box' (default), 'circle', 'arrow', or 'platter' to draw on screen.",
                "label": "Optional short callout caption to display on the highlight.",
            },
            examples=["show me where Export is", "circle the Settings button", "clear annotations"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_CLEAR_ANNOTATIONS_RE,
                extractor=lambda _m: {"action": "clear"},
            ),
            CommandPattern(
                regex=_GUIDE_HIGHLIGHT_RE,
                extractor=lambda m: {
                    "name": m.group(1).strip(),
                    "shape": "circle" if m.group(0).strip().lower().startswith("circle") else "arrow",
                },
            ),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        if str(args.get("action") or "").strip().lower() == "clear":
            if self._on_clear_visual is not None:
                self._on_clear_visual()
            return CommandResult(
                success=True,
                spoken_response="Cleared all screen annotations, sir.",
                data={"cleared": True},
            )
        left: float | None = None
        top: float | None = None
        right: float | None = None
        bottom: float | None = None
        label = ""
        source = ""

        # 1. Resolve from Set-of-Mark badge ID first.
        raw_mark_id = args.get("mark_id")
        if raw_mark_id not in (None, "") and self._marks is not None:
            try:
                mark_id = int(raw_mark_id)
                mark = self._marks.get(mark_id)
            except (TypeError, ValueError):
                mark = None
            if mark is not None:
                left = float(mark.left)
                top = float(mark.top)
                right = float(mark.right)
                bottom = float(mark.bottom)
                label = mark.name
                source = "mark"

        # 2. Resolve via Windows UI Automation lookup.
        name = str(args.get("name") or "").strip()
        window = str(args.get("window") or "").strip()
        if left is None and name and self._locator is not None:
            try:
                try:
                    matches = self._locator.find_elements(
                        query=name,
                        window=window,
                        max_results=1,
                        fast_first=True,
                    )
                except TypeError:
                    matches = self._locator.find_elements(
                        query=name,
                        window=window,
                        max_results=1,
                    )
            except Exception as exc:
                logger.debug("highlight_screen UIA lookup failed for %r: %s", name, exc)
                matches = []
            if matches:
                best = matches[0]
                half_w = max(16.0, float(best.width) / 2.0)
                half_h = max(16.0, float(best.height) / 2.0)
                left = max(0.0, best.x - half_w)
                top = max(0.0, best.y - half_h)
                right = min(1000.0, best.x + half_w)
                bottom = min(1000.0, best.y + half_h)
                label = best.name
                source = "uia"

        # 3. Fallback to normalized (x, y) point box.
        if left is None and args.get("x") not in (None, "") and args.get("y") not in (None, ""):
            try:
                x = max(0.0, min(1000.0, float(args["x"])))
                y = max(0.0, min(1000.0, float(args["y"])))
            except (TypeError, ValueError):
                return CommandResult(
                    success=False,
                    spoken_response="Please provide valid coordinates or a target name to highlight, sir.",
                )
            left = max(0.0, x - 25.0)
            top = max(0.0, y - 25.0)
            right = min(1000.0, x + 25.0)
            bottom = min(1000.0, y + 25.0)
            label = name or f"({round(x)}, {round(y)})"
            source = "coordinates"

        if left is None or top is None or right is None or bottom is None:
            missing = name or (f"mark {raw_mark_id}" if raw_mark_id not in (None, "") else "that target")
            return CommandResult(
                success=False,
                spoken_response=f"I couldn't locate {missing} on screen to highlight, sir.",
            )

        shape = str(args.get("shape") or "box").strip().lower()
        if shape not in ("box", "circle", "arrow", "platter"):
            shape = "box"
        callout_label = str(args.get("label") or "").strip()
        if self._on_highlight_visual is not None:
            emit_highlight_visual(
                self._on_highlight_visual,
                left,
                top,
                right,
                bottom,
                shape=shape,
                label=callout_label,
            )

        return CommandResult(
            success=True,
            spoken_response=f"Highlighted {label}, sir.",
            data={
                "left": left,
                "top": top,
                "right": right,
                "bottom": bottom,
                "label": callout_label or label,
                "shape": shape,
                "source": source,
            },
        )


class RunUIStepsPlugin(CommandPlugin):
    """Executes a short validated batch of up to 12 UI actions with instant abort checks."""

    def __init__(
        self,
        guard: UIAutomationGuard,
        registry_getter: Callable[[], Any],
        takeover_monitor: Any = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        enforce_look_guard: bool = False,
    ) -> None:
        self._guard = guard
        self._registry_getter = registry_getter
        self._takeover_monitor = takeover_monitor
        self._sleep = sleep_fn
        self._enforce_look_guard = bool(enforce_look_guard)
        self._spec = CommandSpec(
            name="run_ui_steps",
            description=(
                "Execute a fast, validated batch of up to 12 UI steps in one round-trip "
                "(allowed tools: click_mark, click_ui_element, click_screen, type_text, "
                "press_key, scroll_screen, highlight_screen, wait_ms, look_at_screen). Automatically aborts "
                "if the user moves the mouse or double-presses Escape."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "steps_json": (
                    "JSON array string of up to 12 step objects, each like "
                    '{"tool": "click_mark", "args": {"mark_id": 4}} or {"tool": "wait_ms", "args": {"ms": 200}}.'
                ),
                "confirmed": "Boolean; passed through to steps requiring verbal confirmation only after the user says yes.",
            },
            examples=['run_ui_steps [{"tool": "click_mark", "args": {"mark_id": 2}}, {"tool": "type_text", "args": {"text": "hello"}}]'],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return []

    def _sleep_abortable(self, ms: int) -> bool:
        """Sleep in 25ms chunks; returns False immediately if human takeover aborts."""
        remaining = max(0, min(_MAX_WAIT_STEP_MS, int(ms)))
        while remaining > 0:
            if self._guard.aborted:
                return False
            chunk = min(25, remaining)
            self._sleep(chunk / 1000.0)
            remaining -= chunk
        return not self._guard.aborted

    def execute(self, args: dict[str, Any]) -> CommandResult:
        if not self._guard.enabled:
            return CommandResult(
                success=False,
                spoken_response="Screen clicks and typing are currently disabled in the tray menu, sir.",
            )

        raw_steps = args.get("steps_json")
        if isinstance(raw_steps, list):
            steps = raw_steps
        elif isinstance(raw_steps, str) and raw_steps.strip():
            try:
                steps = json.loads(raw_steps)
            except json.JSONDecodeError as exc:
                return CommandResult(
                    success=False,
                    spoken_response=f"Invalid steps_json format, sir: {exc.msg}.",
                )
        else:
            return CommandResult(
                success=False,
                spoken_response="Please provide a JSON list of UI steps to run, sir.",
            )

        if not isinstance(steps, list) or not steps:
            return CommandResult(
                success=False,
                spoken_response="steps_json must be a non-empty JSON list of steps, sir.",
            )
        if len(steps) > _MAX_BATCH_STEPS:
            return CommandResult(
                success=False,
                spoken_response=f"I can run at most {_MAX_BATCH_STEPS} UI steps in one batch, sir.",
            )

        # Pre-validate step schema before executing anything.
        normalized: list[tuple[str, dict[str, Any]]] = []
        for idx, item in enumerate(steps):
            if not isinstance(item, dict):
                return CommandResult(
                    success=False,
                    spoken_response=f"Step {idx + 1} must be an object with 'tool' and 'args', sir.",
                )
            tool_name = str(item.get("tool") or "").strip()
            if tool_name not in _BATCH_ALLOWED_TOOLS:
                return CommandResult(
                    success=False,
                    spoken_response=f"Tool '{tool_name}' is not allowed inside run_ui_steps, sir.",
                )
            step_args = item.get("args")
            if step_args is None:
                step_args = {}
            if not isinstance(step_args, dict):
                return CommandResult(
                    success=False,
                    spoken_response=f"Step {idx + 1} args must be an object, sir.",
                )
            normalized.append((tool_name, dict(step_args)))

        look_guard_note = ""
        if self._enforce_look_guard:
            from jarvis.vision.action_guard import up_to_next_look

            trimmed_dicts, look_guard_note = up_to_next_look(
                [{"tool": t, "args": a} for t, a in normalized]
            )
            normalized = [(str(d["tool"]), dict(d.get("args") or {})) for d in trimmed_dicts]

        registry = self._registry_getter()
        top_confirmed = args.get("confirmed") is True
        self._guard.clear_takeover()
        scope = (
            self._takeover_monitor.activity_scope()
            if self._takeover_monitor is not None
            else nullcontext()
        )

        completed_steps: list[dict[str, Any]] = []
        last_click: tuple[float, float] | None = None
        prev_tool = ""

        with scope:
            for idx, (tool_name, step_args) in enumerate(normalized):
                if (
                    idx > 0
                    and tool_name not in ("wait_ms", "look_at_screen")
                    and (prev_tool == "press_key" or prev_tool in _BATCH_CLICK_TOOLS)
                ):
                    if not self._sleep_abortable(45):
                        reason = self._guard.abort_reason or "user takeover"
                        data = {
                            "aborted": True,
                            "abort_reason": reason,
                            "completed_steps": completed_steps,
                            "stopped_at_step": idx,
                        }
                        if last_click is not None:
                            data["x"], data["y"] = last_click
                        return CommandResult(
                            success=False,
                            spoken_response=f"Stopped UI batch — you took control ({reason}), sir.",
                            data=data,
                        )
                if self._guard.aborted:
                    reason = self._guard.abort_reason or "user takeover"
                    data: dict[str, Any] = {
                        "aborted": True,
                        "abort_reason": reason,
                        "completed_steps": completed_steps,
                        "stopped_at_step": idx,
                    }
                    if last_click is not None:
                        data["x"], data["y"] = last_click
                    return CommandResult(
                        success=False,
                        spoken_response=f"Stopped UI batch — you took control ({reason}), sir.",
                        data=data,
                    )

                if tool_name == "wait_ms":
                    try:
                        ms = int(step_args.get("ms", 150))
                    except (TypeError, ValueError):
                        ms = 150
                    clamped_ms = max(0, min(_MAX_WAIT_STEP_MS, ms))
                    ok = self._sleep_abortable(clamped_ms)
                    if not ok:
                        reason = self._guard.abort_reason or "user takeover"
                        data = {
                            "aborted": True,
                            "abort_reason": reason,
                            "completed_steps": completed_steps,
                            "stopped_at_step": idx,
                        }
                        if last_click is not None:
                            data["x"], data["y"] = last_click
                        return CommandResult(
                            success=False,
                            spoken_response=f"Stopped UI batch — you took control ({reason}), sir.",
                            data=data,
                        )
                    completed_steps.append({"step": idx, "tool": "wait_ms", "ms": clamped_ms})
                    prev_tool = "wait_ms"
                    continue

                if tool_name == "look_at_screen":
                    completed_steps.append(
                        {"step": idx, "tool": "look_at_screen", "deferred_to_post_action": True}
                    )
                    prev_tool = "look_at_screen"
                    continue

                plugin = registry.get(tool_name) if registry is not None else None
                if plugin is None:
                    data = {
                        "completed_steps": completed_steps,
                        "stopped_at_step": idx,
                        "failed_tool": tool_name,
                    }
                    if last_click is not None:
                        data["x"], data["y"] = last_click
                    return CommandResult(
                        success=False,
                        spoken_response=f"Step {idx + 1} failed: tool {tool_name} is unavailable, sir.",
                        data=data,
                    )

                if top_confirmed and "confirmed" not in step_args:
                    step_args["confirmed"] = True

                res = plugin.execute(step_args)
                if not res.success and res.data and res.data.get("needs_confirmation"):
                    prompt = str(res.data.get("prompt") or res.spoken_response)
                    data = {
                        "needs_confirmation": True,
                        "prompt": prompt,
                        "instruction": str(
                            res.data.get("instruction")
                            or "Ask the user for verbal confirmation first, then re-call run_ui_steps with confirmed=true."
                        ),
                        "completed_steps": completed_steps,
                        "stopped_at_step": idx,
                        "pending_tool": tool_name,
                    }
                    if last_click is not None:
                        data["x"], data["y"] = last_click
                    return CommandResult(
                        success=False,
                        spoken_response=prompt,
                        data=data,
                    )

                if not res.success:
                    data = {
                        "completed_steps": completed_steps,
                        "stopped_at_step": idx,
                        "failed_tool": tool_name,
                    }
                    if last_click is not None:
                        data["x"], data["y"] = last_click
                    return CommandResult(
                        success=False,
                        spoken_response=res.spoken_response,
                        data=data,
                    )

                entry: dict[str, Any] = {"step": idx, "tool": tool_name}
                if tool_name in _BATCH_CLICK_TOOLS and isinstance(res.data, dict):
                    try:
                        last_click = (float(res.data["x"]), float(res.data["y"]))
                        entry["x"], entry["y"] = last_click
                    except (KeyError, TypeError, ValueError):
                        pass
                if isinstance(res.data, dict) and res.data.get("dry_run"):
                    entry["dry_run"] = True
                completed_steps.append(entry)
                prev_tool = tool_name

        out_data: dict[str, Any] = {
            "completed_steps": completed_steps,
            "count": len(completed_steps),
        }
        if self._guard.dry_run:
            out_data["dry_run"] = True
        if look_guard_note:
            out_data["look_guard_note"] = look_guard_note
        if last_click is not None:
            out_data["x"], out_data["y"] = last_click
        prefix = "Dry-run preview: " if self._guard.dry_run else ""
        return CommandResult(
            success=True,
            spoken_response=f"{prefix}Done, ran {len(completed_steps)} UI steps, sir.",
            data=out_data,
        )
