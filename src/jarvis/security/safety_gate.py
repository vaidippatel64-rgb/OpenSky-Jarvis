"""Deterministic host-enforced SafetyGate, Luhn card detection, and DisplayFrameFence."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import logging
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass

import psutil

logger = logging.getLogger(__name__)

FORBIDDEN_TARGET_PROCESSES: frozenset[str] = frozenset(
    {
        "1password.exe",
        "1password",
        "bitwarden.exe",
        "bitwarden",
        "keepassxc.exe",
        "keepassxc",
        "keepass.exe",
        "keepass",
        "dashlane.exe",
        "dashlane",
        "nordpass.exe",
        "nordpass",
        "protonpass.exe",
        "protonpass",
        "credentialuibroker.exe",
        "consent.exe",
        "lsass.exe",
    }
)

DESTRUCTIVE_TEXT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\b", re.I), "destructive shell deletion (rm -rf)"),
    (re.compile(r"\b(?:del|erase)\s+/[a-z]*[fsq]", re.I), "destructive Windows file deletion"),
    (re.compile(r"\bRemove-Item\b.*-Recurse", re.I), "recursive PowerShell deletion"),
    (re.compile(r"\bformat\s+[a-zA-Z]:", re.I), "disk format command"),
    (re.compile(r"\bmkfs(?:\.[a-z0-9]+)?\b", re.I), "filesystem format command"),
    (re.compile(r"\bdd\s+if=.*\bof=/dev/", re.I), "raw block device write"),
    (re.compile(r"\bDROP\s+(?:TABLE|DATABASE|SCHEMA)\b", re.I), "destructive SQL DROP statement"),
    (re.compile(r"\bsudo\s+", re.I), "privilege escalation (sudo)"),
    (re.compile(r"\bcurl\b.*\|\s*(?:ba)?sh\b", re.I), "remote shell script execution"),
    (re.compile(r"\b(?:Invoke-Expression|iex)\b", re.I), "dynamic PowerShell code execution"),
)

SENSITIVE_WINDOW_KEYWORDS: tuple[str, ...] = (
    "checkout",
    "payment",
    "billing",
    "wire transfer",
    "confirm purchase",
    "place order",
    "delete permanently",
    "empty trash",
    "recycle bin",
)

CONFIRM_HOTKEYS: frozenset[str] = frozenset({"alt+f4", "win+r", "shift+del", "ctrl+shift+del"})
BLOCKED_HOTKEYS: frozenset[str] = frozenset({"ctrl+alt+del"})

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def _normalize_combo(keys: str) -> str:
    parts = [p.strip().lower() for p in (keys or "").split("+") if p.strip()]
    out: list[str] = []
    for part in parts:
        if part == "control":
            out.append("ctrl")
        elif part == "meta":
            out.append("win")
        elif part == "delete":
            out.append("del")
        elif part == "return":
            out.append("enter")
        elif part == "escape":
            out.append("esc")
        else:
            out.append(part)
    return "+".join(out)


def contains_luhn_card_number(text: str) -> bool:
    """Return True if text contains a 13..19 digit sequence passing the Luhn checksum."""
    if not text:
        return False
    for match in re.finditer(r"(?:\d[ -]?){13,19}", text):
        digits = [int(ch) for ch in match.group(0) if ch.isdigit()]
        if not (13 <= len(digits) <= 19):
            continue
        if len(set(digits)) == 1:
            continue
        total = 0
        parity = len(digits) % 2
        for idx, d in enumerate(digits):
            if idx % 2 == parity:
                d *= 2
                if d > 9:
                    d -= 9
            total += d
        if total % 10 == 0:
            return True
    return False


@dataclass(frozen=True)
class WindowIdentity:
    """Immutable snapshot identifying a foreground window, process start time, and display bounds."""

    hwnd: int = 0
    pid: int = 0
    process_name: str = ""
    title: str = ""
    start_time_ticks: int = 0
    monitor_bounds: tuple[int, int, int, int] = (0, 0, 0, 0)


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


def _get_process_start_ticks(pid: int) -> int:
    if sys.platform != "win32" or pid <= 0:
        return 0
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return 0
        try:
            creation = _FILETIME()
            exit_t = _FILETIME()
            kernel_t = _FILETIME()
            user_t = _FILETIME()
            ok = kernel32.GetProcessTimes(
                handle,
                ctypes.byref(creation),
                ctypes.byref(exit_t),
                ctypes.byref(kernel_t),
                ctypes.byref(user_t),
            )
            if not ok:
                return 0
            return (int(creation.dwHighDateTime) << 32) | int(creation.dwLowDateTime)
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return 0


def capture_foreground_identity() -> WindowIdentity:
    """Capture the active foreground window's identity safely without throwing."""
    if sys.platform != "win32":
        return WindowIdentity()
    try:
        user32 = ctypes.windll.user32
        hwnd = int(user32.GetForegroundWindow() or 0)
        if hwnd == 0:
            return WindowIdentity()
        pid_c = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_c))
        pid = int(pid_c.value)
        length = int(user32.GetWindowTextLengthW(hwnd) or 0)
        title = ""
        if length > 0:
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
        proc_name = ""
        if pid > 0:
            try:
                proc_name = str(psutil.Process(pid).name() or "").strip()
            except Exception:
                proc_name = ""
        start_ticks = _get_process_start_ticks(pid)
        sw = max(0, int(user32.GetSystemMetrics(0)))
        sh = max(0, int(user32.GetSystemMetrics(1)))
        return WindowIdentity(
            hwnd=hwnd,
            pid=pid,
            process_name=proc_name,
            title=title,
            start_time_ticks=start_ticks,
            monitor_bounds=(0, 0, sw, sh),
        )
    except Exception as exc:
        logger.debug("capture_foreground_identity skipped: %s", exc)
        return WindowIdentity()


class DisplayFrameFence:
    """Verifies foreground HWND, PID, process creation time, and monitor bounds haven't shifted."""

    def __init__(
        self,
        identity_fn: Callable[[], WindowIdentity] = capture_foreground_identity,
    ) -> None:
        self._identity_fn = identity_fn

    def snapshot(self) -> WindowIdentity:
        try:
            return self._identity_fn()
        except Exception as exc:
            logger.debug("DisplayFrameFence snapshot failed: %s", exc)
            return WindowIdentity()

    def verify(
        self,
        expected: WindowIdentity | None,
        *,
        current: WindowIdentity | None = None,
    ) -> tuple[bool, str]:
        if expected is None or expected.hwnd == 0:
            return (True, "skipped")
        now = current if current is not None else self.snapshot()
        if now.hwnd == 0:
            return (False, "active window disappeared before action")
        if now.hwnd != expected.hwnd:
            return (False, f"foreground window changed ('{expected.title}' -> '{now.title}')")
        if expected.pid and now.pid and now.pid != expected.pid:
            return (False, f"window process PID changed ({expected.pid} -> {now.pid})")
        if expected.start_time_ticks > 0 and now.start_time_ticks > 0:
            if now.start_time_ticks != expected.start_time_ticks:
                return (False, "window handle was recycled by a different process instance")
        if expected.monitor_bounds != (0, 0, 0, 0) and now.monitor_bounds != (0, 0, 0, 0):
            if now.monitor_bounds != expected.monitor_bounds:
                return (False, "display bounds changed since capture")
        return (True, "verified")


@dataclass(frozen=True)
class SafetyVerdict:
    """Deterministic outcome from host-level SafetyGate checks."""

    outcome: str  # "allow" | "confirm" | "block"
    reason: str = ""
    category: str = ""


class SafetyGate:
    """Host-enforced safety checks (password managers, UAC, Luhn cards, destructive text/hotkeys)."""

    def __init__(
        self,
        enabled: bool = True,
        identity_fn: Callable[[], WindowIdentity] = capture_foreground_identity,
    ) -> None:
        self._enabled = bool(enabled)
        self._identity_fn = identity_fn

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> bool:
        self._enabled = bool(enabled)
        return self._enabled

    def _resolve_identity(self, identity: WindowIdentity | None) -> WindowIdentity:
        if identity is not None:
            return identity
        try:
            return self._identity_fn()
        except Exception:
            return WindowIdentity()

    def check_foreground(self, identity: WindowIdentity | None = None) -> SafetyVerdict:
        if not self._enabled:
            return SafetyVerdict("allow")
        ident = self._resolve_identity(identity)
        proc = (ident.process_name or "").strip().lower()
        if not proc:
            return SafetyVerdict("allow")
        if proc in FORBIDDEN_TARGET_PROCESSES:
            return SafetyVerdict(
                "block",
                reason=f"refused interaction with protected window ({ident.process_name})",
                category="forbidden_process",
            )
        return SafetyVerdict("allow")

    def check_text_input(
        self,
        text: str,
        *,
        confirmed: bool = False,
        identity: WindowIdentity | None = None,
    ) -> SafetyVerdict:
        if not self._enabled:
            return SafetyVerdict("allow")
        fg = self.check_foreground(identity)
        if fg.outcome == "block":
            return fg
        body = text or ""
        if contains_luhn_card_number(body) and not confirmed:
            return SafetyVerdict(
                "confirm",
                reason="text appears to contain a payment card number",
                category="payment_card",
            )
        for pattern, desc in DESTRUCTIVE_TEXT_PATTERNS:
            if pattern.search(body) and not confirmed:
                return SafetyVerdict(
                    "confirm",
                    reason=f"text contains {desc}",
                    category="destructive_text",
                )
        return SafetyVerdict("allow")

    def check_hotkey(
        self,
        combo: str,
        *,
        confirmed: bool = False,
        identity: WindowIdentity | None = None,
    ) -> SafetyVerdict:
        if not self._enabled:
            return SafetyVerdict("allow")
        fg = self.check_foreground(identity)
        if fg.outcome == "block":
            return fg
        norm = _normalize_combo(combo)
        if norm in BLOCKED_HOTKEYS:
            return SafetyVerdict(
                "block",
                reason=f"hotkey '{norm}' is permanently blocked for safety",
                category="blocked_hotkey",
            )
        if norm in CONFIRM_HOTKEYS and not confirmed:
            return SafetyVerdict(
                "confirm",
                reason=f"hotkey '{norm}' requires verbal confirmation",
                category="confirm_hotkey",
            )
        return SafetyVerdict("allow")

    def check_click(
        self,
        target_description: str = "",
        *,
        confirmed: bool = False,
        identity: WindowIdentity | None = None,
    ) -> SafetyVerdict:
        if not self._enabled:
            return SafetyVerdict("allow")
        ident = self._resolve_identity(identity)
        fg = self.check_foreground(ident)
        if fg.outcome == "block":
            return fg
        if not confirmed:
            title_low = (ident.title or "").strip().lower()
            if title_low:
                for kw in SENSITIVE_WINDOW_KEYWORDS:
                    if kw in title_low:
                        target_label = target_description.strip() or "inside this window"
                        return SafetyVerdict(
                            "confirm",
                            reason=f"clicking '{target_label}' in sensitive window ('{kw}')",
                            category="sensitive_window",
                        )
        return SafetyVerdict("allow")
