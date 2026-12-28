"""Native Windows RegisterHotKey integration (zero admin rights required)."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
from collections.abc import Callable

from PySide6.QtCore import QAbstractNativeEventFilter

logger = logging.getLogger(__name__)

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

_MODIFIER_MAP: dict[str, int] = {
    "alt": MOD_ALT,
    "ctrl": MOD_CONTROL,
    "control": MOD_CONTROL,
    "shift": MOD_SHIFT,
    "win": MOD_WIN,
    "meta": MOD_WIN,
    "super": MOD_WIN,
}

_SPECIAL_KEYS: dict[str, int] = {
    "space": 0x20,
    "enter": 0x0D,
    "return": 0x0D,
    "tab": 0x09,
    "escape": 0x1B,
    "esc": 0x1B,
    "backspace": 0x08,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "home": 0x24,
    "end": 0x23,
    "insert": 0x2D,
    "delete": 0x2E,
}


def parse_hotkey(spec: str) -> tuple[int, int]:
    """Parse a combo string like 'Ctrl+Alt+Space' into (win32_mods, vk_code)."""
    parts = [p.strip().lower() for p in spec.split("+") if p.strip()]
    if not parts:
        raise ValueError("Hotkey string cannot be empty")

    mods = 0
    vk: int | None = None
    for part in parts:
        if part in _MODIFIER_MAP:
            mods |= _MODIFIER_MAP[part]
        elif part in _SPECIAL_KEYS:
            if vk is not None:
                raise ValueError(f"Multiple primary keys in hotkey: {spec!r}")
            vk = _SPECIAL_KEYS[part]
        elif len(part) == 1 and part.isalnum():
            if vk is not None:
                raise ValueError(f"Multiple primary keys in hotkey: {spec!r}")
            vk = ord(part.upper())
        elif part.startswith("f") and part[1:].isdigit():
            fn_num = int(part[1:])
            if not (1 <= fn_num <= 24):
                raise ValueError(f"Invalid function key in hotkey: {part!r}")
            if vk is not None:
                raise ValueError(f"Multiple primary keys in hotkey: {spec!r}")
            vk = 0x6F + fn_num
        else:
            raise ValueError(f"Unsupported key token {part!r} in hotkey {spec!r}")

    if vk is None:
        raise ValueError(f"Hotkey {spec!r} must include a non-modifier key")
    if mods == 0:
        raise ValueError(f"Hotkey {spec!r} must include at least one modifier key")
    return mods, vk


class WindowsHotkeyFilter(QAbstractNativeEventFilter):
    """Registers a global Windows hotkey and dispatches WM_HOTKEY inside Qt."""

    def __init__(
        self,
        hotkey_spec: str,
        on_trigger: Callable[[], None],
        hotkey_id: int = 1,
    ) -> None:
        super().__init__()
        self._spec = hotkey_spec
        self._on_trigger = on_trigger
        self._hotkey_id = hotkey_id
        self._registered = False

    def register(self) -> bool:
        try:
            mods, vk = parse_hotkey(self._spec)
            ok = bool(
                ctypes.windll.user32.RegisterHotKey(
                    None,
                    self._hotkey_id,
                    mods | MOD_NOREPEAT,
                    vk,
                )
            )
            if ok:
                self._registered = True
                logger.info("Registered global hotkey '%s'.", self._spec)
            else:
                logger.warning(
                    "Could not register global hotkey '%s' (already in use?).",
                    self._spec,
                )
            return ok
        except Exception as exc:
            logger.warning("Global hotkey registration failed (%s).", exc)
            return False

    def unregister(self) -> None:
        if not self._registered:
            return
        try:
            ctypes.windll.user32.UnregisterHotKey(None, self._hotkey_id)
        except Exception as exc:
            logger.debug("Error unregistering hotkey: %s", exc)
        finally:
            self._registered = False

    def nativeEventFilter(self, event_type, message):  # type: ignore[override]
        if not self._registered:
            return False, 0
        try:
            ev_name = bytes(event_type).decode("ascii", errors="ignore")
        except Exception:
            return False, 0
        if ev_name != "windows_generic_MSG":
            return False, 0
        try:
            msg = ctypes.wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY and msg.wParam == self._hotkey_id:
                self._on_trigger()
                return True, 0
        except Exception as exc:
            logger.debug("Hotkey event dispatch error: %s", exc)
        return False, 0
