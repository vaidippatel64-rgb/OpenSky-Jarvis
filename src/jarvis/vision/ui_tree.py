"""Native Windows UI Automation (UIAutomationCore.dll) element locator."""

from __future__ import annotations

import ctypes
import difflib
import logging
import os
import re
import sys
import threading
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

_UIA_LOCK = threading.Lock()
_UIA_MOD_CACHE: Any = None
_DPI_INITIALIZED = False

_UIA_CLSID = "{ff48dba4-60ef-4201-aa87-54103eef594e}"
_UIA_NAME_PROP = 30005
_UIA_CONTROL_TYPE_PROP = 30003
_UIA_BOUNDING_RECT_PROP = 30001
_UIA_IS_OFFSCREEN_PROP = 30022
_UIA_VALUE_VALUE_PROP = 30045
_UIA_PROP_FLAGS_IGNORE_CASE_SUBSTR = 3  # IgnoreCase (1) | MatchSubstring (2)
_MAX_FALLBACK_NODES = 1200

_BROWSER_TOKENS: tuple[str, ...] = ("brave", "edge", "chrome", "firefox")

_GW_HWNDNEXT = 2
_SKIP_WINDOW_TITLES: frozenset[str] = frozenset(
    {"jarvis", "ultron", "program manager", "windows input experience", "settings"}
)

_CONTROL_TYPE_NAMES: dict[int, str] = {
    50000: "Button",
    50001: "Calendar",
    50002: "CheckBox",
    50003: "ComboBox",
    50004: "Edit",
    50005: "Hyperlink",
    50006: "Image",
    50007: "ListItem",
    50008: "List",
    50009: "Menu",
    50010: "MenuBar",
    50011: "MenuItem",
    50012: "ProgressBar",
    50013: "RadioButton",
    50014: "ScrollBar",
    50015: "Slider",
    50016: "Spinner",
    50017: "StatusBar",
    50018: "Tab",
    50019: "TabItem",
    50020: "Text",
    50021: "ToolBar",
    50022: "ToolTip",
    50023: "Tree",
    50024: "TreeItem",
    50025: "Custom",
    50026: "Group",
    50027: "Thumb",
    50028: "DataGrid",
    50029: "DataItem",
    50030: "Document",
    50031: "SplitButton",
    50032: "Window",
    50033: "Pane",
    50034: "Header",
    50035: "HeaderItem",
    50036: "Table",
    50037: "TitleBar",
    50038: "Separator",
}

_INTERACTIVE_TYPES: frozenset[str] = frozenset(
    {"Button", "Edit", "TabItem", "MenuItem", "ListItem", "Hyperlink", "CheckBox", "ComboBox"}
)
_INTERACTIVE_BONUS_TYPES: frozenset[str] = frozenset(
    {"Button", "ListItem", "MenuItem", "Edit", "TabItem", "Hyperlink"}
)
_CONTAINER_TYPES: frozenset[str] = frozenset({"Pane", "Window"})
_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class UIElementMatch:
    """A visible desktop UI element with normalized 0..1000 screen center coordinates."""

    name: str
    control_type: str
    x: int
    y: int
    width: int
    height: int
    window_title: str
    score: float = 1.0
    control_id: str = ""
    state: bool | None = None


def _ensure_dpi_awareness() -> None:
    global _DPI_INITIALIZED
    if _DPI_INITIALIZED or sys.platform != "win32":
        return
    _DPI_INITIALIZED = True
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _get_uia_module() -> Any:
    global _UIA_MOD_CACHE
    with _UIA_LOCK:
        if _UIA_MOD_CACHE is None:
            import comtypes.client

            _UIA_MOD_CACHE = comtypes.client.GetModule("UIAutomationCore.dll")
        return _UIA_MOD_CACHE


def _screen_dimensions() -> tuple[int, int]:
    _ensure_dpi_awareness()
    user32 = ctypes.windll.user32
    w = int(user32.GetSystemMetrics(0))
    h = int(user32.GetSystemMetrics(1))
    return (max(1, w), max(1, h))


def _window_title_for_hwnd(hwnd: int) -> str:
    user32 = ctypes.windll.user32
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value.strip()


def _window_pid_for_hwnd(hwnd: int) -> int:
    pid = ctypes.c_ulong(0)
    ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return int(pid.value)


def _pick_foreground_fallback_hwnd(own_pid: int) -> int:
    user32 = ctypes.windll.user32
    hwnd = user32.GetForegroundWindow()
    if hwnd:
        pid = _window_pid_for_hwnd(hwnd)
        title = _window_title_for_hwnd(hwnd)
        if pid != own_pid and title.lower() not in ("jarvis", "ultron") and title:
            return int(hwnd)

    # Walk Z-order from top to find the active user window beneath the orb.
    cur = user32.GetTopWindow(0)
    while cur:
        if user32.IsWindowVisible(cur) and not user32.IsIconic(cur):
            pid = _window_pid_for_hwnd(cur)
            title = _window_title_for_hwnd(cur)
            low = title.lower()
            if pid != own_pid and title and low not in ("jarvis", "ultron", "taskbar", "program manager"):
                return int(cur)
        cur = user32.GetWindow(cur, _GW_HWNDNEXT)
    return 0


def rank_ui_elements(
    elements: list[UIElementMatch],
    query: str = "",
    control_type: str = "",
    max_results: int = 8,
) -> list[UIElementMatch]:
    """Rank, filter, and deduplicate discovered UI elements deterministically."""
    if not elements:
        return []

    q = (query or "").strip().lower()
    ct_filter = (control_type or "").strip().lower()

    candidates = list(elements)
    if ct_filter:
        ct_hits = [el for el in candidates if ct_filter in el.control_type.lower()]
        if ct_hits:
            candidates = ct_hits

    scored: list[UIElementMatch] = []
    if not q:
        preferred = [el for el in candidates if el.control_type in _INTERACTIVE_TYPES]
        pool = preferred if preferred else candidates
        pool.sort(key=lambda el: (el.y, el.x, el.name.lower()))
        scored = pool
    else:
        q_tokens = _WORD_RE.findall(q)
        clean_q = re.sub(r"[^a-z0-9 ]+", "", q).strip()
        for el in candidates:
            name_low = el.name.strip().lower()
            if not name_low:
                continue
            head = name_low.split(",", 1)[0].strip()
            clean_head = re.sub(r"[^a-z0-9 ]+", "", head).strip()
            base = 0.0
            if name_low == q or (clean_q and clean_head == clean_q):
                base = 1.0
            elif (
                name_low.startswith(f"{q} ")
                or name_low.startswith(f"{q},")
                or name_low.startswith(q)
                or (clean_q and clean_head.startswith(clean_q))
            ):
                base = 0.95
            elif q in name_low or (clean_q and clean_q in clean_head):
                base = 0.85
            elif q_tokens and all(tok in name_low for tok in q_tokens):
                base = 0.76
            else:
                r_full = difflib.SequenceMatcher(None, q, name_low).ratio()
                r_head = (
                    difflib.SequenceMatcher(None, clean_q, clean_head).ratio()
                    if (clean_q and clean_head)
                    else 0.0
                )
                ratio = max(r_full, r_head)
                if ratio >= 0.72:
                    base = 0.65 + (ratio - 0.72) * (0.17 / 0.28)
            if base <= 0.0:
                continue

            if el.control_type in ("Hyperlink", "Button"):
                bonus = 0.06
            elif el.control_type in _INTERACTIVE_BONUS_TYPES:
                bonus = 0.03
            elif el.control_type in ("Text", "Image"):
                bonus = -0.03
            else:
                bonus = 0.0
            penalty = (
                -0.04
                if (el.control_type in _CONTAINER_TYPES and el.width > 500 and el.height > 300)
                else 0.0
            )
            if "add to cart" in name_low and "cart" not in q:
                penalty -= 0.25
            score = max(0.0, min(1.0, base + bonus + penalty))
            scored.append(
                UIElementMatch(
                    name=el.name,
                    control_type=el.control_type,
                    x=el.x,
                    y=el.y,
                    width=el.width,
                    height=el.height,
                    window_title=el.window_title,
                    score=round(score, 4),
                )
            )
        scored.sort(key=lambda el: (-el.score, el.width * el.height, el.y, el.x))

    # Deduplicate overlapping elements with identical lowercase name within 12 norm units.
    deduped: list[UIElementMatch] = []
    for cand in scored:
        cand_name = cand.name.strip().lower()
        duplicate = False
        for kept in deduped:
            if (
                kept.name.strip().lower() == cand_name
                and abs(kept.x - cand.x) <= 12
                and abs(kept.y - cand.y) <= 12
            ):
                duplicate = True
                break
        if not duplicate:
            deduped.append(cand)
        if len(deduped) >= max(1, int(max_results)):
            break
    return deduped


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def _node_to_match(
    node: Any,
    screen_w: int,
    screen_h: int,
    win_title: str,
    *,
    use_cached: bool = True,
) -> UIElementMatch | None:
    try:
        name = str((node.CachedName if use_cached else node.CurrentName) or "").strip()
        if not name:
            return None
        offscreen = bool(node.CachedIsOffscreen if use_cached else node.CurrentIsOffscreen)
        if offscreen:
            return None
        rect = node.CachedBoundingRectangle if use_cached else node.CurrentBoundingRectangle
        if rect.left < -1000 or rect.top < -1000:
            return None
        w = int(rect.right - rect.left)
        h = int(rect.bottom - rect.top)
        if w < 6 or h < 6:
            return None
        cx = rect.left + w / 2.0
        cy = rect.top + h / 2.0
        if cx < 0 or cx > screen_w or cy < 0 or cy > screen_h:
            return None
        ct_id = int((node.CachedControlType if use_cached else node.CurrentControlType) or 0)
        ct_name = _CONTROL_TYPE_NAMES.get(ct_id, f"Control({ct_id})")
        return UIElementMatch(
            name=name,
            control_type=ct_name,
            x=max(0, min(1000, round(cx * 1000.0 / screen_w))),
            y=max(0, min(1000, round(cy * 1000.0 / screen_h))),
            width=max(0, round(w * 1000.0 / screen_w)),
            height=max(0, round(h * 1000.0 / screen_h)),
            window_title=win_title,
            score=1.0,
        )
    except Exception:
        return None


def _passes_region(
    match: UIElementMatch,
    region_x_min: int | None,
    region_x_max: int | None,
    region_y_min: int | None,
    region_y_max: int | None,
) -> bool:
    if region_x_min is not None and match.x < region_x_min:
        return False
    if region_x_max is not None and match.x > region_x_max:
        return False
    if region_y_min is not None and match.y < region_y_min:
        return False
    if region_y_max is not None and match.y > region_y_max:
        return False
    return True


def get_element_at_point(x_px: int, y_px: int) -> UIElementMatch | None:
    """Inspect the UI Automation element under physical screen coordinates (<3 ms)."""
    if sys.platform != "win32":
        return None
    try:
        import comtypes
        import comtypes.client
    except Exception:
        return None

    _ensure_dpi_awareness()
    screen_w, screen_h = _screen_dimensions()
    comtypes.CoInitialize()
    try:
        uia_mod = _get_uia_module()
        uia = comtypes.client.CreateObject(_UIA_CLSID, interface=uia_mod.IUIAutomation)
        el = uia.ElementFromPoint(uia_mod.tagPOINT(int(x_px), int(y_px)))
        if el is None:
            return None
        pid = int(el.CurrentProcessId or 0)
        win_title = ""
        try:
            hwnd = ctypes.windll.user32.WindowFromPoint(_POINT(int(x_px), int(y_px)))
            if hwnd:
                root_hwnd = ctypes.windll.user32.GetAncestor(hwnd, 2) or hwnd  # GA_ROOT
                win_title = _window_title_for_hwnd(root_hwnd)
        except Exception:
            pass
        if pid == os.getpid():
            win_title = win_title or "Jarvis"
        name = str(el.CurrentName or "").strip()
        rect = el.CurrentBoundingRectangle
        w = max(0, int(rect.right - rect.left))
        h = max(0, int(rect.bottom - rect.top))
        ct_id = int(el.CurrentControlType or 0)
        ct_name = _CONTROL_TYPE_NAMES.get(ct_id, f"Control({ct_id})")
        return UIElementMatch(
            name=name,
            control_type=ct_name,
            x=max(0, min(1000, round(x_px * 1000.0 / screen_w))),
            y=max(0, min(1000, round(y_px * 1000.0 / screen_h))),
            width=max(0, round(w * 1000.0 / screen_w)),
            height=max(0, round(h * 1000.0 / screen_h)),
            window_title=win_title,
            score=1.0,
        )
    except Exception as exc:
        logger.debug("get_element_at_point(%d, %d) failed: %s", x_px, y_px, exc)
        return None
    finally:
        comtypes.CoUninitialize()


def get_cursor_info() -> dict[str, Any] | None:
    """Return normalized cursor coordinates and the UI element currently beneath the pointer."""
    if sys.platform != "win32":
        return None
    _ensure_dpi_awareness()
    pt = _POINT()
    try:
        if not ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return None
    except Exception:
        return None
    px, py = int(pt.x), int(pt.y)
    screen_w, screen_h = _screen_dimensions()
    nx = max(0, min(1000, round(px * 1000.0 / screen_w)))
    ny = max(0, min(1000, round(py * 1000.0 / screen_h)))
    el = get_element_at_point(px, py)
    return {
        "x": nx,
        "y": ny,
        "element_name": el.name if el is not None else "",
        "control_type": el.control_type if el is not None else "",
        "window": el.window_title if el is not None else "",
    }


def get_foreground_window_info() -> dict[str, str]:
    """Return foreground window title and process name quickly via Win32 + psutil."""
    if sys.platform != "win32":
        return {"title": "", "process": ""}
    try:
        hwnd = _pick_foreground_fallback_hwnd(os.getpid())
        if not hwnd:
            return {"title": "", "process": ""}
        title = _window_title_for_hwnd(hwnd)
        pid = _window_pid_for_hwnd(hwnd)
        proc_name = ""
        if pid:
            try:
                import psutil

                proc_name = psutil.Process(pid).name()
            except Exception:
                proc_name = ""
        return {"title": title, "process": proc_name}
    except Exception:
        return {"title": "", "process": ""}


def get_active_browser_url() -> tuple[str, str] | None:
    """Return (browser_window_title, url) from the topmost visible Brave/Edge/Chrome/Firefox window."""
    if sys.platform != "win32":
        return None
    try:
        import comtypes
        import comtypes.client
    except Exception:
        return None

    _ensure_dpi_awareness()
    own_pid = os.getpid()
    comtypes.CoInitialize()
    try:
        uia_mod = _get_uia_module()
        uia = comtypes.client.CreateObject(_UIA_CLSID, interface=uia_mod.IUIAutomation)
        root = uia.GetRootElement()
        top_children = root.FindAll(uia_mod.TreeScope_Children, uia.CreateTrueCondition())
        fg_hwnd = _pick_foreground_fallback_hwnd(own_pid)
        fg_pid = _window_pid_for_hwnd(fg_hwnd) if fg_hwnd else 0

        browsers: list[tuple[int, Any, str]] = []
        for i in range(top_children.Length):
            try:
                el = top_children.GetElement(i)
                pid = int(el.CurrentProcessId or 0)
                if pid == own_pid:
                    continue
                title = str(el.CurrentName or "").strip()
                low = title.lower()
                if not any(tok in low for tok in _BROWSER_TOKENS):
                    continue
                priority = 0 if pid == fg_pid else 1
                browsers.append((priority, el, title))
            except Exception:
                continue

        browsers.sort(key=lambda item: item[0])
        edit_cond = uia.CreatePropertyCondition(_UIA_CONTROL_TYPE_PROP, 50004)  # Edit
        for _prio, win_el, title in browsers:
            try:
                bar = win_el.FindFirst(uia_mod.TreeScope_Descendants, edit_cond)
                if bar is None:
                    continue
                raw_val = bar.GetCurrentPropertyValue(_UIA_VALUE_VALUE_PROP)
                url = str(raw_val or "").strip()
                if not url:
                    continue
                if not url.startswith(("http://", "https://")) and "." in url:
                    url = f"https://{url}"
                if url.startswith(("http://", "https://")):
                    return (title, url)
            except Exception:
                continue
        return None
    except Exception as exc:
        logger.debug("get_active_browser_url failed: %s", exc)
        return None
    finally:
        comtypes.CoUninitialize()


class UIElementLocator:
    """Thread-safe Windows UI Automation element finder returning normalized 0..1000 coords."""

    def __init__(
        self,
        *,
        oop_client: Any = None,
        use_out_of_process: bool = True,
    ) -> None:
        self._use_out_of_process = bool(use_out_of_process)
        if oop_client is not None:
            self._oop_client = oop_client
        elif self._use_out_of_process:
            from jarvis.vision.uia_helper import OutOfProcessUIAClient

            self._oop_client = OutOfProcessUIAClient()
        else:
            self._oop_client = None

    def find_elements(
        self,
        query: str = "",
        window: str = "",
        control_type: str = "",
        max_results: int = 8,
        *,
        fast_first: bool = False,
        region_x_min: int | None = None,
        region_x_max: int | None = None,
        region_y_min: int | None = None,
        region_y_max: int | None = None,
    ) -> list[UIElementMatch]:
        if self._use_out_of_process and self._oop_client is not None:
            try:
                if self._oop_client.is_available():
                    _win_id, oop_matches = self._oop_client.snapshot(window=window)
                    if oop_matches:
                        filtered = [
                            m
                            for m in oop_matches
                            if _passes_region(m, region_x_min, region_x_max, region_y_min, region_y_max)
                        ]
                        ranked = rank_ui_elements(
                            filtered,
                            query=query,
                            control_type=control_type,
                            max_results=max_results,
                        )
                        if ranked:
                            return ranked
            except Exception as exc:
                logger.debug("Out-of-process UIA failed; falling back to in-process COM (%s).", exc)
        if sys.platform != "win32":
            return []
        try:
            import comtypes
            import comtypes.client
        except Exception as exc:
            logger.debug("UI Automation unavailable (comtypes import failed): %s", exc)
            return []

        _ensure_dpi_awareness()
        screen_w, screen_h = _screen_dimensions()
        own_pid = os.getpid()
        win_filter = (window or "").strip().lower()
        clean_query = (query or "").strip()
        ct_filter = (control_type or "").strip().lower()

        comtypes.CoInitialize()
        try:
            uia_mod = _get_uia_module()
            uia = comtypes.client.CreateObject(_UIA_CLSID, interface=uia_mod.IUIAutomation)
            root = uia.GetRootElement()
            top_children = root.FindAll(uia_mod.TreeScope_Children, uia.CreateTrueCondition())

            top_windows: list[tuple[Any, str, int]] = []
            for i in range(top_children.Length):
                try:
                    el = top_children.GetElement(i)
                    pid = int(el.CurrentProcessId or 0)
                    if pid == own_pid:
                        continue
                    title = str(el.CurrentName or "").strip()
                    if not title or title.lower() in ("jarvis", "ultron", "program manager"):
                        continue
                    rect = el.CurrentBoundingRectangle
                    if rect.left < -1000 or rect.top < -1000:
                        continue
                    if (rect.right - rect.left) < 10 or (rect.bottom - rect.top) < 10:
                        continue
                    top_windows.append((el, title, pid))
                except Exception:
                    continue

            target_windows: list[tuple[Any, str, int]] = []
            target_pids: set[int] = set()
            if win_filter:
                matched = [w for w in top_windows if win_filter in w[1].lower()]
                for w in matched:
                    target_pids.add(w[2])
                target_windows = [w for w in top_windows if w[2] in target_pids]
            else:
                fg_hwnd = _pick_foreground_fallback_hwnd(own_pid)
                fg_pid = _window_pid_for_hwnd(fg_hwnd) if fg_hwnd else 0
                if fg_pid:
                    target_windows = [w for w in top_windows if w[2] == fg_pid]
                if not target_windows and top_windows:
                    first_pid = top_windows[0][2]
                    target_windows = [w for w in top_windows if w[2] == first_pid]

            if not target_windows:
                return []

            cache_req = uia.CreateCacheRequest()
            for prop_id in (
                _UIA_NAME_PROP,
                _UIA_CONTROL_TYPE_PROP,
                _UIA_BOUNDING_RECT_PROP,
                _UIA_IS_OFFSCREEN_PROP,
            ):
                cache_req.AddProperty(prop_id)

            # Native C++ leaf-filtered condition avoids marshaling 17k+ container nodes on WhatsApp.
            onscreen = uia.CreatePropertyCondition(_UIA_IS_OFFSCREEN_PROP, False)
            not_group = uia.CreateNotCondition(
                uia.CreatePropertyCondition(_UIA_CONTROL_TYPE_PROP, 50026)
            )
            not_pane = uia.CreateNotCondition(
                uia.CreatePropertyCondition(_UIA_CONTROL_TYPE_PROP, 50033)
            )
            not_win = uia.CreateNotCondition(
                uia.CreatePropertyCondition(_UIA_CONTROL_TYPE_PROP, 50032)
            )
            leaf_cond = uia.CreateAndCondition(
                onscreen,
                uia.CreateAndCondition(not_group, uia.CreateAndCondition(not_pane, not_win)),
            )

            ct_id_override: int | None = None
            # Soft-rank listitem because File Explorer uses DataItem/TreeItem and WhatsApp mixes ListItem/Button/Text.
            if ct_filter and ct_filter != "listitem":
                for cid, cname in _CONTROL_TYPE_NAMES.items():
                    if cname.lower() == ct_filter:
                        ct_id_override = cid
                        break

            # Fast Path 1: single instant native FindFirstBuildCache (~20 ms on WhatsApp).
            if (
                clean_query
                and fast_first
                and region_x_min is None
                and region_x_max is None
                and region_y_min is None
                and region_y_max is None
            ):
                name_cond = uia.CreatePropertyConditionEx(
                    _UIA_NAME_PROP, clean_query, _UIA_PROP_FLAGS_IGNORE_CASE_SUBSTR
                )
                fast_cond = uia.CreateAndCondition(name_cond, leaf_cond)
                if ct_id_override is not None:
                    fast_cond = uia.CreateAndCondition(
                        fast_cond,
                        uia.CreatePropertyCondition(_UIA_CONTROL_TYPE_PROP, ct_id_override),
                    )
                for win_el, win_title, _pid in target_windows:
                    try:
                        node = win_el.FindFirstBuildCache(
                            uia_mod.TreeScope_Descendants, fast_cond, cache_req
                        )
                        if node is not None:
                            match = _node_to_match(node, screen_w, screen_h, win_title)
                            if match is not None and not (
                                match.control_type in _CONTAINER_TYPES
                                and match.width > 500
                                and match.height > 300
                            ):
                                return [match]
                    except Exception as exc:
                        logger.debug("UIA fast FindFirst failed for %r: %s", win_title, exc)

            # Fast Path 2: native C++ substring FindAllBuildCache on leaf nodes.
            raw_matches: list[UIElementMatch] = []
            if clean_query:
                name_cond = uia.CreatePropertyConditionEx(
                    _UIA_NAME_PROP, clean_query, _UIA_PROP_FLAGS_IGNORE_CASE_SUBSTR
                )
                search_cond = uia.CreateAndCondition(name_cond, leaf_cond)
                if ct_id_override is not None:
                    search_cond = uia.CreateAndCondition(
                        search_cond,
                        uia.CreatePropertyCondition(_UIA_CONTROL_TYPE_PROP, ct_id_override),
                    )
                for win_el, win_title, _pid in target_windows:
                    try:
                        descendants = win_el.FindAllBuildCache(
                            uia_mod.TreeScope_Descendants, search_cond, cache_req
                        )
                    except Exception as exc:
                        logger.debug("UIA filtered scan failed for %r: %s", win_title, exc)
                        continue
                    for i in range(descendants.Length):
                        match = _node_to_match(
                            descendants.GetElement(i), screen_w, screen_h, win_title
                        )
                        if match is not None and _passes_region(
                            match, region_x_min, region_x_max, region_y_min, region_y_max
                        ):
                            raw_matches.append(match)
                if raw_matches:
                    return rank_ui_elements(
                        raw_matches,
                        query=clean_query,
                        control_type=control_type,
                        max_results=max_results,
                    )

            # Bounded fallback scan (capped to prevent 4-second hangs on huge chat trees).
            fallback_cond = leaf_cond if clean_query else uia.CreateTrueCondition()
            scanned = 0
            for win_el, win_title, _pid in target_windows:
                if scanned >= _MAX_FALLBACK_NODES:
                    break
                try:
                    descendants = win_el.FindAllBuildCache(
                        uia_mod.TreeScope_Descendants, fallback_cond, cache_req
                    )
                except Exception as exc:
                    logger.debug("UIA fallback scan failed for window %r: %s", win_title, exc)
                    continue

                limit = min(descendants.Length, _MAX_FALLBACK_NODES - scanned)
                for i in range(limit):
                    scanned += 1
                    match = _node_to_match(
                        descendants.GetElement(i), screen_w, screen_h, win_title
                    )
                    if match is not None and _passes_region(
                        match, region_x_min, region_x_max, region_y_min, region_y_max
                    ):
                        raw_matches.append(match)

            return rank_ui_elements(
                raw_matches,
                query=clean_query,
                control_type=control_type,
                max_results=max_results,
            )
        except Exception as exc:
            logger.debug("UIElementLocator failed: %s", exc)
            return []
        finally:
            comtypes.CoUninitialize()
