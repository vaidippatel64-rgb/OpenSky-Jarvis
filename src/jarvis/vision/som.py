"""Fast time-budgeted Set-of-Mark (SoM) visual target collector for Windows UI."""

from __future__ import annotations

import difflib
import logging
import os
import re
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from jarvis.vision.ui_tree import (
    _CONTROL_TYPE_NAMES,
    _UIA_BOUNDING_RECT_PROP,
    _UIA_CLSID,
    _UIA_CONTROL_TYPE_PROP,
    _UIA_IS_OFFSCREEN_PROP,
    _UIA_NAME_PROP,
    _ensure_dpi_awareness,
    _get_uia_module,
    _pick_foreground_fallback_hwnd,
    _screen_dimensions,
    _window_pid_for_hwnd,
)

logger = logging.getLogger(__name__)

_INTERACTIVE_CT_IDS: frozenset[int] = frozenset(
    {50000, 50002, 50003, 50004, 50005, 50007, 50011, 50019, 50024, 50029, 50031}
)
_INTERACTIVE_CT_NAMES: frozenset[str] = frozenset(
    {
        "Button",
        "CheckBox",
        "ComboBox",
        "Edit",
        "Hyperlink",
        "ListItem",
        "MenuItem",
        "TabItem",
        "TreeItem",
        "DataItem",
        "SplitButton",
    }
)
_TASKBAR_TOP_NORM = 944
_HYBRID_OCR_WINDOW_TOKENS: tuple[str, ...] = (
    "spotify",
    "brave",
    "chrome",
    "edge",
    "discord",
    "whatsapp",
    "visual studio code",
    "antigravity",
    "obsidian",
    "slack",
    "teams",
)
_CODE_WINDOW_RE = re.compile(r"\bcode\b", re.IGNORECASE)


@dataclass(frozen=True)
class _OCRPhrase:
    text: str
    x: int
    y: int
    left: int
    top: int
    right: int
    bottom: int
    line: int = 0


def is_hybrid_ocr_window(title: str) -> bool:
    """Return True for Electron/Chromium windows where UIA often hides content rows."""
    low = (title or "").lower()
    if not low:
        return False
    return any(tok in low for tok in _HYBRID_OCR_WINDOW_TOKENS) or bool(_CODE_WINDOW_RE.search(low))


def count_content_pane_marks(marks: list[ScreenMark]) -> int:
    """Count UIA marks inside the main content pane (excluding top tabs and left rail edge)."""
    return sum(1 for m in marks if 120 <= m.y <= 900 and m.x >= 120)


def group_ocr_words_into_phrases(
    ocr_words: list[Any],
    max_gap_x: int = 22,
    max_chars: int = 48,
) -> list[_OCRPhrase]:
    """Merge adjacent horizontal OCR words on the same line into readable phrase targets."""
    if not ocr_words:
        return []
    by_line: dict[int, list[Any]] = {}
    for w in ocr_words:
        txt = str(getattr(w, "text", "") or "").strip()
        if not txt:
            continue
        line_id = int(getattr(w, "line", 0))
        by_line.setdefault(line_id, []).append(w)

    phrases: list[_OCRPhrase] = []
    for line_id in sorted(by_line):
        items = sorted(by_line[line_id], key=lambda item: int(getattr(item, "left", 0)))
        cur_words: list[str] = []
        cur_left = cur_top = cur_right = cur_bottom = 0
        cur_cy = 0

        def _flush() -> None:
            if not cur_words:
                return
            cx = int(round((cur_left + cur_right) / 2.0))
            cy = int(round((cur_top + cur_bottom) / 2.0))
            phrases.append(
                _OCRPhrase(
                    text=" ".join(cur_words),
                    x=cx,
                    y=cy,
                    left=cur_left,
                    top=cur_top,
                    right=cur_right,
                    bottom=cur_bottom,
                    line=line_id,
                )
            )

        for w in items:
            txt = str(getattr(w, "text", "") or "").strip()
            l = int(getattr(w, "left", 0))
            t = int(getattr(w, "top", 0))
            r = int(getattr(w, "right", 0))
            b = int(getattr(w, "bottom", 0))
            cy = int(getattr(w, "y", round((t + b) / 2.0)))
            if not cur_words:
                cur_words = [txt]
                cur_left, cur_top, cur_right, cur_bottom, cur_cy = l, t, r, b, cy
                continue
            gap_x = l - cur_right
            merged_len = sum(len(x) for x in cur_words) + len(cur_words) + len(txt)
            if gap_x <= max_gap_x and abs(cy - cur_cy) <= 18 and merged_len <= max_chars:
                cur_words.append(txt)
                cur_right = max(cur_right, r)
                cur_top = min(cur_top, t)
                cur_bottom = max(cur_bottom, b)
                cur_cy = int(round((cur_top + cur_bottom) / 2.0))
            else:
                _flush()
                cur_words = [txt]
                cur_left, cur_top, cur_right, cur_bottom, cur_cy = l, t, r, b, cy
        _flush()
    return phrases


@dataclass(frozen=True)
class ScreenMark:
    """A numbered Set-of-Mark UI target in normalized 0..1000 screen coordinates."""

    id: int
    name: str
    control_type: str
    x: int
    y: int
    left: int
    top: int
    right: int
    bottom: int
    window_title: str


_MATCH_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "for",
        "of",
        "to",
        "in",
        "on",
        "at",
        "and",
        "or",
        "by",
        "with",
        "from",
        "keep",
        "more",
        "view",
        "click",
        "open",
        "go",
    }
)
_CREATE_WORDS = ("new", "add", "create")


class MarkRegistry:
    """Thread-safe snapshot of the numbered Set-of-Mark targets on the latest screenshot."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._marks: dict[int, ScreenMark] = {}
        self._ordered: list[ScreenMark] = []

    def update(self, marks: list[ScreenMark]) -> list[ScreenMark]:
        with self._lock:
            self._ordered = list(marks)
            self._marks = {m.id: m for m in marks}
            return list(self._ordered)

    def find_best_by_name(self, query: str) -> ScreenMark | None:
        """Return the closest matching ScreenMark by label (exact > word-boundary > filtered token > fuzzy)."""
        clean_q = " ".join((query or "").strip().lower().split())
        if not clean_q:
            return None
        q_tokens = set(clean_q.split())
        q_allows_create = clean_q.startswith("+") or any(w in q_tokens for w in _CREATE_WORDS)
        q_wants_tab = "tab" in q_tokens
        filtered_q_tokens = q_tokens - _MATCH_STOPWORDS
        eff_q_tokens = filtered_q_tokens if filtered_q_tokens else q_tokens
        with self._lock:
            items = list(self._ordered)
        best: tuple[float, ScreenMark] | None = None
        for m in items:
            clean_name = " ".join((m.name or "").strip().lower().split())
            if not clean_name:
                continue
            if clean_name.startswith("+") and not q_allows_create:
                continue
            is_browser_tab = "memory usage" in clean_name or (
                m.control_type == "TabItem" and m.y < 45
            )
            if is_browser_tab and not q_wants_tab and clean_name != clean_q:
                continue
            score = 0.0
            if clean_name == clean_q:
                score = 1.0
            elif re.search(rf"(?<!\w){re.escape(clean_q)}(?!\w)", clean_name) or (
                len(clean_name) >= 4
                and re.search(rf"(?<!\w){re.escape(clean_name)}(?!\w)", clean_q)
            ):
                ratio_len = min(len(clean_q), len(clean_name)) / max(
                    1, max(len(clean_q), len(clean_name))
                )
                score = 0.85 + 0.09 * ratio_len
            else:
                n_tokens = set(clean_name.split())
                eff_n_tokens = (n_tokens - _MATCH_STOPWORDS) if filtered_q_tokens else n_tokens
                if (
                    eff_q_tokens
                    and eff_n_tokens
                    and len(clean_name) <= max(50, len(clean_q) * 3)
                ):
                    overlap = len(eff_q_tokens & eff_n_tokens) / max(1, len(eff_q_tokens))
                    if overlap >= 0.6:
                        score = 0.75 * overlap + 0.1
                ratio = difflib.SequenceMatcher(None, clean_q, clean_name).ratio()
                if ratio >= 0.74:
                    score = max(score, ratio)
            if score > 0.0 and (best is None or score > best[0]):
                best = (score, m)
        return best[1] if best is not None else None

    def get(self, mark_id: int) -> ScreenMark | None:
        with self._lock:
            return self._marks.get(int(mark_id))

    def list_marks(self) -> list[ScreenMark]:
        with self._lock:
            return list(self._ordered)

    def compact_legend(self, limit: int = 45) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "id": m.id,
                    "name": m.name[:42],
                    "type": m.control_type,
                    "x": m.x,
                    "y": m.y,
                }
                for m in self._ordered[: max(1, int(limit))]
            ]


def _clamp_norm(val: float) -> int:
    return max(0, min(1000, round(val)))


def _area(mark: ScreenMark) -> int:
    return max(1, (mark.right - mark.left) * (mark.bottom - mark.top))


def dedupe_and_number_marks(
    raw_marks: list[ScreenMark],
    max_marks: int = 50,
    *,
    skip_taskbar: bool = True,
) -> list[ScreenMark]:
    """Filter giant/tiny/taskbar boxes, collapse overlaps, sort top-to-bottom, and number 1..N."""
    filtered: list[ScreenMark] = []
    for m in raw_marks:
        bw = m.right - m.left
        bh = m.bottom - m.top
        if bw < 6 or bh < 6:
            continue
        if bw > 650 and bh > 450:
            continue
        if skip_taskbar and m.y >= _TASKBAR_TOP_NORM and m.window_title.strip().lower() != "taskbar":
            continue
        if not m.name.strip():
            continue
        filtered.append(m)

    # Prefer smaller, tighter interactive controls when collapsing overlapping hits.
    filtered.sort(
        key=lambda m: (
            0 if m.control_type in _INTERACTIVE_CT_NAMES else 1,
            _area(m),
            m.y,
            m.x,
        )
    )

    kept: list[ScreenMark] = []
    for cand in filtered:
        overlaps = False
        for existing in kept:
            if abs(existing.x - cand.x) <= 14 and abs(existing.y - cand.y) <= 14:
                overlaps = True
                break
        if not overlaps:
            kept.append(cand)

    # Order cleanly in reading order (rows grouped loosely by ~24 norm units) and number 1..N.
    kept.sort(key=lambda m: (m.y // 24, m.x, m.name.lower()))
    cap = max(1, int(max_marks))
    return [
        ScreenMark(
            id=idx,
            name=m.name,
            control_type=m.control_type,
            x=m.x,
            y=m.y,
            left=m.left,
            top=m.top,
            right=m.right,
            bottom=m.bottom,
            window_title=m.window_title,
        )
        for idx, m in enumerate(kept[:cap], start=1)
    ]


def _make_mark_from_rect(
    name: str,
    ct_id: int,
    rect: Any,
    screen_w: int,
    screen_h: int,
    win_title: str,
) -> ScreenMark | None:
    bw = int(rect.right - rect.left)
    bh = int(rect.bottom - rect.top)
    if bw < 8 or bh < 8:
        return None
    if rect.left < -20 or rect.top < -20 or rect.left >= screen_w or rect.top >= screen_h:
        return None
    if bw > screen_w * 0.65 and bh > screen_h * 0.45:
        return None
    left = _clamp_norm(rect.left * 1000.0 / screen_w)
    top = _clamp_norm(rect.top * 1000.0 / screen_h)
    right = _clamp_norm(rect.right * 1000.0 / screen_w)
    bottom = _clamp_norm(rect.bottom * 1000.0 / screen_h)
    cx = _clamp_norm((rect.left + bw / 2.0) * 1000.0 / screen_w)
    cy = _clamp_norm((rect.top + bh / 2.0) * 1000.0 / screen_h)
    ct_name = _CONTROL_TYPE_NAMES.get(ct_id, f"Control({ct_id})")
    return ScreenMark(
        id=0,
        name=name.strip(),
        control_type=ct_name,
        x=cx,
        y=cy,
        left=left,
        top=top,
        right=right,
        bottom=bottom,
        window_title=win_title,
    )


def _probe_points_grid() -> list[tuple[int, int]]:
    pts: list[tuple[int, int]] = []
    # Emphasize sidebar rows (e.g. WhatsApp chats, Explorer nav pane).
    for y in (145, 210, 275, 340, 405, 470, 535, 600, 665, 730, 795, 860):
        pts.append((140, y))
        pts.append((240, y))
    # Top toolbar / tabs / address bar + web-app search bars (Google Maps, Amazon).
    for x in (100, 280, 480, 680, 860):
        pts.append((x, 70))
    for x, y in (
        (160, 138),
        (350, 135),
        (460, 135),
        (560, 135),
        (500, 220),
        (500, 420),
        (500, 620),
        (760, 260),
        (760, 560),
        (560, 905),
        (760, 905),
    ):
        pts.append((x, y))
    return pts


def merge_ocr_marks(
    uia_marks: list[ScreenMark],
    ocr_words: list[Any],
    max_marks: int = 50,
    *,
    skip_taskbar: bool = True,
    group_phrases: bool = False,
    content_pane_only: bool = False,
) -> list[ScreenMark]:
    """Supplement UIA marks with non-overlapping OCRText marks, optionally grouped into phrases."""
    combined: list[ScreenMark] = list(uia_marks)
    filtered_words: list[Any] = []
    for w in ocr_words:
        text = str(getattr(w, "text", "") or "").strip()
        if not text:
            continue
        left = int(getattr(w, "left", 0))
        top = int(getattr(w, "top", 0))
        right = int(getattr(w, "right", 0))
        bottom = int(getattr(w, "bottom", 0))
        cx = int(getattr(w, "x", round((left + right) / 2.0)))
        cy = int(getattr(w, "y", round((top + bottom) / 2.0)))
        if group_phrases:
            if right <= left or bottom - top < 6:
                continue
        elif right - left < 8 or bottom - top < 8:
            continue
        if skip_taskbar and cy >= _TASKBAR_TOP_NORM:
            continue
        if content_pane_only and (cy < 115 or cy > 910):
            continue
        if any(abs(m.x - cx) <= 18 and abs(m.y - cy) <= 18 for m in uia_marks):
            continue
        filtered_words.append(w)

    candidates: list[Any] = (
        group_ocr_words_into_phrases(filtered_words) if group_phrases else filtered_words
    )
    for w in candidates:
        text = str(getattr(w, "text", "") or "").strip()
        if not text:
            continue
        left = int(getattr(w, "left", 0))
        top = int(getattr(w, "top", 0))
        right = int(getattr(w, "right", 0))
        bottom = int(getattr(w, "bottom", 0))
        if right - left < 8 or bottom - top < 8:
            continue
        cx = int(getattr(w, "x", round((left + right) / 2.0)))
        cy = int(getattr(w, "y", round((top + bottom) / 2.0)))
        if any(abs(m.x - cx) <= 18 and abs(m.y - cy) <= 18 for m in combined):
            continue
        combined.append(
            ScreenMark(
                id=0,
                name=text,
                control_type="OCRText",
                x=cx,
                y=cy,
                left=left,
                top=top,
                right=right,
                bottom=bottom,
                window_title="OCR",
            )
        )
    combined.sort(key=lambda m: (m.y // 24, m.x, m.name.lower()))
    cap = max(1, int(max_marks))
    return [
        ScreenMark(
            id=idx,
            name=m.name,
            control_type=m.control_type,
            x=m.x,
            y=m.y,
            left=m.left,
            top=m.top,
            right=m.right,
            bottom=m.bottom,
            window_title=m.window_title,
        )
        for idx, m in enumerate(combined[:cap], start=1)
    ]


def collect_screen_marks(
    max_marks: int = 50,
    time_budget_ms: float = 180.0,
    ocr_fallback_fn: Any = None,
) -> list[ScreenMark]:
    """Collect visible interactive UI elements fast using BFS walk + tagPOINT grid probe."""
    if sys.platform != "win32":
        return []
    try:
        import comtypes
        import comtypes.client
    except Exception:
        return []

    _ensure_dpi_awareness()
    screen_w, screen_h = _screen_dimensions()
    own_pid = os.getpid()
    t0 = time.perf_counter()
    bfs_deadline = t0 + min(0.12, time_budget_ms / 1000.0 * 0.67)
    total_deadline = t0 + time_budget_ms / 1000.0

    comtypes.CoInitialize()
    try:
        uia_mod = _get_uia_module()
        uia = comtypes.client.CreateObject(_UIA_CLSID, interface=uia_mod.IUIAutomation)
        root = uia.GetRootElement()
        top_children = root.FindAll(uia_mod.TreeScope_Children, uia.CreateTrueCondition())

        fg_hwnd = _pick_foreground_fallback_hwnd(own_pid)
        fg_pid = _window_pid_for_hwnd(fg_hwnd) if fg_hwnd else 0

        target_windows: list[tuple[Any, str]] = []
        for i in range(top_children.Length):
            try:
                el = top_children.GetElement(i)
                pid = int(el.CurrentProcessId or 0)
                if pid == own_pid:
                    continue
                title = str(el.CurrentName or "").strip()
                if not title or title.lower() in ("jarvis", "ultron", "program manager"):
                    continue
                if fg_pid and pid != fg_pid:
                    continue
                r = el.CurrentBoundingRectangle
                if r.left < -1000 or r.top < -1000 or (r.right - r.left) < 10 or (r.bottom - r.top) < 10:
                    continue
                target_windows.append((el, title))
            except Exception:
                continue

        cr = uia.CreateCacheRequest()
        for prop_id in (
            _UIA_NAME_PROP,
            _UIA_CONTROL_TYPE_PROP,
            _UIA_BOUNDING_RECT_PROP,
            _UIA_IS_OFFSCREEN_PROP,
        ):
            cr.AddProperty(prop_id)
        walker = uia.ControlViewWalker

        raw_marks: list[ScreenMark] = []
        # Stage 1: fast breadth-first walk on the active window (and sibling popups/menus).
        for win_el, win_title in target_windows:
            q = deque([(win_el, 0)])
            while q and len(raw_marks) < max_marks * 2 and time.perf_counter() < bfs_deadline:
                el, depth = q.popleft()
                if depth > 24:
                    continue
                try:
                    child = walker.GetFirstChildElementBuildCache(el, cr)
                except Exception:
                    continue
                while child is not None and time.perf_counter() < bfs_deadline:
                    try:
                        off = bool(child.CachedIsOffscreen)
                        rect = child.CachedBoundingRectangle
                        bw = rect.right - rect.left
                        bh = rect.bottom - rect.top
                        ct_id = int(child.CachedControlType or 0)
                        name = str(child.CachedName or "").strip()
                        if not off and ct_id in _INTERACTIVE_CT_IDS and name:
                            mark = _make_mark_from_rect(name, ct_id, rect, screen_w, screen_h, win_title)
                            if mark is not None:
                                raw_marks.append(mark)
                        out_of_view = off and bw > 0 and bh > 0 and (
                            rect.right < 0 or rect.bottom < 0 or rect.left > screen_w or rect.top > screen_h
                        )
                        if not out_of_view and depth < 24:
                            q.append((child, depth + 1))
                        child = walker.GetNextSiblingElementBuildCache(child, cr)
                    except Exception:
                        break

        # Stage 2: fast ElementFromPoint(tagPOINT) probe when BFS hits deep WebView2 trees (e.g. WhatsApp).
        if len(raw_marks) < 18 and time.perf_counter() < total_deadline:
            active_title = target_windows[0][1] if target_windows else ""
            for nx, ny in _probe_points_grid():
                if time.perf_counter() >= total_deadline:
                    break
                px = int(nx * screen_w / 1000.0)
                py = int(ny * screen_h / 1000.0)
                try:
                    el = uia.ElementFromPoint(uia_mod.tagPOINT(px, py))
                    if el is None:
                        continue
                    if int(el.CurrentProcessId or 0) == own_pid:
                        continue
                    name = str(el.CurrentName or "").strip()
                    if not name:
                        continue
                    ct_id = int(el.CurrentControlType or 0)
                    rect = el.CurrentBoundingRectangle
                    mark = _make_mark_from_rect(name, ct_id, rect, screen_w, screen_h, active_title)
                    if mark is not None:
                        raw_marks.append(mark)
                except Exception:
                    continue

        marks = dedupe_and_number_marks(raw_marks, max_marks=max_marks)
        active_title = target_windows[0][1] if target_windows else ""
        needs_sparse_ocr = len(marks) < 12
        needs_hybrid_ocr = (
            not needs_sparse_ocr
            and is_hybrid_ocr_window(active_title)
            and count_content_pane_marks(marks) < 16
        )
        if (needs_sparse_ocr or needs_hybrid_ocr) and callable(ocr_fallback_fn):
            try:
                ocr_words = ocr_fallback_fn() or []
                if ocr_words:
                    marks = merge_ocr_marks(
                        marks,
                        ocr_words,
                        max_marks=max_marks,
                        group_phrases=True,
                        content_pane_only=needs_hybrid_ocr,
                    )
            except Exception as exc:
                logger.debug("OCR SoM fallback skipped: %s", exc)
        return marks
    except Exception as exc:
        logger.debug("collect_screen_marks failed: %s", exc)
        return []
    finally:
        comtypes.CoUninitialize()
