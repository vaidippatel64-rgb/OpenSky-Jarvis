"""OpenSky-inspired pre-click redraw check, look-barrier truncation, state check, and anti-repeat guard."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_MUTATING_CLICK_TOOLS: frozenset[str] = frozenset(
    {"click_mark", "click_ui_element", "click_screen", "click_text"}
)


def up_to_next_look(steps: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    """Stop before a second mutating click unless a fresh look_at_screen occurs between them.

    Allows click + type/press_key/wait_ms/scroll chains while preventing blind multi-click batches.
    """
    seen_click = False
    for idx, step in enumerate(steps):
        if not isinstance(step, dict):
            continue
        tool = str(step.get("tool") or step.get("action") or "").strip().lower()
        if tool == "look_at_screen":
            seen_click = False
            continue
        if tool in _MUTATING_CLICK_TOOLS:
            if seen_click:
                note = (
                    f"Step {idx + 1} and later were held back. A second click requires a fresh "
                    "look_at_screen after the first click."
                )
                return (steps[:idx], note)
            seen_click = True
    return (list(steps), "")


def check_pre_click_redraw(
    before_img: Image.Image | None,
    after_img: Image.Image | None,
    x_norm: float,
    y_norm: float,
    *,
    box_half_norm: float = 45.0,
    max_mean_diff: float = 14.0,
) -> tuple[bool, float]:
    """Return (stable, mean_diff) comparing grayscale patch around (x_norm, y_norm) right before clicking."""
    if before_img is None or after_img is None:
        return (True, 0.0)
    try:
        tw = min(640, max(64, before_img.width))
        scale = tw / float(max(1, before_img.width))
        th = max(48, int(round(before_img.height * scale)))
        b = np.asarray(before_img.convert("L").resize((tw, th), Image.Resampling.BILINEAR), dtype=np.float32)
        a = np.asarray(after_img.convert("L").resize((tw, th), Image.Resampling.BILINEAR), dtype=np.float32)
        cx = int(round(max(0.0, min(1000.0, x_norm)) * tw / 1000.0))
        cy = int(round(max(0.0, min(1000.0, y_norm)) * th / 1000.0))
        hw = max(6, int(round(box_half_norm * tw / 1000.0)))
        hh = max(6, int(round(box_half_norm * th / 1000.0)))
        x0, x1 = max(0, cx - hw), min(tw, cx + hw)
        y0, y1 = max(0, cy - hh), min(th, cy + hh)
        if x1 <= x0 or y1 <= y0:
            return (True, 0.0)
        mean_diff = float(np.mean(np.abs(a[y0:y1, x0:x1] - b[y0:y1, x0:x1])))
        return (mean_diff <= float(max_mean_diff), mean_diff)
    except Exception as exc:
        logger.debug("check_pre_click_redraw skipped: %s", exc)
        return (True, 0.0)


def expected_control_state(action: str, role: str, current_state: bool | None) -> bool | None:
    """Predict expected UIA boolean state after a plain click on toggle/selection controls."""
    if (action or "").strip().lower() not in ("click", "click_mark", "click_ui_element"):
        return None
    if not isinstance(current_state, bool):
        return None
    clean_role = (role or "").strip().lower()
    if clean_role in ("radio", "radiobutton", "tab", "tabitem"):
        return True
    if clean_role in ("checkbox", "switch", "menuitem"):
        return not current_state
    return None


@dataclass(frozen=True)
class ActionSignature:
    action: str
    window_id: str = ""
    control_id: str = ""
    x: float | None = None
    y: float | None = None
    payload: str = ""


class ActionRepeatGuard:
    """Prevents blindly repeating an identical action after a no-visible-change result."""

    def __init__(self, coord_tolerance_norm: float = 5.0) -> None:
        self._coord_tol = max(1.0, float(coord_tolerance_norm))
        self._no_change_attempts: list[ActionSignature] = []

    def reset(self) -> None:
        self._no_change_attempts.clear()

    @staticmethod
    def build_signature(
        action: str,
        args: dict[str, Any] | None = None,
        *,
        window_id: str = "",
        control_id: str = "",
    ) -> ActionSignature:
        act = (action or "").strip().lower()
        params = args or {}
        if act in _MUTATING_CLICK_TOOLS:
            raw_x = params.get("x")
            raw_y = params.get("y")
            x_val = float(raw_x) if isinstance(raw_x, (int, float)) else None
            y_val = float(raw_y) if isinstance(raw_y, (int, float)) else None
            return ActionSignature(
                action=act,
                window_id=window_id,
                control_id=control_id,
                x=x_val,
                y=y_val,
                payload=str(params.get("expected_name") or params.get("mark_id") or params.get("query") or ""),
            )
        if act == "scroll_screen":
            return ActionSignature(action=act, payload=str(params.get("direction") or "down"))
        return ActionSignature(
            action=act,
            payload=str(params.get("text") or params.get("keys") or params.get("query") or ""),
        )

    def _matches(self, a: ActionSignature, b: ActionSignature) -> bool:
        if a.action != b.action:
            return False
        if a.control_id and b.control_id:
            return a.window_id == b.window_id and a.control_id == b.control_id
        if a.action in _MUTATING_CLICK_TOOLS and a.x is not None and a.y is not None and b.x is not None and b.y is not None:
            return abs(a.x - b.x) < self._coord_tol and abs(a.y - b.y) < self._coord_tol
        return bool(a.payload) and a.payload == b.payload

    def is_blocked_repeat(self, sig: ActionSignature) -> bool:
        return any(self._matches(prev, sig) for prev in self._no_change_attempts)

    def record_attempt(self, sig: ActionSignature, *, changed: bool) -> None:
        if changed:
            self._no_change_attempts.clear()
        else:
            self._no_change_attempts.append(sig)
