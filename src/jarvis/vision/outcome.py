"""OpenSky-inspired action outcome verification (scroll motion & UIA target re-check)."""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def _to_gray_array(img: Image.Image, target_size: tuple[int, int] | None = None) -> np.ndarray:
    gray = img.convert("L")
    if target_size is not None and gray.size != target_size:
        gray = gray.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)
    return arr


def _strip_moved(
    before: np.ndarray,
    after: np.ndarray,
    cx: int,
    cy: int,
    direction: str,
) -> bool:
    h, w = before.shape
    if h < 32 or w < 32:
        return False

    strip_half_w = max(8, w // 24)
    x0 = max(0, cx - strip_half_w)
    x1 = min(w, cx + strip_half_w)
    if x1 - x0 < 6:
        return False

    # Exclude top chrome and bottom taskbar slightly when sampling vertical window.
    y0 = max(0, cy - int(h * 0.36))
    y1 = min(h, cy + int(h * 0.36))
    if y1 - y0 < 36:
        y0, y1 = 0, h

    b_strip = before[y0:y1, x0:x1]
    a_strip = after[y0:y1, x0:x1]
    sh = b_strip.shape[0]
    if sh < 28:
        return False

    # Require meaningful visual change (filters identical frames & tiny blinking carets).
    diff = np.abs(a_strip - b_strip)
    zero_err = float(np.mean(diff))
    changed_ratio = float(np.mean(diff > 6.0))
    if zero_err < 1.2 or changed_ratio < 0.03:
        return False

    # Reject completely uniform strips.
    if float(np.std(b_strip)) < 3.0 and float(np.std(a_strip)) < 3.0:
        return False

    max_shift = max(4, min(int(sh * 0.65), 140))
    best_err = zero_err
    best_shift = 0
    step = 1 if max_shift <= 48 else 2

    # When scrolling down, screen content moves UP: after[y] ≈ before[y + shift] (shift > 0).
    # When scrolling up, screen content moves DOWN: after[y] ≈ before[y - shift] (shift < 0).
    if direction.strip().lower() == "up":
        shifts = range(-max_shift, -1, step)
    else:
        shifts = range(2, max_shift + 1, step)

    for shift in shifts:
        if shift > 0:
            err = float(np.mean(np.abs(a_strip[: sh - shift] - b_strip[shift:])))
        else:
            s = -shift
            err = float(np.mean(np.abs(a_strip[s:] - b_strip[: sh - s])))
        if err < best_err:
            best_err = err
            best_shift = shift

    if best_shift == 0:
        return False

    # Genuine scroll produces a clearly better row-shifted match than zero shift.
    return best_err <= zero_err * 0.72 and (zero_err - best_err) >= 1.0


def scroll_moved(
    before_img: Image.Image | None,
    after_img: Image.Image | None,
    *,
    x_norm: float = 500.0,
    y_norm: float = 500.0,
    direction: str = "down",
) -> bool:
    """Return True if pixels near the cursor genuinely shifted in the scroll direction."""
    if before_img is None or after_img is None:
        return False
    try:
        # Downscale cleanly for fast (<10 ms) deterministic matching.
        tw = min(480, max(64, before_img.width))
        scale = tw / float(max(1, before_img.width))
        th = max(48, int(round(before_img.height * scale)))
        before = _to_gray_array(before_img, (tw, th))
        after = _to_gray_array(after_img, (tw, th))
    except Exception as exc:
        logger.debug("scroll_moved image conversion skipped: %s", exc)
        return False

    cx = max(0, min(before.shape[1] - 1, int(round(max(0.0, min(1000.0, x_norm)) * before.shape[1] / 1000.0))))
    cy = max(0, min(before.shape[0] - 1, int(round(max(0.0, min(1000.0, y_norm)) * before.shape[0] / 1000.0))))

    if _strip_moved(before, after, cx, cy, direction):
        return True
    mid_x = before.shape[1] // 2
    if abs(cx - mid_x) > before.shape[1] // 8:
        if _strip_moved(before, after, mid_x, cy, direction):
            return True
    return False


def verify_mark_target(
    locator: Any,
    mark: Any,
    *,
    max_drift_norm: float = 35.0,
) -> tuple[bool, str]:
    """Re-verify a non-OCR Set-of-Mark target via UIA right before clicking."""
    if locator is None or mark is None:
        return (True, "skipped")
    ctype = str(getattr(mark, "control_type", "") or "").strip().lower()
    if ctype == "ocrtext":
        return (True, "skipped")
    name = str(getattr(mark, "name", "") or "").strip()
    if not name:
        return (True, "skipped")
    window = str(getattr(mark, "window_title", "") or "").strip()
    try:
        hits = locator.find_elements(
            query=name,
            window=window,
            max_results=3,
            fast_first=True,
        )
    except TypeError:
        try:
            hits = locator.find_elements(query=name, window=window, max_results=3)
        except Exception as exc:
            logger.debug("verify_mark_target skipped (%s)", exc)
            return (True, "skipped")
    except Exception as exc:
        logger.debug("verify_mark_target skipped (%s)", exc)
        return (True, "skipped")

    if not hits:
        return (False, f"target '{name}' is no longer visible in UI tree")

    mx = float(getattr(mark, "x", 0.0))
    my = float(getattr(mark, "y", 0.0))
    best_dist = min(
        math.hypot(float(getattr(h, "x", 0.0)) - mx, float(getattr(h, "y", 0.0)) - my)
        for h in hits
    )
    if best_dist <= max_drift_norm:
        return (True, "verified")
    return (False, f"target '{name}' moved {round(best_dist)} units since snapshot")
