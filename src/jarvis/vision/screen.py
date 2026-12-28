"""In-memory JPEG screen capture and look_at_screen command plugin."""

from __future__ import annotations

import io
import re
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageGrab

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)

_LOOK_SCREEN_RE = re.compile(
    r"^(?:look\s+at\s+(?:my\s+|the\s+)?screen|what(?:'s| is)\s+on\s+(?:my\s+|the\s+)?screen|can\s+you\s+see\s+(?:my\s+|the\s+)?screen|describe\s+(?:my\s+|the\s+)?screen)$"
)


def _load_overlay_font(size: int = 12) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _mark_box_color(control_type: str) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Return (border_rgba, text_rgba) color-coded by UI control role."""
    ct = (control_type or "").lower()
    if ct in ("edit", "combobox"):
        return ((255, 195, 0, 235), (15, 15, 15, 255))  # Amber for inputs
    if ct in ("listitem", "dataitem", "treeitem"):
        return ((60, 240, 120, 235), (10, 20, 10, 255))  # Lime for list/chat/folder rows
    return ((0, 235, 255, 235), (10, 15, 20, 255))  # Cyan for buttons/menus/tabs


def annotate_screen_grid(
    img: Image.Image,
    *,
    show_grid: bool = True,
    last_click: tuple[float, float] | None = None,
    user_cursor: tuple[float, float] | None = None,
    marks: list[Any] | None = None,
    taskbar_top_norm: int | None = 944,
) -> Image.Image:
    """Overlay 4-edge 0..1000 grid, taskbar danger zone, Set-of-Mark badges, cursor, and last-click."""
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_overlay_font(12)
    badge_font = _load_overlay_font(11)
    w, h = base.size

    if show_grid and w > 40 and h > 40:
        minor_color = (0, 220, 255, 22)
        grid_color = (0, 230, 255, 58)
        pill_bg = (0, 0, 0, 175)
        text_color = (220, 250, 255, 240)

        # Ultra-faint 50-unit minor grid lines.
        for norm in range(50, 1000, 100):
            px = int(round(norm * w / 1000.0))
            py = int(round(norm * h / 1000.0))
            draw.line([(px, 0), (px, h)], fill=minor_color, width=1)
            draw.line([(0, py), (w, py)], fill=minor_color, width=1)

        # Major 100-unit grid lines + dark-pill labels on ALL 4 edges.
        bottom_label_y = h - 20
        if taskbar_top_norm is not None and 850 < taskbar_top_norm < 995:
            bottom_label_y = max(24, int(round(taskbar_top_norm * h / 1000.0)) - 20)

        for norm in range(100, 1000, 100):
            px = int(round(norm * w / 1000.0))
            py = int(round(norm * h / 1000.0))
            draw.line([(px, 0), (px, h)], fill=grid_color, width=1)
            draw.line([(0, py), (w, py)], fill=grid_color, width=1)

            label = str(norm)
            bbox = draw.textbbox((0, 0), label, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]

            # Top & bottom X labels.
            tx = max(2, min(w - tw - 6, px - tw // 2))
            draw.rectangle([tx - 2, 2, tx + tw + 4, 2 + th + 4], fill=pill_bg)
            draw.text((tx + 1, 3), label, font=font, fill=text_color)
            draw.rectangle([tx - 2, bottom_label_y, tx + tw + 4, bottom_label_y + th + 4], fill=pill_bg)
            draw.text((tx + 1, bottom_label_y + 1), label, font=font, fill=text_color)

            # Left & right Y labels.
            ty = max(20, min(h - th - 6, py - th // 2))
            draw.rectangle([2, ty - 2, 2 + tw + 6, ty + th + 4], fill=pill_bg)
            draw.text((5, ty - 1), label, font=font, fill=text_color)
            rx = w - tw - 8
            draw.rectangle([rx - 2, ty - 2, rx + tw + 6, ty + th + 4], fill=pill_bg)
            draw.text((rx + 1, ty - 1), label, font=font, fill=text_color)

        # Translucent red danger strip marking the Windows taskbar.
        if taskbar_top_norm is not None and 850 < taskbar_top_norm < 995:
            tb_y = int(round(taskbar_top_norm * h / 1000.0))
            draw.rectangle([0, tb_y, w, h], fill=(220, 30, 60, 42))
            draw.line([(0, tb_y), (w, tb_y)], fill=(255, 65, 95, 200), width=2)
            warn = "TASKBAR (avoid for app inputs)"
            wb = draw.textbbox((0, 0), warn, font=badge_font)
            ww, wh = wb[2] - wb[0], wb[3] - wb[1]
            wx = max(6, w - ww - 14)
            wy = max(tb_y + 3, min(h - wh - 4, tb_y + (h - tb_y - wh) // 2))
            draw.rectangle([wx - 4, wy - 2, wx + ww + 4, wy + wh + 2], fill=(120, 10, 25, 210))
            draw.text((wx, wy), warn, font=badge_font, fill=(255, 230, 235, 255))

    # Draw color-coded Set-of-Mark numbered target boxes & badges.
    if marks:
        placed_badges: list[tuple[int, int, int, int]] = []
        for m in marks:
            try:
                ml = int(round(max(0, min(1000, m.left)) * w / 1000.0))
                mt = int(round(max(0, min(1000, m.top)) * h / 1000.0))
                mr = int(round(max(0, min(1000, m.right)) * w / 1000.0))
                mb = int(round(max(0, min(1000, m.bottom)) * h / 1000.0))
                badge_text = str(m.id)
                border_col, fg_col = _mark_box_color(getattr(m, "control_type", ""))
            except Exception:
                continue
            if mr <= ml + 2 or mb <= mt + 2:
                continue
            draw.rectangle([ml, mt, mr, mb], outline=border_col, width=1)
            bb = draw.textbbox((0, 0), badge_text, font=badge_font)
            bw, bh = bb[2] - bb[0], bb[3] - bb[1]
            bx = max(1, min(w - bw - 6, ml))
            by = max(1, min(h - bh - 5, mt))
            for ox, oy, ox2, oy2 in placed_badges:
                if bx < ox2 and bx + bw + 5 > ox and by < oy2 and by + bh + 4 > oy:
                    bx = min(w - bw - 6, ox2 + 2)
            placed_badges.append((bx, by, bx + bw + 5, by + bh + 4))
            draw.rectangle([bx, by, bx + bw + 5, by + bh + 3], fill=border_col)
            draw.text((bx + 2, by + 1), badge_text, font=badge_font, fill=fg_col)

    if last_click is not None:
        cx_norm = max(0.0, min(1000.0, float(last_click[0])))
        cy_norm = max(0.0, min(1000.0, float(last_click[1])))
        px = int(round(cx_norm * w / 1000.0))
        py = int(round(cy_norm * h / 1000.0))
        marker_color = (255, 40, 120, 235)
        r = 16
        arm = 24

        draw.ellipse([px - r, py - r, px + r, py + r], outline=marker_color, width=3)
        draw.line([(px - arm, py), (px + arm, py)], fill=marker_color, width=2)
        draw.line([(px, py - arm), (px, py + arm)], fill=marker_color, width=2)
        draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=marker_color)

        click_label = f"CLICK ({round(cx_norm)},{round(cy_norm)})"
        bbox = draw.textbbox((0, 0), click_label, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        lx = px + 20 if px + 20 + tw + 8 < w else max(4, px - tw - 26)
        ly = max(4, min(h - th - 8, py - th // 2 - 2))
        draw.rectangle([lx - 3, ly - 2, lx + tw + 5, ly + th + 4], fill=(15, 0, 10, 215))
        draw.rectangle([lx - 3, ly - 2, lx + tw + 5, ly + th + 4], outline=marker_color, width=1)
        draw.text((lx + 1, ly), click_label, font=font, fill=(255, 220, 235, 255))

    if user_cursor is not None:
        ux_norm = max(0.0, min(1000.0, float(user_cursor[0])))
        uy_norm = max(0.0, min(1000.0, float(user_cursor[1])))
        ux = int(round(ux_norm * w / 1000.0))
        uy = int(round(uy_norm * h / 1000.0))
        cur_color = (40, 255, 130, 240)
        d = 12
        arm = 20
        diamond = [(ux, uy - d), (ux + d, uy), (ux, uy + d), (ux - d, uy)]
        draw.polygon(diamond, outline=cur_color, fill=(40, 255, 130, 48))
        draw.line([(ux - arm, uy), (ux + arm, uy)], fill=cur_color, width=2)
        draw.line([(ux, uy - arm), (ux, uy + arm)], fill=cur_color, width=2)
        draw.ellipse([ux - 3, uy - 3, ux + 3, uy + 3], fill=cur_color)

        cur_label = f"CURSOR ({round(ux_norm)},{round(uy_norm)})"
        cb = draw.textbbox((0, 0), cur_label, font=font)
        cw, ch = cb[2] - cb[0], cb[3] - cb[1]
        clx = ux + 18 if ux + 18 + cw + 8 < w else max(4, ux - cw - 24)
        cly = max(4, min(h - ch - 8, uy - ch - 12 if uy - ch - 12 >= 4 else uy + 14))
        draw.rectangle([clx - 3, cly - 2, clx + cw + 5, cly + ch + 4], fill=(0, 22, 10, 220))
        draw.rectangle([clx - 3, cly - 2, clx + cw + 5, cly + ch + 4], outline=cur_color, width=1)
        draw.text((clx + 1, cly), cur_label, font=font, fill=(215, 255, 230, 255))

    return Image.alpha_composite(base, overlay).convert("RGB")


class ScreenDeltaDetector:
    """Detects meaningful visual changes between frames to save Gemini Live video tokens."""

    def __init__(self, threshold: float = 3.2, heartbeat_seconds: float = 12.0) -> None:
        self._threshold = max(0.0, float(threshold))
        self._heartbeat_seconds = max(0.5, float(heartbeat_seconds))
        self._prev_frame: np.ndarray | None = None
        self._last_sent_ts: float = 0.0

    def reset(self) -> None:
        self._prev_frame = None
        self._last_sent_ts = 0.0

    def _downsample(self, img: Image.Image) -> np.ndarray:
        resampler = getattr(Image, "Resampling", Image).BILINEAR
        small = img.convert("L").resize((160, 90), resampler)
        return np.asarray(small, dtype=np.float32)

    def should_send(self, img: Image.Image, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else float(now)
        cur = self._downsample(img)
        if self._prev_frame is None or (ts - self._last_sent_ts) >= self._heartbeat_seconds:
            self._prev_frame = cur
            self._last_sent_ts = ts
            return True
        diff = float(np.mean(np.abs(cur - self._prev_frame)))
        if diff >= self._threshold:
            self._prev_frame = cur
            self._last_sent_ts = ts
            return True
        return False


def capture_screen_jpeg(
    max_width: int = 1280,
    quality: int = 75,
    grab_fn: Callable[[], Image.Image] = ImageGrab.grab,
    *,
    grid_overlay: bool = False,
    last_click: tuple[float, float] | None = None,
    user_cursor: tuple[float, float] | None = None,
    marks: list[Any] | None = None,
    taskbar_top_norm: int | None = 944,
    raw_image: Image.Image | None = None,
) -> bytes:
    """Capture the primary screen, resize if wider than max_width, and return JPEG bytes."""
    img = raw_image if raw_image is not None else grab_fn()
    if img.mode != "RGB":
        img = img.convert("RGB")
    if img.width > max_width and max_width > 0:
        ratio = max_width / float(img.width)
        new_height = max(1, int(round(img.height * ratio)))
        resampler = getattr(Image, "Resampling", Image).LANCZOS
        img = img.resize((max_width, new_height), resampler)
    if grid_overlay or last_click is not None or user_cursor is not None or marks:
        img = annotate_screen_grid(
            img,
            show_grid=grid_overlay,
            last_click=last_click,
            user_cursor=user_cursor,
            marks=marks,
            taskbar_top_norm=taskbar_top_norm if grid_overlay else None,
        )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality), optimize=True)
    return buf.getvalue()


class LookAtScreenPlugin(CommandPlugin):
    """Captures the current screen so Gemini 4 Live can see and discuss it."""

    def __init__(self) -> None:
        self._spec = CommandSpec(
            name="look_at_screen",
            description="Capture a fresh screenshot of the user's screen so you can see what is displayed.",
            risk=RiskLevel.SAFE,
            parameters={},
            examples=["look at my screen", "what's on my screen", "can you see my screen"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [CommandPattern(regex=_LOOK_SCREEN_RE, extractor=lambda _m: {})]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        return CommandResult(
            success=False,
            spoken_response=(
                "Live screen vision is available in Gemini 4 Live mode, sir. "
                "Add a GEMINI_API_KEY and switch modes from the tray menu."
            ),
        )
