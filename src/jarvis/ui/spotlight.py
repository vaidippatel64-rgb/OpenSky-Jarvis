"""Click-through glowing Stark spotlight, circle, arrow & label annotation overlay."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetrics, QGuiApplication, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from jarvis.commands.ui_control import norm_to_screen_pixel
from jarvis.personas import get_persona


class SpotlightOverlay(QWidget):
    """Non-activating, click-through overlay drawing Stark boxes, circles, arrows & callout pills."""

    def __init__(
        self,
        persona: str = "jarvis",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._rgb = get_persona(persona).ripple_rgb
        self._elapsed_ms = 0
        self._duration_ms = 3000
        self._pad_px = 14
        self._active = False
        self._shape = "box"  # box | circle | arrow | platter
        self._label = ""
        self._arrow_from = (0.0, 0.0)
        self._arrow_to = (0.0, 0.0)

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._timer = QTimer(self)
        self._timer.setInterval(24)
        self._timer.timeout.connect(self._tick)

    def stop(self) -> None:
        """Stop spotlight timer and hide overlay cleanly."""
        self._active = False
        self._timer.stop()
        self.hide()

    def clear_annotations(self) -> None:
        """Clear any active spotlight, arrow, circle, or platter overlay."""
        self.stop()

    @property
    def accent_rgb(self) -> tuple[int, int, int]:
        return self._rgb

    def set_persona(self, persona_key: str) -> None:
        self._rgb = get_persona(persona_key).ripple_rgb
        if self._active:
            self.update()

    def show_annotation_normalized(
        self,
        left: float,
        top: float,
        right: float,
        bottom: float,
        *,
        shape: str = "box",
        label: str = "",
        duration_ms: int = 3500,
    ) -> None:
        """Draw a glowing box, circle, or pointing arrow around a normalized 0..1000 target."""
        clean_shape = (shape or "box").strip().lower()
        if clean_shape not in ("box", "circle", "arrow", "platter"):
            clean_shape = "box"
        self._shape = clean_shape
        self._label = " ".join((label or "").strip().split())[:36]

        l_norm = max(0.0, min(1000.0, float(min(left, right))))
        r_norm = max(0.0, min(1000.0, float(max(left, right))))
        t_norm = max(0.0, min(1000.0, float(min(top, bottom))))
        b_norm = max(0.0, min(1000.0, float(max(top, bottom))))

        extra_top = 28 if self._label else 0
        extra_arrow = 44 if clean_shape == "arrow" else 0
        pad_x = self._pad_px + extra_arrow
        pad_top = self._pad_px + extra_top + extra_arrow
        pad_bottom = self._pad_px

        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            geom = screen.geometry()
            px1, py1 = norm_to_screen_pixel(l_norm, t_norm, geom.width(), geom.height())
            px2, py2 = norm_to_screen_pixel(r_norm, b_norm, geom.width(), geom.height())
            box_w = max(36, px2 - px1)
            box_h = max(36, py2 - py1)
            win_w = box_w + pad_x * 2
            win_h = box_h + pad_top + pad_bottom
            cx = (px1 + px2) // 2
            win_x = geom.x() + cx - win_w // 2
            win_y = geom.y() + py1 - pad_top
            self.setGeometry(win_x, win_y, win_w, win_h)
            if clean_shape == "arrow":
                target_x = float(win_w) * 0.5
                target_y = float(pad_top + box_h * 0.25)
                self._arrow_from = (max(12.0, target_x - 42.0), max(12.0, target_y - 42.0))
                self._arrow_to = (target_x, target_y)
        else:
            self.resize(140, 120)
            if clean_shape == "arrow":
                self._arrow_from = (20.0, 20.0)
                self._arrow_to = (70.0, 60.0)

        self._elapsed_ms = 0
        self._duration_ms = max(300, int(duration_ms))
        self._active = True
        self.show()
        self.raise_()
        self._timer.start()
        self.update()

    def show_arrow_normalized(
        self,
        from_x: float,
        from_y: float,
        to_x: float,
        to_y: float,
        *,
        label: str = "",
        duration_ms: int = 3500,
    ) -> None:
        """Draw a glowing Stark arrow from one normalized 0..1000 coordinate to another."""
        fx = max(0.0, min(1000.0, float(from_x)))
        fy = max(0.0, min(1000.0, float(from_y)))
        tx = max(0.0, min(1000.0, float(to_x)))
        ty = max(0.0, min(1000.0, float(to_y)))

        self._shape = "arrow"
        self._label = " ".join((label or "").strip().split())[:36]
        pad = 24
        extra_top = 26 if self._label else 0

        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            geom = screen.geometry()
            px1, py1 = norm_to_screen_pixel(fx, fy, geom.width(), geom.height())
            px2, py2 = norm_to_screen_pixel(tx, ty, geom.width(), geom.height())
            left = min(px1, px2) - pad
            top = min(py1, py2) - pad - extra_top
            right = max(px1, px2) + pad
            bottom = max(py1, py2) + pad
            self.setGeometry(geom.x() + left, geom.y() + top, max(48, right - left), max(48, bottom - top))
            self._arrow_from = (float(px1 - left), float(py1 - top))
            self._arrow_to = (float(px2 - left), float(py2 - top))
        else:
            self.resize(160, 120)
            self._arrow_from = (24.0, 24.0)
            self._arrow_to = (120.0, 90.0)

        self._elapsed_ms = 0
        self._duration_ms = max(300, int(duration_ms))
        self._active = True
        self.show()
        self.raise_()
        self._timer.start()
        self.update()

    def show_box_normalized(
        self,
        left: float,
        top: float,
        right: float,
        bottom: float,
        duration_ms: int = 3000,
    ) -> None:
        """Display glowing corner brackets around a normalized 0..1000 bounding box."""
        self.show_annotation_normalized(
            left,
            top,
            right,
            bottom,
            shape="box",
            label="",
            duration_ms=duration_ms,
        )

    def show_point_normalized(
        self,
        x_norm: float,
        y_norm: float,
        duration_ms: int = 3000,
    ) -> None:
        """Display glowing corner brackets centered on a normalized 0..1000 point."""
        cx = max(0.0, min(1000.0, float(x_norm)))
        cy = max(0.0, min(1000.0, float(y_norm)))
        self.show_box_normalized(
            max(0.0, cx - 25.0),
            max(0.0, cy - 25.0),
            min(1000.0, cx + 25.0),
            min(1000.0, cy + 25.0),
            duration_ms=duration_ms,
        )

    def _tick(self) -> None:
        self._elapsed_ms += 24
        if self._elapsed_ms >= self._duration_ms:
            self._active = False
            self._timer.stop()
            self.hide()
            return
        self.update()

    def _draw_label_pill(self, painter: QPainter, x: float, y: float, r: int, g: int, b: int, alpha: int) -> None:
        if not self._label:
            return
        font = QFont("Segoe UI", 9)
        font.setBold(True)
        painter.setFont(font)
        fm = QFontMetrics(font)
        tw = fm.horizontalAdvance(self._label)
        pw = min(max(60.0, float(tw + 16)), max(60.0, float(self.width() - 12)))
        ph = 22.0
        px = max(6.0, min(float(self.width()) - pw - 6.0, x))
        py = max(4.0, y)
        rect = QRectF(px, py, pw, ph)
        painter.setPen(QPen(QColor(r, g, b, min(240, alpha)), 1.4))
        painter.setBrush(QColor(8, 14, 24, min(230, int(alpha * 0.92))))
        painter.drawRoundedRect(rect, 7.0, 7.0)
        painter.setPen(QColor(240, 250, 255, min(255, alpha)))
        painter.drawText(
            rect.adjusted(8.0, 0.0, -6.0, 0.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            fm.elidedText(self._label, Qt.TextElideMode.ElideRight, int(pw - 14)),
        )

    def _draw_arrow(self, painter: QPainter, r: int, g: int, b: int, alpha: int, glow_alpha: int) -> None:
        fx, fy = self._arrow_from
        tx, ty = self._arrow_to
        dx = tx - fx
        dy = ty - fy
        length = math.hypot(dx, dy)
        if length < 2.0:
            return
        ux, uy = dx / length, dy / length
        head_len = min(18.0, max(10.0, length * 0.35))
        head_w = head_len * 0.55
        bx = tx - ux * head_len
        by = ty - uy * head_len
        px, py = -uy * head_w, ux * head_w

        # Outer glow stroke
        painter.setPen(QPen(QColor(r, g, b, glow_alpha), 6.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(fx, fy), QPointF(bx, by))
        # Core arrow shaft
        painter.setPen(QPen(QColor(r, g, b, alpha), 2.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(fx, fy), QPointF(bx, by))
        # Arrowhead triangle
        head = QPolygonF([QPointF(tx, ty), QPointF(bx + px, by + py), QPointF(bx - px, by - py)])
        painter.setBrush(QColor(r, g, b, alpha))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(head)

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        if not self._active:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        progress = min(1.0, self._elapsed_ms / float(max(1, self._duration_ms)))
        fade = 1.0 if progress < 0.75 else max(0.0, (1.0 - progress) / 0.25)
        pulse = 0.72 + 0.28 * math.sin(self._elapsed_ms * 0.011)
        alpha = int(240 * fade * pulse)
        glow_alpha = int(95 * fade * pulse)
        r, g, b = self._rgb

        top_offset = 28.0 if self._label else 0.0
        margin = 8.0
        rect = QRectF(
            margin,
            margin + top_offset,
            max(12.0, self.width() - margin * 2.0),
            max(12.0, self.height() - margin * 2.0 - top_offset),
        )

        if self._shape == "circle":
            painter.setBrush(QColor(r, g, b, max(0, int(24 * fade * pulse))))
            painter.setPen(QPen(QColor(r, g, b, glow_alpha), 6.0))
            painter.drawEllipse(rect)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(r, g, b, alpha), 3.0))
            painter.drawEllipse(rect)
            self._draw_label_pill(painter, rect.left(), 4.0, r, g, b, alpha)
            painter.end()
            return

        if self._shape == "arrow":
            self._draw_arrow(painter, r, g, b, alpha, glow_alpha)
            self._draw_label_pill(painter, min(self._arrow_from[0], self._arrow_to[0]), 4.0, r, g, b, alpha)
            painter.end()
            return

        if self._shape == "platter":
            painter.setBrush(QColor(r, g, b, max(0, int(52 * fade * pulse))))
            painter.setPen(QPen(QColor(r, g, b, min(220, int(alpha * 0.85))), 2.0))
            painter.drawRoundedRect(rect, 12.0, 12.0)
            self._draw_label_pill(painter, rect.left() + 4.0, 4.0, r, g, b, alpha)
            painter.end()
            return

        # Default Stark corner brackets ("box").
        painter.setBrush(QColor(r, g, b, max(0, int(24 * fade * pulse))))
        painter.setPen(QPen(QColor(r, g, b, glow_alpha), 5.0))
        painter.drawRoundedRect(rect, 6.0, 6.0)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(r, g, b, max(0, int(alpha * 0.65))), 1.5))
        painter.drawRoundedRect(rect, 6.0, 6.0)

        corner = max(10.0, min(22.0, min(rect.width(), rect.height()) * 0.34))
        bracket_pen = QPen(QColor(r, g, b, alpha), 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(bracket_pen)

        left, top, right, bottom = rect.left(), rect.top(), rect.right(), rect.bottom()
        painter.drawLine(int(left), int(top), int(left + corner), int(top))
        painter.drawLine(int(left), int(top), int(left), int(top + corner))
        painter.drawLine(int(right - corner), int(top), int(right), int(top))
        painter.drawLine(int(right), int(top), int(right), int(top + corner))
        painter.drawLine(int(left), int(bottom - corner), int(left), int(bottom))
        painter.drawLine(int(left), int(bottom), int(left + corner), int(bottom))
        painter.drawLine(int(right - corner), int(bottom), int(right), int(bottom))
        painter.drawLine(int(right), int(bottom - corner), int(right), int(bottom))
        self._draw_label_pill(painter, left, 4.0, r, g, b, alpha)
        painter.end()
