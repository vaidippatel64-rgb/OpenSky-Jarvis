"""Animated click-through Stark Ghost Cursor overlay showing where Jarvis aims & clicks."""

from __future__ import annotations

import math
import time
from collections.abc import Callable

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetrics, QGuiApplication, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from jarvis.commands.ui_control import norm_to_screen_pixel
from jarvis.events import AssistantState, StateSnapshot
from jarvis.personas import get_persona

_TIP_OFFSET_X = 14.0
_TIP_OFFSET_Y = 14.0
_GLIDE_MS = 160.0
_PULSE_MS = 420.0
_HOLD_MS = 1400.0
_FADE_MS = 350.0
_ACTION_LABEL_TTL_S = 2.2
_ACTIVE_STATES: frozenset[AssistantState] = frozenset(
    {
        AssistantState.LISTENING,
        AssistantState.FOLLOWUP,
        AssistantState.THINKING,
        AssistantState.SPEAKING,
    }
)
_STATUS_LABELS: dict[AssistantState, str] = {
    AssistantState.LISTENING: "Listening",
    AssistantState.FOLLOWUP: "Listening",
    AssistantState.THINKING: "Thinking...",
    AssistantState.SPEAKING: "Speaking",
}


class JarvisCursorOverlay(QWidget):
    """Non-activating, click-through Stark arrow pointer staying on screen whenever active."""

    def __init__(
        self,
        persona: str = "jarvis",
        home_pos_provider: Callable[[], tuple[float, float]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._width = 296
        self._height = 72
        self._home_pos_provider = home_pos_provider
        self._set_persona_style(persona)

        self._active = False
        self._dry_run = False
        self._has_position = False
        self._cur_px = 0.0
        self._cur_py = 0.0
        self._start_px = 0.0
        self._start_py = 0.0
        self._target_px = 0.0
        self._target_py = 0.0
        self._label = ""
        self._status_label = ""
        self._action_label = ""
        self._action_until = 0.0
        self._phase = "idle"  # idle | glide | hold | standby | fade
        self._phase_start = 0.0
        self._pulse_progress = 1.0
        self._breath = 0.5
        self._opacity = 0.0
        self._fade_start_opacity = 1.0

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFixedSize(self._width, self._height)

        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    def _set_persona_style(self, persona_key: str) -> None:
        profile = get_persona(persona_key)
        self._rgb = profile.primary_rgb
        self._core_rgb = profile.core_rgb
        short_map = {
            "jarvis": "JARVIS",
            "ultron": "ULTRON",
            "friday": "F.R.I.D.A.Y.",
            "coach": "COACH",
        }
        self._tag = short_map.get(profile.key, profile.display_name.upper()[:10])

    def set_persona(self, persona_key: str) -> None:
        self._set_persona_style(persona_key)
        if self.isVisible():
            self.update()

    def set_dry_run(self, enabled: bool) -> None:
        self._dry_run = bool(enabled)
        if self.isVisible():
            self.update()

    def _position_for_tip(self, tip_x: float, tip_y: float) -> None:
        self.move(int(round(tip_x - _TIP_OFFSET_X)), int(round(tip_y - _TIP_OFFSET_Y)))

    def _resolve_home_position(self) -> tuple[float, float]:
        screen = QGuiApplication.primaryScreen()
        if self._home_pos_provider is not None:
            try:
                hx_raw, hy_raw = self._home_pos_provider()
                hx, hy = float(hx_raw), float(hy_raw)
                if math.isfinite(hx) and math.isfinite(hy):
                    target_screen = (
                        QGuiApplication.screenAt(QPoint(int(round(hx)), int(round(hy))))
                        or screen
                    )
                    if target_screen is not None:
                        g = target_screen.geometry()
                        min_x = float(g.x() + 24)
                        max_x = max(min_x, float(g.right() - (self._width - _TIP_OFFSET_X)))
                        min_y = float(g.y() + 24)
                        max_y = max(min_y, float(g.bottom() - (self._height - _TIP_OFFSET_Y)))
                        hx = max(min_x, min(max_x, hx))
                        hy = max(min_y, min(max_y, hy))
                    return (hx, hy)
            except Exception:
                pass
        if screen is not None:
            g = screen.geometry()
            return (float(g.x() + g.width() * 0.72), float(g.y() + g.height() * 0.42))
        return (500.0, 400.0)

    def set_active(self, active: bool, status_label: str = "") -> None:
        self._active = bool(active)
        self._status_label = (status_label or "").strip()
        if self._active:
            if self._action_label and time.monotonic() >= self._action_until:
                self._action_label = ""
            if not self._has_position:
                hx, hy = self._resolve_home_position()
                self._cur_px = hx
                self._cur_py = hy
                self._target_px = hx
                self._target_py = hy
                self._has_position = True
            self._opacity = 1.0
            self._label = self._action_label or self._status_label
            if self._phase in ("idle", "fade"):
                self._phase = "standby"
                self._phase_start = time.monotonic()
            self._position_for_tip(self._cur_px, self._cur_py)
            self.show()
            self.raise_()
            if not self._timer.isActive():
                self._timer.start()
            self.update()
        else:
            if self.isVisible() and self._phase not in ("idle", "fade"):
                self._fade_start_opacity = max(0.0, min(1.0, self._opacity))
                self._phase = "fade"
                self._phase_start = time.monotonic()
                if not self._timer.isActive():
                    self._timer.start()

    def stop(self) -> None:
        """Stop animation timer and hide overlay cleanly (safe for shutdown)."""
        self._active = False
        self._phase = "idle"
        self._opacity = 0.0
        self._timer.stop()
        self.hide()

    def hideEvent(self, event) -> None:  # type: ignore[override]
        self._timer.stop()
        if not self._active:
            self._phase = "idle"
        super().hideEvent(event)

    def set_snapshot(self, snapshot: StateSnapshot) -> None:
        is_active = snapshot.state in _ACTIVE_STATES
        self.set_active(is_active, status_label=_STATUS_LABELS.get(snapshot.state, ""))

    def move_and_click_normalized(self, x_norm: float, y_norm: float, label: str = "") -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            geom = screen.geometry()
            px, py = norm_to_screen_pixel(x_norm, y_norm, geom.width(), geom.height())
            tx = float(geom.x() + px)
            ty = float(geom.y() + py)
        else:
            tx = float(x_norm)
            ty = float(y_norm)

        if self.isVisible() and self._phase != "idle":
            self._start_px = self._cur_px
            self._start_py = self._cur_py
        else:
            self._start_px = tx - 48.0
            self._start_py = ty - 36.0
            self._cur_px = self._start_px
            self._cur_py = self._start_py

        self._has_position = True
        self._target_px = tx
        self._target_py = ty
        clean_lbl = " ".join((label or "").strip().split())
        self._action_label = clean_lbl[:26] if clean_lbl else ""
        self._action_until = time.monotonic() + _ACTION_LABEL_TTL_S
        self._label = self._action_label or self._status_label
        self._phase = "glide"
        self._phase_start = time.monotonic()
        self._pulse_progress = 0.0
        self._opacity = 1.0

        self._position_for_tip(self._cur_px, self._cur_py)
        self.show()
        self.raise_()
        if not self._timer.isActive():
            self._timer.start()
        self.update()

    def _tick(self) -> None:
        now = time.monotonic()
        elapsed_ms = (now - self._phase_start) * 1000.0
        if self._action_label and now >= self._action_until:
            self._action_label = ""
        self._label = self._action_label or self._status_label

        if self._phase == "glide":
            t = min(1.0, elapsed_ms / _GLIDE_MS)
            eased = 1.0 - math.pow(1.0 - t, 3.0)
            self._cur_px = self._start_px + (self._target_px - self._start_px) * eased
            self._cur_py = self._start_py + (self._target_py - self._start_py) * eased
            self._position_for_tip(self._cur_px, self._cur_py)
            if t >= 1.0:
                self._phase = "hold"
                self._phase_start = now
                self._pulse_progress = 0.0
        elif self._phase == "hold":
            self._pulse_progress = min(1.0, elapsed_ms / _PULSE_MS)
            if self._active and elapsed_ms >= _PULSE_MS:
                self._phase = "standby"
                self._phase_start = now
            elif not self._active and elapsed_ms >= _HOLD_MS:
                self._fade_start_opacity = max(0.0, min(1.0, self._opacity))
                self._phase = "fade"
                self._phase_start = now
        elif self._phase == "standby":
            if not self._active:
                self._fade_start_opacity = max(0.0, min(1.0, self._opacity))
                self._phase = "fade"
                self._phase_start = now
            else:
                self._opacity = 0.94
                self._breath = 0.5 + 0.5 * math.sin(now * 3.0)
        elif self._phase == "fade":
            t = min(1.0, elapsed_ms / _FADE_MS)
            self._opacity = max(0.0, self._fade_start_opacity * (1.0 - t))
            if t >= 1.0:
                self._phase = "idle"
                self._opacity = 0.0
                self._timer.stop()
                self.hide()
                return
        self.update()

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        if self._opacity <= 0.01:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setOpacity(self._opacity)

        r, g, b = self._rgb
        cr, cg, cb = self._core_rgb

        # Arrival click pulse ring or subtle standby breathing halo around pointer tip.
        if self._phase == "standby":
            radius = 7.0 + self._breath * 4.5
            alpha = int(55 + self._breath * 65)
            painter.setPen(QPen(QColor(r, g, b, alpha), 1.4))
            painter.setBrush(QColor(r, g, b, max(0, alpha // 5)))
            painter.drawEllipse(
                QRectF(
                    _TIP_OFFSET_X - radius,
                    _TIP_OFFSET_Y - radius,
                    radius * 2.0,
                    radius * 2.0,
                )
            )
        elif self._phase in ("hold", "fade") and self._pulse_progress < 1.0:
            radius = 5.0 + self._pulse_progress * 18.0
            alpha = int((1.0 - self._pulse_progress) * 220)
            painter.setPen(QPen(QColor(r, g, b, alpha), 2.2))
            painter.setBrush(QColor(r, g, b, max(0, alpha // 5)))
            painter.drawEllipse(
                QRectF(
                    _TIP_OFFSET_X - radius,
                    _TIP_OFFSET_Y - radius,
                    radius * 2.0,
                    radius * 2.0,
                )
            )

        # Glowing Stark triangular arrow pointer with dark high-contrast outline.
        arrow = QPolygonF(
            [
                QPointF(_TIP_OFFSET_X, _TIP_OFFSET_Y),
                QPointF(_TIP_OFFSET_X + 2.0, _TIP_OFFSET_Y + 21.0),
                QPointF(_TIP_OFFSET_X + 7.5, _TIP_OFFSET_Y + 15.5),
                QPointF(_TIP_OFFSET_X + 16.0, _TIP_OFFSET_Y + 14.0),
            ]
        )
        painter.setPen(QPen(QColor(8, 12, 18, 240), 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.setBrush(QColor(r, g, b, 240))
        painter.drawPolygon(arrow)

        painter.setPen(QPen(QColor(cr, cg, cb, 230), 1.1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolygon(arrow)

        # Compact micro-pill showing persona tag + active/target label.
        pill_label = self._action_label or self._status_label or self._label
        if self._dry_run:
            pill_text = f"{self._tag} • DRY-RUN • {pill_label}" if pill_label else f"{self._tag} • DRY-RUN"
        else:
            pill_text = f"{self._tag} • {pill_label}" if pill_label else self._tag
        font = QFont("Segoe UI", 8)
        font.setBold(True)
        painter.setFont(font)
        fm = QFontMetrics(font)
        text_w = fm.horizontalAdvance(pill_text)
        pill_w = min(self._width - 36, max(54, text_w + 16))
        pill_h = 21.0
        pill_x = _TIP_OFFSET_X + 18.0
        pill_y = _TIP_OFFSET_Y + 18.0
        pill_rect = QRectF(pill_x, pill_y, float(pill_w), pill_h)

        if self._dry_run:
            painter.setPen(QPen(QColor(255, 190, 50, 235), 1.6))
        else:
            painter.setPen(QPen(QColor(r, g, b, 210), 1.2))
        painter.setBrush(QColor(10, 14, 22, 220))
        painter.drawRoundedRect(pill_rect, 7.0, 7.0)

        painter.setPen(QColor(cr, cg, cb, 250))
        painter.drawText(
            pill_rect.adjusted(8.0, 0.0, -6.0, 0.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            fm.elidedText(pill_text, Qt.TextElideMode.ElideRight, int(pill_w - 14)),
        )
        painter.end()
