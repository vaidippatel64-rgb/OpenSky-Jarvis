"""Frameless, translucent, always-on-top glowing Arc-Reactor orb widget."""

from __future__ import annotations

import math

from PySide6.QtCore import QPoint, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QGuiApplication,
    QMouseEvent,
    QPainter,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QMenu, QWidget

from jarvis.events import AssistantState, StateSnapshot
from jarvis.personas import get_persona


def clamp_to_available_geometry(
    pos: tuple[int, int] | None,
    widget_size: tuple[int, int],
    screen_rects: list[tuple[int, int, int, int]],
    margin: int = 28,
) -> tuple[int, int]:
    """Place the orb bottom-right on first launch or clamp saved coords on-screen."""
    w, h = widget_size
    if not screen_rects:
        return pos if pos is not None else (margin, margin)

    primary_x, primary_y, primary_w, primary_h = screen_rects[0]
    if pos is None:
        return (primary_x + primary_w - w - margin, primary_y + primary_h - h - margin)

    x, y = pos
    cx, cy = x + w // 2, y + h // 2

    # If the orb center already lies inside any active screen rect, clamp within that screen.
    target = screen_rects[0]
    for rect in screen_rects:
        rx, ry, rw, rh = rect
        if rx <= cx <= rx + rw and ry <= cy <= ry + rh:
            target = rect
            break

    tx, ty, tw, th = target
    clamped_x = max(tx, min(x, tx + tw - w))
    clamped_y = max(ty, min(y, ty + th - h))
    return (int(clamped_x), int(clamped_y))


class JarvisOrbWidget(QWidget):
    """Pure glowing Arc-Reactor orb — zero text labels or popups on screen."""

    orb_clicked = Signal()
    position_changed = Signal(int, int)
    pause_requested = Signal()
    mute_requested = Signal()
    persona_toggle_requested = Signal(str)
    reset_position_requested = Signal()
    quit_requested = Signal()

    def __init__(
        self,
        orb_size: int = 72,
        initial_position: tuple[int, int] | None = None,
        persona: str = "jarvis",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._orb_size = max(48, int(orb_size))
        self._canvas_size = self._orb_size + 44
        self._state = AssistantState.IDLE
        self._persona = get_persona(persona)
        self._overdrive = False
        self._confirm_mode = False
        self._muted = False
        self._target_level = 0.0
        self._display_level = 0.0
        self._phase = 0.0
        self._error_flash = 0.0
        self._drag_origin_global: QPoint | None = None
        self._drag_start_window: QPoint | None = None
        self._dragging = False

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedSize(self._canvas_size, self._canvas_size)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self.apply_clamped_position(initial_position)

        self._timer = QTimer(self)
        self._timer.setInterval(16)  # ~60 fps
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    def stop(self) -> None:
        """Stop animation timer and hide orb cleanly."""
        self._timer.stop()
        self.hide()

    def apply_clamped_position(self, pos: tuple[int, int] | None) -> None:
        screens = [
            (g.x(), g.y(), g.width(), g.height())
            for s in QGuiApplication.screens()
            if (g := s.availableGeometry()) is not None
        ]
        x, y = clamp_to_available_geometry(pos, (self.width(), self.height()), screens)
        self.move(x, y)

    def set_snapshot(self, snapshot: StateSnapshot) -> None:
        self._state = snapshot.state
        self._confirm_mode = snapshot.pending_confirmation is not None
        self._muted = snapshot.muted
        if self._state == AssistantState.ERROR:
            self._error_flash = 1.0
        if self._state == AssistantState.PAUSED:
            self._timer.setInterval(250)  # 4 fps idle power saving
        else:
            self._timer.setInterval(16)  # 60 fps smooth animation
        self.update()

    def set_persona(self, persona_key: str) -> None:
        self._persona = get_persona(persona_key)
        self.update()

    def set_overdrive(self, enabled: bool) -> None:
        self._overdrive = bool(enabled)
        self.update()

    def set_audio_level(self, level: float) -> None:
        self._target_level = max(0.0, min(1.0, float(level)))

    def _tick(self) -> None:
        dt = self._timer.interval() / 1000.0
        persona_boost = 1.75 if self._overdrive else (1.25 if self._persona.key == "ultron" else 1.0)
        speed_mult = {
            AssistantState.IDLE: 1.0,
            AssistantState.LISTENING: 2.2,
            AssistantState.FOLLOWUP: 1.8,
            AssistantState.THINKING: 3.4,
            AssistantState.SPEAKING: 2.6,
            AssistantState.PAUSED: 0.15,
            AssistantState.ERROR: 2.8,
        }.get(self._state, 1.0) * persona_boost
        self._phase += dt * speed_mult
        # Smooth audio meter decay for fluid pulse animation.
        if self._target_level > self._display_level:
            self._display_level += (self._target_level - self._display_level) * 0.45
        else:
            self._display_level += (self._target_level - self._display_level) * 0.18
        if self._error_flash > 0.0:
            self._error_flash = max(0.0, self._error_flash - dt * 1.4)
        self.update()

    def _palette(self) -> tuple[QColor, QColor, QColor]:
        if self._state == AssistantState.PAUSED:
            return (
                QColor(110, 128, 145),
                QColor(70, 84, 98),
                QColor(145, 160, 175),
            )
        if self._state == AssistantState.ERROR or self._error_flash > 0.2:
            return (
                QColor(255, 86, 86),
                QColor(220, 48, 48),
                QColor(255, 190, 190),
            )
        if self._overdrive:
            return (
                QColor(235, 32, 48),
                QColor(160, 12, 24),
                QColor(255, 220, 220),
            )
        p = QColor(*self._persona.primary_rgb)
        s = QColor(*self._persona.secondary_rgb)
        c = QColor(*self._persona.core_rgb)
        if self._state == AssistantState.THINKING:
            return (p, QColor(255, 196, 72), c)
        if self._state == AssistantState.FOLLOWUP and self._confirm_mode:
            return (QColor(255, 196, 72), p, QColor(255, 244, 204))
        if self._state == AssistantState.SPEAKING:
            return (p.lighter(115), c, QColor(255, 250, 248) if self._persona.key == "ultron" else QColor(240, 253, 255))
        if self._state == AssistantState.LISTENING:
            return (p.lighter(120), s.lighter(120), c)
        return (p, s, c)

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        cx = self.width() / 2.0
        cy = self.height() / 2.0
        base_r = self._orb_size / 2.0

        breath = 0.5 + 0.5 * math.sin(self._phase * 1.6)
        reactive = self._display_level * 8.0
        primary, secondary, core_color = self._palette()

        # 1. Soft radial bloom halo
        bloom_r = base_r + 16.0 + breath * 4.0 + reactive
        bloom = QRadialGradient(cx, cy, bloom_r)
        glow_alpha = 40 if self._state == AssistantState.PAUSED else int(95 + breath * 40 + self._display_level * 85)
        bloom.setColorAt(0.0, QColor(primary.red(), primary.green(), primary.blue(), min(220, glow_alpha)))
        bloom.setColorAt(0.55, QColor(primary.red(), primary.green(), primary.blue(), min(140, glow_alpha // 2)))
        bloom.setColorAt(1.0, QColor(primary.red(), primary.green(), primary.blue(), 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bloom)
        painter.drawEllipse(QRectF(cx - bloom_r, cy - bloom_r, bloom_r * 2, bloom_r * 2))

        # 2. Dark translucent glass housing
        housing_r = base_r - 1.0
        painter.setBrush(QColor(8, 16, 26, 205))
        painter.setPen(QPen(QColor(primary.red(), primary.green(), primary.blue(), 120), 1.5))
        painter.drawEllipse(QRectF(cx - housing_r, cy - housing_r, housing_r * 2, housing_r * 2))

        # 3. Outer segmented rotating ring
        outer_r = base_r - 5.5 + reactive * 0.25
        outer_rect = QRectF(cx - outer_r, cy - outer_r, outer_r * 2, outer_r * 2)
        outer_pen = QPen(QColor(primary.red(), primary.green(), primary.blue(), 220), 3.0)
        outer_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(outer_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        angle_deg = (self._phase * 45.0) % 360.0
        for i in range(3):
            start_angle = int((angle_deg + i * 120.0) * 16)
            span_angle = int(78.0 * 16)
            painter.drawArc(outer_rect, start_angle, span_angle)

        # 4. Inner counter-rotating accent ring
        inner_r = base_r - 12.5 + reactive * 0.35
        inner_rect = QRectF(cx - inner_r, cy - inner_r, inner_r * 2, inner_r * 2)
        inner_pen = QPen(QColor(secondary.red(), secondary.green(), secondary.blue(), 200), 2.0)
        inner_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(inner_pen)
        rev_angle_deg = (-self._phase * 65.0) % 360.0
        for i in range(4):
            start_angle = int((rev_angle_deg + i * 90.0) * 16)
            span_angle = int(42.0 * 16)
            painter.drawArc(inner_rect, start_angle, span_angle)

        # 5. Arc-Reactor glowing core (or spinning Crimson Eye emblem in Overdrive mode)
        core_r = base_r * 0.38 + breath * 1.8 + reactive * 0.45
        core_grad = QRadialGradient(cx, cy, core_r)
        core_grad.setColorAt(0.0, core_color)
        core_grad.setColorAt(0.65, primary)
        core_grad.setColorAt(1.0, QColor(primary.red(), primary.green(), primary.blue(), 40))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(core_grad)
        painter.drawEllipse(QRectF(cx - core_r, cy - core_r, core_r * 2, core_r * 2))

        if self._overdrive:
            # Original MIT-clean geometric triple-blade crimson eye motif.
            iris_r = base_r * 0.56
            painter.setPen(QPen(QColor(18, 4, 8, 235), 2.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QRectF(cx - iris_r, cy - iris_r, iris_r * 2, iris_r * 2))
            for i in range(3):
                ang = math.radians(self._phase * 120.0 + i * 120.0)
                nx = cx + math.cos(ang) * iris_r
                ny = cy + math.sin(ang) * iris_r
                arc_ang = int((math.degrees(ang) + 25.0) * 16)
                painter.setPen(QPen(QColor(255, 70, 82, 230), 2.2))
                painter.drawArc(
                    QRectF(cx - iris_r, cy - iris_r, iris_r * 2, iris_r * 2),
                    arc_ang,
                    int(50.0 * 16),
                )
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(255, 224, 224, 245))
                painter.drawEllipse(QRectF(nx - 3.2, ny - 3.2, 6.4, 6.4))
            painter.setBrush(QColor(18, 2, 6, 245))
            pupil_r = base_r * 0.14
            painter.drawEllipse(QRectF(cx - pupil_r, cy - pupil_r, pupil_r * 2, pupil_r * 2))

        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin_global = event.globalPosition().toPoint()
            self._drag_start_window = self.pos()
            self._dragging = False
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            self._open_context_menu(event.globalPosition().toPoint())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if (
            self._drag_origin_global is not None
            and self._drag_start_window is not None
            and (event.buttons() & Qt.MouseButton.LeftButton)
        ):
            delta = event.globalPosition().toPoint() - self._drag_origin_global
            if abs(delta.x()) > 5 or abs(delta.y()) > 5:
                self._dragging = True
            if self._dragging:
                self.move(self._drag_start_window + delta)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            was_dragging = self._dragging
            self._drag_origin_global = None
            self._drag_start_window = None
            self._dragging = False
            if was_dragging:
                self.apply_clamped_position((self.x(), self.y()))
                self.position_changed.emit(self.x(), self.y())
            else:
                self.orb_clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _open_context_menu(self, global_pos: QPoint) -> None:
        menu = QMenu(self)
        wake_action = menu.addAction("Wake / Interrupt")
        pause_label = (
            "Resume Listening"
            if self._state == AssistantState.PAUSED
            else "Pause Listening"
        )
        pause_action = menu.addAction(pause_label)
        mute_label = "Unmute Voice" if self._muted else "Mute Voice"
        mute_action = menu.addAction(mute_label)
        next_persona = "jarvis" if self._persona.key == "ultron" else "ultron"
        persona_label = f"Switch to {next_persona.title()}"
        persona_action = menu.addAction(persona_label)
        menu.addSeparator()
        reset_action = menu.addAction("Reset Orb Position")
        quit_label = f"Quit {self._persona.display_name}"
        quit_action = menu.addAction(quit_label)

        chosen = menu.exec(global_pos)
        if chosen == wake_action:
            self.orb_clicked.emit()
        elif chosen == pause_action:
            self.pause_requested.emit()
        elif chosen == mute_action:
            self.mute_requested.emit()
        elif chosen == persona_action:
            self.persona_toggle_requested.emit(next_persona)
        elif chosen == reset_action:
            self.reset_position_requested.emit()
        elif chosen == quit_action:
            self.quit_requested.emit()
