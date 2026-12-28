"""Click-through cyan Arc-Reactor ripple overlay confirming UI automation clicks."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QWidget

from jarvis.commands.ui_control import norm_to_screen_pixel
from jarvis.personas import get_persona


class ClickRippleOverlay(QWidget):
    """Non-activating, click-through ring flash shown briefly at click coordinates."""

    def __init__(
        self,
        canvas_size: int = 84,
        persona: str = "jarvis",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._size = int(canvas_size)
        self._progress = 1.0
        self._rgb = get_persona(persona).ripple_rgb

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFixedSize(self._size, self._size)

        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    def stop(self) -> None:
        """Stop ripple timer and hide overlay cleanly."""
        self._progress = 1.0
        self._timer.stop()
        self.hide()

    def set_persona(self, persona_key: str) -> None:
        self._rgb = get_persona(persona_key).ripple_rgb

    def show_at_normalized(self, x_norm: float, y_norm: float) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            geom = screen.geometry()
            px, py = norm_to_screen_pixel(x_norm, y_norm, geom.width(), geom.height())
            self.move(geom.x() + px - self._size // 2, geom.y() + py - self._size // 2)
        self._progress = 0.0
        self.show()
        self.raise_()
        self._timer.start()
        self.update()

    def _tick(self) -> None:
        self._progress += 16.0 / 420.0
        if self._progress >= 1.0:
            self._progress = 1.0
            self._timer.stop()
            self.hide()
            return
        self.update()

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        if self._progress >= 1.0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx = self._size / 2.0
        cy = self._size / 2.0
        radius = 8.0 + self._progress * (self._size / 2.0 - 10.0)
        alpha = int((1.0 - self._progress) * 235)
        r, g, b = self._rgb
        pen = QPen(QColor(r, g, b, alpha), 3.0)
        painter.setPen(pen)
        painter.setBrush(QColor(r, g, b, max(0, alpha // 5)))
        painter.drawEllipse(QRectF(cx - radius, cy - radius, radius * 2, radius * 2))
        painter.end()
