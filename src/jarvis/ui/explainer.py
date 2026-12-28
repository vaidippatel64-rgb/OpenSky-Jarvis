"""ITACHI-inspired translucent Visual Explainer Card window for rich narrated topics."""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from jarvis.personas import get_persona


class VisualExplainerWidget(QWidget):
    """Frameless, draggable Stark visual card popup displaying summary, image, and fact cards."""

    def __init__(
        self,
        persona: str = "jarvis",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._persona = get_persona(persona)
        self._overdrive = False
        self._drag_offset: QPoint | None = None
        self._cards: list[QFrame] = []
        self._highlighted_index = -1
        self._accent_rgb = self._persona.primary_rgb

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFixedSize(520, 410)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 15, 18, 15)
        root.setSpacing(8)

        # Header bar (draggable)
        header = QHBoxLayout()
        self._title_lbl = QLabel("VISUAL BRIEFING")
        self._title_lbl.setStyleSheet("font-size:15px;font-weight:700;letter-spacing:1.2px;")
        self._title_lbl.setWordWrap(True)
        header.addWidget(self._title_lbl, 1)

        self._source_lbl = QLabel("")
        self._source_lbl.setStyleSheet("color:#a7d3e6;font-size:10px;font-family:Consolas,monospace;")
        header.addWidget(self._source_lbl)

        self._close_btn = QPushButton("×")
        self._close_btn.setFixedSize(24, 24)
        self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_btn.clicked.connect(self.stop)
        header.addWidget(self._close_btn)
        root.addLayout(header)

        # Optional image banner
        self._img_lbl = QLabel()
        self._img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._img_lbl.setMaximumHeight(130)
        self._img_lbl.setVisible(False)
        root.addWidget(self._img_lbl)

        # Summary text block
        self._summary_lbl = QLabel("")
        self._summary_lbl.setWordWrap(True)
        self._summary_lbl.setStyleSheet(
            "color:#e7f6ff;font-size:12px;line-height:1.35;padding:4px 2px;"
        )
        root.addWidget(self._summary_lbl)

        # Scrollable fact cards container
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setStyleSheet("QScrollArea{background:transparent;} QWidget#cardsWrap{background:transparent;}")
        self._cards_wrap = QWidget()
        self._cards_wrap.setObjectName("cardsWrap")
        self._cards_layout = QVBoxLayout(self._cards_wrap)
        self._cards_layout.setContentsMargins(0, 2, 4, 2)
        self._cards_layout.setSpacing(6)
        self._cards_layout.addStretch(1)
        self._scroll.setWidget(self._cards_wrap)
        root.addWidget(self._scroll, 1)

        self._apply_theme()
        self._position_left_center()

    def _position_left_center(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        g = screen.availableGeometry()
        self.move(g.x() + 36, g.y() + max(28, (g.height() - self.height()) // 3))

    def _apply_theme(self) -> None:
        if self._overdrive:
            self._accent_rgb = (235, 32, 48)
        else:
            self._accent_rgb = self._persona.primary_rgb
        r, g, b = self._accent_rgb
        hex_col = f"#{r:02x}{g:02x}{b:02x}"
        self._title_lbl.setStyleSheet(
            f"color:{hex_col};font-size:15px;font-weight:700;letter-spacing:1.2px;"
        )
        self._close_btn.setStyleSheet(
            f"QPushButton{{background:rgba({r},{g},{b},28);color:#f2fcff;"
            f"border:1px solid rgba({r},{g},{b},140);border-radius:12px;font-size:14px;font-weight:700;}}"
            f"QPushButton:hover{{background:rgba(255,70,70,150);}}"
        )
        self._restyle_cards()
        self.update()

    def _restyle_cards(self) -> None:
        r, g, b = self._accent_rgb
        for idx, card in enumerate(self._cards):
            if idx == self._highlighted_index:
                card.setStyleSheet(
                    f"QFrame{{background:rgba({r},{g},{b},68);border:1.5px solid rgba({r},{g},{b},245);border-radius:8px;}}"
                )
            else:
                card.setStyleSheet(
                    f"QFrame{{background:rgba(12,20,32,205);border:1px solid rgba({r},{g},{b},95);border-radius:8px;}}"
                )

    def set_persona(self, persona_key: str) -> None:
        self._persona = get_persona(persona_key)
        self._apply_theme()

    def set_overdrive(self, enabled: bool) -> None:
        self._overdrive = bool(enabled)
        self._apply_theme()

    def show_topic(
        self,
        title: str,
        summary: str,
        facts: list[str],
        *,
        source: str = "",
        image_bytes: bytes | None = None,
    ) -> None:
        self._title_lbl.setText((title or "Visual Briefing").strip().upper())
        self._summary_lbl.setText((summary or "").strip())
        self._source_lbl.setText((source or "").strip().upper()[:24])

        if image_bytes:
            pix = QPixmap()
            if pix.loadFromData(image_bytes):
                scaled = pix.scaled(
                    470,
                    128,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self._img_lbl.setPixmap(scaled)
                self._img_lbl.setVisible(True)
            else:
                self._img_lbl.clear()
                self._img_lbl.setVisible(False)
        else:
            self._img_lbl.clear()
            self._img_lbl.setVisible(False)

        # Clear old fact cards
        for old in self._cards:
            self._cards_layout.removeWidget(old)
            old.deleteLater()
        self._cards.clear()
        self._highlighted_index = -1

        clean_facts = [str(f).strip() for f in (facts or []) if str(f).strip()]
        for idx, fact in enumerate(clean_facts[:10]):
            card = QFrame()
            row = QHBoxLayout(card)
            row.setContentsMargins(10, 8, 10, 8)
            badge = QLabel(f"{idx + 1:02d}")
            badge.setStyleSheet("color:#9ad8f0;font-size:10px;font-family:Consolas,monospace;font-weight:700;")
            txt = QLabel(fact)
            txt.setWordWrap(True)
            txt.setStyleSheet("color:#edf8ff;font-size:11px;")
            row.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)
            row.addWidget(txt, 1)
            self._cards_layout.insertWidget(self._cards_layout.count() - 1, card)
            self._cards.append(card)

        self._restyle_cards()
        self.show()
        self.raise_()

    def highlight_card(self, index: int) -> None:
        if 0 <= index < len(self._cards):
            self._highlighted_index = index
        else:
            self._highlighted_index = -1
        self._restyle_cards()

    def stop(self) -> None:
        self.hide()

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r, g, b = self._accent_rgb
        painter.setBrush(QColor(6, 11, 20, 236))
        painter.setPen(QPen(QColor(r, g, b, 220), 2.0))
        painter.drawRoundedRect(self.rect().adjusted(2, 2, -2, -2), 14.0, 14.0)
        painter.end()
