"""Opt-in translucent Stark Command-Center HUD widget (toggled via Ctrl+Alt+H)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from jarvis.personas import get_persona
from jarvis.services.telemetry import collect_system_telemetry

_MAX_CONSOLE_LINES = 80
_COMPACT_HEIGHT = 440
_EXPANDED_HEIGHT = 570


class HolographicHUDWidget(QWidget):
    """Sleek draggable Stark Command Center with text bar, file drop, telemetry & settings drawer."""

    wake_requested = Signal()
    toggle_dry_run_requested = Signal()
    toggle_focus_requested = Signal()
    command_submitted = Signal(str)
    file_dropped = Signal(str)
    toggle_overdrive_requested = Signal(bool)
    toggle_mouse_override_requested = Signal(bool)
    vision_provider_changed = Signal(str)
    sound_pack_changed = Signal(str)
    close_requested = Signal()

    def __init__(
        self,
        persona: str = "jarvis",
        status_provider: Callable[[], dict[str, Any]] | None = None,
        telemetry_provider: Callable[[], dict[str, Any]] = collect_system_telemetry,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._persona = get_persona(persona)
        self._status_provider = status_provider
        self._telemetry_provider = telemetry_provider
        self._drag_offset: QPoint | None = None
        self._dry_run_active = False
        self._overdrive = False
        self._bg_alpha = 232
        self._console_lines: list[str] = []
        self._btn_style = ""

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAcceptDrops(True)
        self.setFixedSize(440, _COMPACT_HEIGHT)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(6)

        # Header bar (draggable) with persona title + subtle close button.
        header_row = QHBoxLayout()
        self._title_lbl = QLabel(f"{self._persona.display_name.upper()}  //  COMMAND CENTER")
        self._title_lbl.setStyleSheet("font-size:13px;font-weight:700;letter-spacing:1.8px;")
        header_row.addWidget(self._title_lbl, 1)

        self._close_btn = QPushButton("×")
        self._close_btn.setFixedSize(24, 24)
        self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_btn.clicked.connect(self._on_close_clicked)
        header_row.addWidget(self._close_btn)
        root.addLayout(header_row)

        # Hardware telemetry + GPU/drive line + live mic meter.
        self._telemetry_lbl = QLabel("CPU: --%  |  RAM: --%  |  BAT: --")
        self._telemetry_lbl.setStyleSheet("color:#eaf8ff;font-size:11px;font-family:Consolas,monospace;")
        root.addWidget(self._telemetry_lbl)

        self._drives_lbl = QLabel("GPU: --  |  Drives: --")
        self._drives_lbl.setStyleSheet("color:#9ed4e6;font-size:10px;font-family:Consolas,monospace;")
        root.addWidget(self._drives_lbl)

        self._audio_meter = QProgressBar()
        self._audio_meter.setRange(0, 100)
        self._audio_meter.setValue(0)
        self._audio_meter.setTextVisible(False)
        self._audio_meter.setFixedHeight(6)
        root.addWidget(self._audio_meter)

        # Integrations & status strip.
        self._mode_lbl = QLabel("Mode: --  |  Brain: AUTO  |  MCP: 0  |  Dry: OFF")
        self._mode_lbl.setStyleSheet("color:#cbefff;font-size:11px;font-family:Consolas,monospace;")
        root.addWidget(self._mode_lbl)

        self._sensors_lbl = QLabel("Gestures: OFF  |  Face Shield: OFF  |  CDP: OFF")
        self._sensors_lbl.setStyleSheet("color:#b6dce8;font-size:11px;font-family:Consolas,monospace;")
        root.addWidget(self._sensors_lbl)

        self._focus_lbl = QLabel("Focus: OFF  |  Memory: OFF  |  Skills: 0")
        self._focus_lbl.setStyleSheet("color:#b6dce8;font-size:11px;font-family:Consolas,monospace;")
        root.addWidget(self._focus_lbl)

        # Scrollable console readout.
        self._console = QPlainTextEdit()
        self._console.setReadOnly(True)
        self._console.setPlaceholderText("Command output and dropped file insights appear here...")
        root.addWidget(self._console, 1)

        # Drag-and-drop hint banner.
        self._drop_hint_lbl = QLabel("Drop PDF, code, text, or image here to analyze")
        self._drop_hint_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._drop_hint_lbl.setFixedHeight(22)
        root.addWidget(self._drop_hint_lbl)

        # Hybrid text command bar.
        cmd_row = QHBoxLayout()
        cmd_row.setSpacing(6)
        self._cmd_input = QLineEdit()
        self._cmd_input.setPlaceholderText("Type a command or question... (Enter)")
        self._cmd_input.returnPressed.connect(self._submit_command)
        self._run_btn = QPushButton("Run")
        self._run_btn.setFixedWidth(56)
        self._run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._run_btn.clicked.connect(self._submit_command)
        cmd_row.addWidget(self._cmd_input, 1)
        cmd_row.addWidget(self._run_btn)
        root.addLayout(cmd_row)

        # Quick action buttons.
        btn_row = QHBoxLayout()
        btn_row.setSpacing(5)
        self._wake_btn = QPushButton("Wake")
        self._dry_btn = QPushButton("Dry-Run")
        self._focus_btn = QPushButton("Lock-In")
        self._settings_btn = QPushButton("Settings")
        self._hide_btn = QPushButton("Hide")
        self._wake_btn.clicked.connect(self.wake_requested.emit)
        self._dry_btn.clicked.connect(self.toggle_dry_run_requested.emit)
        self._focus_btn.clicked.connect(self.toggle_focus_requested.emit)
        self._settings_btn.clicked.connect(self.toggle_settings_drawer)
        self._hide_btn.clicked.connect(self.stop)
        for btn in (self._wake_btn, self._dry_btn, self._focus_btn, self._settings_btn, self._hide_btn):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_row.addWidget(btn)
        root.addLayout(btn_row)

        # Collapsible Settings Drawer (hidden by default).
        self._settings_drawer = QFrame()
        self._settings_drawer.setVisible(False)
        drawer_layout = QVBoxLayout(self._settings_drawer)
        drawer_layout.setContentsMargins(10, 8, 10, 8)
        drawer_layout.setSpacing(6)

        toggles_row = QHBoxLayout()
        self._overdrive_chk = QCheckBox("Overdrive (Crimson Eye)")
        self._mouse_abort_chk = QCheckBox("Mouse-Bump Abort")
        self._overdrive_chk.toggled.connect(self.toggle_overdrive_requested.emit)
        self._mouse_abort_chk.toggled.connect(self.toggle_mouse_override_requested.emit)
        for chk in (self._overdrive_chk, self._mouse_abort_chk):
            chk.setStyleSheet("color:#e6f6ff;font-size:11px;")
            toggles_row.addWidget(chk)
        drawer_layout.addLayout(toggles_row)

        dimmer_row = QHBoxLayout()
        dim_lbl = QLabel("Dimmer:")
        dim_lbl.setStyleSheet("color:#c4e4f2;font-size:11px;")
        self._dimmer_slider = QSlider(Qt.Orientation.Horizontal)
        self._dimmer_slider.setRange(55, 98)
        self._dimmer_slider.setValue(int(round(self._bg_alpha * 100 / 255)))
        self._dimmer_slider.valueChanged.connect(self._on_dimmer_changed)
        dimmer_row.addWidget(dim_lbl)
        dimmer_row.addWidget(self._dimmer_slider, 1)
        drawer_layout.addLayout(dimmer_row)

        combos_row = QHBoxLayout()
        brain_lbl = QLabel("Brain:")
        brain_lbl.setStyleSheet("color:#c4e4f2;font-size:11px;")
        self._brain_combo = QComboBox()
        self._brain_combo.addItems(["auto", "gemini", "openrouter", "local"])
        self._brain_combo.currentTextChanged.connect(self.vision_provider_changed.emit)
        sound_lbl = QLabel("Sound:")
        sound_lbl.setStyleSheet("color:#c4e4f2;font-size:11px;")
        self._sound_combo = QComboBox()
        self._sound_combo.addItems(["stark", "classic"])
        self._sound_combo.currentTextChanged.connect(self.sound_pack_changed.emit)
        combos_row.addWidget(brain_lbl)
        combos_row.addWidget(self._brain_combo, 1)
        combos_row.addWidget(sound_lbl)
        combos_row.addWidget(self._sound_combo, 1)
        drawer_layout.addLayout(combos_row)

        root.addWidget(self._settings_drawer)

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(1200)
        self._refresh_timer.timeout.connect(self.refresh_telemetry)

        self.set_persona(persona)
        self._center_top_right()

    def _on_close_clicked(self) -> None:
        self.close_requested.emit()
        self.stop()

    def _on_dimmer_changed(self, value: int) -> None:
        pct = max(55, min(98, int(value)))
        self._bg_alpha = int(round(pct * 255.0 / 100.0))
        self.update()

    def toggle_settings_drawer(self) -> bool:
        show = not self._settings_drawer.isVisible()
        self._settings_drawer.setVisible(show)
        self.setFixedSize(440, _EXPANDED_HEIGHT if show else _COMPACT_HEIGHT)
        return show

    def _submit_command(self) -> None:
        text = self._cmd_input.text().strip()
        if not text:
            return
        self._cmd_input.clear()
        self.command_submitted.emit(text)

    def append_log(self, speaker: str, text: str) -> None:
        clean_speaker = " ".join((speaker or "Jarvis").strip().split())
        clean_text = (text or "").strip()
        if not clean_text:
            return
        entry = f"[{clean_speaker}] {clean_text}"
        self._console_lines.append(entry)
        if len(self._console_lines) > _MAX_CONSOLE_LINES:
            self._console_lines = self._console_lines[-_MAX_CONSOLE_LINES:]
        self._console.setPlainText("\n".join(self._console_lines))
        scrollbar = self._console.verticalScrollBar()
        if scrollbar is not None:
            scrollbar.setValue(scrollbar.maximum())

    def set_audio_level(self, level: float) -> None:
        clamped = max(0.0, min(1.0, float(level)))
        self._audio_meter.setValue(int(round(clamped * 100.0)))

    def _apply_dry_run_button_style(self) -> None:
        if self._dry_run_active:
            self._dry_btn.setText("Dry-Run: ON")
            self._dry_btn.setStyleSheet(
                "QPushButton{background:rgba(255,180,30,85);color:#fff6dc;"
                "border:1px solid rgba(255,190,50,235);border-radius:6px;padding:5px 7px;font-size:11px;font-weight:700;}"
                "QPushButton:hover{background:rgba(255,180,30,130);}"
            )
        else:
            self._dry_btn.setText("Dry-Run")
            self._dry_btn.setStyleSheet(self._btn_style)

    def _active_rgb(self) -> tuple[int, int, int]:
        if self._overdrive:
            return (235, 32, 48)
        return self._persona.primary_rgb

    def _apply_theme(self) -> None:
        r, g, b = self._active_rgb()
        hex_col = f"#{r:02x}{g:02x}{b:02x}"
        suffix = "OVERDRIVE" if self._overdrive else "COMMAND CENTER"
        self._title_lbl.setText(f"{self._persona.display_name.upper()}  //  {suffix}")
        self._title_lbl.setStyleSheet(
            f"color:{hex_col};font-size:13px;font-weight:700;letter-spacing:1.8px;"
        )
        self._btn_style = (
            f"QPushButton{{background:rgba({r},{g},{b},42);color:#f2fcff;"
            f"border:1px solid rgba({r},{g},{b},175);border-radius:6px;padding:5px 7px;font-size:11px;}}"
            f"QPushButton:hover{{background:rgba({r},{g},{b},95);}}"
        )
        for btn in (self._wake_btn, self._focus_btn, self._settings_btn, self._hide_btn, self._run_btn):
            btn.setStyleSheet(self._btn_style)
        self._close_btn.setStyleSheet(
            f"QPushButton{{background:rgba({r},{g},{b},24);color:#dff8ff;"
            f"border:1px solid rgba({r},{g},{b},120);border-radius:12px;font-size:14px;font-weight:700;}}"
            f"QPushButton:hover{{background:rgba(255,80,80,140);border-color:rgba(255,100,100,220);}}"
        )
        self._audio_meter.setStyleSheet(
            f"QProgressBar{{background:rgba(255,255,255,20);border:none;border-radius:3px;}}"
            f"QProgressBar::chunk{{background:{hex_col};border-radius:3px;}}"
        )
        self._console.setStyleSheet(
            f"QPlainTextEdit{{background:rgba(4,9,16,185);color:#e2f6ff;"
            f"border:1px solid rgba({r},{g},{b},110);border-radius:8px;padding:6px;"
            f"font-size:11px;font-family:Consolas,monospace;}}"
        )
        self._cmd_input.setStyleSheet(
            f"QLineEdit{{background:rgba(8,16,28,220);color:#f2fcff;"
            f"border:1px solid rgba({r},{g},{b},165);border-radius:6px;padding:5px 8px;font-size:12px;}}"
            f"QLineEdit:focus{{border:1px solid {hex_col};}}"
        )
        self._drop_hint_lbl.setStyleSheet(
            f"color:rgba(210,240,255,190);font-size:10px;border:1px dashed rgba({r},{g},{b},110);"
            f"border-radius:5px;background:rgba({r},{g},{b},14);"
        )
        self._settings_drawer.setStyleSheet(
            f"QFrame{{background:rgba(8,14,24,205);border:1px solid rgba({r},{g},{b},105);border-radius:8px;}}"
            f"QComboBox{{background:rgba(12,20,34,230);color:#e8f8ff;border:1px solid rgba({r},{g},{b},130);border-radius:4px;padding:2px 4px;font-size:11px;}}"
        )
        self._apply_dry_run_button_style()
        self.update()

    def _center_top_right(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        g = screen.availableGeometry()
        self.move(g.x() + g.width() - self.width() - 28, g.y() + 28)

    def set_persona(self, persona_key: str) -> None:
        self._persona = get_persona(persona_key)
        self._apply_theme()

    def set_overdrive(self, enabled: bool) -> None:
        self._overdrive = bool(enabled)
        self._overdrive_chk.blockSignals(True)
        self._overdrive_chk.setChecked(self._overdrive)
        self._overdrive_chk.blockSignals(False)
        self._apply_theme()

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

    def dragEnterEvent(self, event) -> None:  # type: ignore[override]
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            event.acceptProposedAction()
            return
        event.ignore()

    def dropEvent(self, event) -> None:  # type: ignore[override]
        mime = event.mimeData()
        if mime is None or not mime.hasUrls():
            event.ignore()
            return
        accepted = False
        for url in mime.urls():
            if url.isLocalFile():
                local_path = url.toLocalFile()
                if local_path:
                    self.file_dropped.emit(local_path)
                    accepted = True
        if accepted:
            event.acceptProposedAction()
        else:
            event.ignore()

    def stop(self) -> None:
        """Stop telemetry refresh timer and hide HUD cleanly."""
        self._refresh_timer.stop()
        self.hide()

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self.refresh_telemetry()
        if not self._refresh_timer.isActive():
            self._refresh_timer.start()

    def hideEvent(self, event) -> None:  # type: ignore[override]
        self._refresh_timer.stop()
        super().hideEvent(event)

    def toggle_visibility(self) -> bool:
        if self.isVisible():
            self.stop()
            return False
        self.show()
        self.raise_()
        return True

    def refresh_telemetry(self) -> None:
        try:
            tel = self._telemetry_provider() or {}
            cpu = float(tel.get("cpu", 0.0))
            ram = float(tel.get("ram", 0.0))
            bat_str = str(tel.get("battery") or "AC")
            self._telemetry_lbl.setText(f"CPU: {cpu:4.1f}%  |  RAM: {ram:4.1f}%  |  BAT: {bat_str}")
            gpu_temp = tel.get("gpu_temp_c")
            gpu_str = f"{gpu_temp}°C" if gpu_temp is not None else "N/A"
            drives = list(tel.get("drives") or [])
            drive_bits = [
                f"{str(d.get('mount', '')).rstrip('\\/')}: {d.get('free_gb', 0):.0f}GB free"
                for d in drives[:3]
            ]
            drives_str = "  ".join(drive_bits) if drive_bits else "--"
            self._drives_lbl.setText(f"GPU: {gpu_str}  |  {drives_str}")
        except Exception:
            pass
        if self._status_provider is not None:
            try:
                st = self._status_provider() or {}
                dry_on = bool(st.get("dry_run"))
                if dry_on != self._dry_run_active:
                    self._dry_run_active = dry_on
                    self._apply_dry_run_button_style()
                brain = str(st.get("vision_provider") or "auto").upper()
                mcp_cnt = int(st.get("mcp_servers") or 0)
                cdp_on = bool(st.get("cdp"))
                skills_cnt = int(st.get("skills") or 0)
                self._mode_lbl.setText(
                    f"Mode: {st.get('mode', '--')}  |  Brain: {brain}  |  MCP: {mcp_cnt}  |  Dry: {'ON' if dry_on else 'OFF'}"
                )
                ext_bit = f"  |  EXT: {'ON' if st.get('ext') else 'OFF'}" if "ext" in st else ""
                self._sensors_lbl.setText(
                    f"Gestures: {'ON' if st.get('gestures') else 'OFF'}  |  Face Shield: {'ON' if st.get('face_shield') else 'OFF'}  |  CDP: {'ON' if cdp_on else 'OFF'}{ext_bit}"
                )
                self._focus_lbl.setText(
                    f"Focus: {'ON' if st.get('focus') else 'OFF'}  |  Memory: {'ON' if st.get('screen_memory') else 'OFF'}  |  Skills: {skills_cnt}"
                )
            except Exception:
                pass

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r, g, b = self._active_rgb()
        painter.setBrush(QColor(6, 12, 20, self._bg_alpha))
        painter.setPen(QPen(QColor(r, g, b, 215), 2.0))
        painter.drawRoundedRect(self.rect().adjusted(2, 2, -2, -2), 14.0, 14.0)
        painter.end()
