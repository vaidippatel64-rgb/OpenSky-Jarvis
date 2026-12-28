"""System tray icon with Arc-Reactor/Ultron graphic, persona, Voice ID, mode, and mic selector."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QActionGroup, QColor, QIcon, QPainter, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import QMenu, QSystemTrayIcon, QWidget

from jarvis.events import AssistantState, StateSnapshot
from jarvis.personas import get_persona


def create_arc_reactor_icon(size: int = 64, persona: str = "jarvis") -> QIcon:
    profile = get_persona(persona)
    p = QColor(*profile.primary_rgb)
    s = QColor(*profile.secondary_rgb)
    c = QColor(*profile.core_rgb)

    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    cx = size / 2.0
    cy = size / 2.0
    r = size * 0.44

    painter.setBrush(QColor(8, 12, 18, 240))
    painter.setPen(QPen(p, size * 0.06))
    painter.drawEllipse(QRectF(cx - r, cy - r, r * 2, r * 2))

    core_r = size * 0.23
    grad = QRadialGradient(cx, cy, core_r)
    grad.setColorAt(0.0, c)
    grad.setColorAt(0.7, p)
    grad.setColorAt(1.0, QColor(s.red(), s.green(), s.blue(), 80))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(grad)
    painter.drawEllipse(QRectF(cx - core_r, cy - core_r, core_r * 2, core_r * 2))

    painter.end()
    return QIcon(pixmap)


class JarvisTray(QSystemTrayIcon):
    """Minimal system tray controller matching the floating orb actions."""

    wake_requested = Signal()
    pause_requested = Signal()
    mute_requested = Signal()
    mode_selected = Signal(str)
    persona_selected = Signal(str)
    screen_share_toggled = Signal(bool)
    ui_automation_toggled = Signal(bool)
    dry_run_toggled = Signal(bool)
    guide_mode_toggled = Signal(bool)
    setup_wizard_requested = Signal()
    rapid_mode_toggled = Signal(bool)
    slim_toolset_toggled = Signal(bool)
    launch_cdp_browser_requested = Signal()
    screen_memory_toggled = Signal(bool)
    hud_toggle_requested = Signal()
    hand_gestures_toggled = Signal(bool)
    face_shield_toggled = Signal(bool)
    language_selected = Signal(str)
    voice_id_toggled = Signal(bool)
    enroll_voice_requested = Signal()
    open_memory_requested = Signal()
    autostart_toggled = Signal(bool)
    reset_position_requested = Signal()
    mic_selected = Signal(object)  # str | None
    quit_requested = Signal()

    def __init__(
        self,
        hotkey_label: str = "Ctrl+Alt+Space",
        has_gemini_key: bool = False,
        screen_share_enabled: bool = False,
        ui_automation_enabled: bool = True,
        dry_run_enabled: bool = False,
        guide_mode_enabled: bool = False,
        rapid_mode_enabled: bool = True,
        slim_toolset_enabled: bool = True,
        screen_memory_enabled: bool = False,
        persona: str = "jarvis",
        language_mode: str = "en",
        voice_id_enabled: bool = True,
        voice_id_enrolled: bool = False,
        autostart_enabled: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(create_arc_reactor_icon(persona=persona), parent)
        self._persona_key = get_persona(persona).key
        self.setToolTip(get_persona(persona).display_name)

        self._menu = QMenu()
        self._wake_action = self._menu.addAction(f"Wake / Interrupt ({hotkey_label})")
        self._pause_action = self._menu.addAction("Pause Listening")
        self._mute_action = self._menu.addAction("Mute Voice")

        self._menu.addSeparator()
        self._persona_menu = self._menu.addMenu("Persona")
        self._persona_group = QActionGroup(self)
        self._persona_group.setExclusive(True)
        self._jarvis_action = self._persona_menu.addAction("Jarvis (Cyan)")
        self._jarvis_action.setCheckable(True)
        self._jarvis_action.triggered.connect(lambda: self.persona_selected.emit("jarvis"))
        self._persona_group.addAction(self._jarvis_action)
        self._ultron_action = self._persona_menu.addAction("Ultron (Crimson Red)")
        self._ultron_action.setCheckable(True)
        self._ultron_action.triggered.connect(lambda: self.persona_selected.emit("ultron"))
        self._persona_group.addAction(self._ultron_action)
        self._friday_action = self._persona_menu.addAction("F.R.I.D.A.Y. (Emerald Teal)")
        self._friday_action.setCheckable(True)
        self._friday_action.triggered.connect(lambda: self.persona_selected.emit("friday"))
        self._persona_group.addAction(self._friday_action)
        self._coach_action = self._persona_menu.addAction("Study Coach (Solar Gold)")
        self._coach_action.setCheckable(True)
        self._coach_action.triggered.connect(lambda: self.persona_selected.emit("coach"))
        self._persona_group.addAction(self._coach_action)
        self.set_persona(persona)

        self._mode_menu = self._menu.addMenu("Mode")
        self._mode_group = QActionGroup(self)
        self._mode_group.setExclusive(True)

        live_label = "Gemini 4 Live" if has_gemini_key else "Gemini 4 Live (set GEMINI_API_KEY)"
        self._live_mode_action = self._mode_menu.addAction(live_label)
        self._live_mode_action.setCheckable(True)
        self._live_mode_action.setEnabled(has_gemini_key)
        self._live_mode_action.triggered.connect(lambda: self.mode_selected.emit("gemini_live"))
        self._mode_group.addAction(self._live_mode_action)

        self._local_mode_action = self._mode_menu.addAction("Local Mode (Google en-IN + Ollama)")
        self._local_mode_action.setCheckable(True)
        self._local_mode_action.triggered.connect(lambda: self.mode_selected.emit("local"))
        self._mode_group.addAction(self._local_mode_action)

        self._voice_id_menu = self._menu.addMenu("Voice ID")
        self._voice_id_toggle_action = self._voice_id_menu.addAction("Only Obey My Voice")
        self._voice_id_toggle_action.setCheckable(True)
        self._voice_id_toggle_action.toggled.connect(self.voice_id_toggled.emit)
        self._enroll_voice_action = self._voice_id_menu.addAction("Enroll / Re-enroll Voice ID...")
        self._enroll_voice_action.triggered.connect(self.enroll_voice_requested.emit)
        self.set_voice_id_status(voice_id_enabled, voice_id_enrolled)

        self._screen_share_action = self._menu.addAction("Live Screen Sharing")
        self._screen_share_action.setCheckable(True)
        self._screen_share_action.setChecked(screen_share_enabled)
        self._screen_share_action.setEnabled(has_gemini_key)
        self._screen_share_action.toggled.connect(self.screen_share_toggled.emit)

        self._ui_auto_action = self._menu.addAction("Allow Screen Clicks & Typing")
        self._ui_auto_action.setCheckable(True)
        self._ui_auto_action.setChecked(ui_automation_enabled)
        self._ui_auto_action.toggled.connect(self.ui_automation_toggled.emit)

        self._dry_run_action = self._menu.addAction("Dry-Run (Preview Only)")
        self._dry_run_action.setCheckable(True)
        self._dry_run_action.setChecked(dry_run_enabled)
        self._dry_run_action.toggled.connect(self.dry_run_toggled.emit)

        self._guide_mode_action = self._menu.addAction("Guide Mode (Annotate Only)")
        self._guide_mode_action.setCheckable(True)
        self._guide_mode_action.setChecked(guide_mode_enabled)
        self._guide_mode_action.toggled.connect(self.guide_mode_toggled.emit)

        self._rapid_mode_action = self._menu.addAction("Rapid Mode (Skydive Speed)")
        self._rapid_mode_action.setCheckable(True)
        self._rapid_mode_action.setChecked(rapid_mode_enabled)
        self._rapid_mode_action.setEnabled(has_gemini_key)
        self._rapid_mode_action.toggled.connect(self.rapid_mode_toggled.emit)

        self._slim_toolset_action = self._menu.addAction("Slim Toolset (High Accuracy)")
        self._slim_toolset_action.setCheckable(True)
        self._slim_toolset_action.setChecked(slim_toolset_enabled)
        self._slim_toolset_action.setEnabled(has_gemini_key)
        self._slim_toolset_action.toggled.connect(self.slim_toolset_toggled.emit)

        self._cdp_browser_action = self._menu.addAction("Launch CDP Browser (Brave)")
        self._cdp_browser_action.triggered.connect(self.launch_cdp_browser_requested.emit)

        self._screen_memory_action = self._menu.addAction("Screen Memory (7-Day Search)")
        self._screen_memory_action.setCheckable(True)
        self._screen_memory_action.setChecked(screen_memory_enabled)
        self._screen_memory_action.toggled.connect(self.screen_memory_toggled.emit)

        self._stark_menu = self._menu.addMenu("Stark Lab")
        self._hud_action = self._stark_menu.addAction("Toggle Holographic HUD (Ctrl+Alt+H)")
        self._hud_action.triggered.connect(self.hud_toggle_requested.emit)
        self._gestures_action = self._stark_menu.addAction("Hand Gestures (Camera)")
        self._gestures_action.setCheckable(True)
        self._gestures_action.setChecked(False)
        self._gestures_action.toggled.connect(self.hand_gestures_toggled.emit)
        self._shield_action = self._stark_menu.addAction("Anti-Snooper Face Shield (Camera)")
        self._shield_action.setCheckable(True)
        self._shield_action.setChecked(False)
        self._shield_action.toggled.connect(self.face_shield_toggled.emit)

        self._lang_menu = self._menu.addMenu("Language")
        self._lang_group = QActionGroup(self)
        self._lang_group.setExclusive(True)
        self._lang_actions: dict[str, object] = {}
        active_lang = (language_mode or "en").strip().lower()
        if active_lang not in ("en", "hinglish", "hi", "gu", "auto"):
            active_lang = "en"
        for code, label in (("en", "English"), ("hinglish", "Hinglish"), ("hi", "Hindi"), ("gu", "Gujarati"), ("auto", "Auto")):
            act = self._lang_menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(code == active_lang)
            act.triggered.connect(lambda _c=False, lang=code: self.language_selected.emit(lang))
            self._lang_group.addAction(act)
            self._lang_actions[code] = act

        self._memory_action = self._menu.addAction("Open Memory Folder")
        self._setup_wizard_action = self._menu.addAction("Run Setup Wizard...")
        self._setup_wizard_action.triggered.connect(self.setup_wizard_requested.emit)

        self._autostart_action = self._menu.addAction("Start with Windows")
        self._autostart_action.setCheckable(True)
        self._autostart_action.setChecked(autostart_enabled)
        self._autostart_action.toggled.connect(self.autostart_toggled.emit)

        self._mic_menu = self._menu.addMenu("Microphone")
        self._mic_group = QActionGroup(self)
        self._mic_group.setExclusive(True)

        self._menu.addSeparator()
        self._reset_action = self._menu.addAction("Reset Orb Position")
        self._quit_action = self._menu.addAction("Quit Jarvis")

        self._wake_action.triggered.connect(self.wake_requested.emit)
        self._pause_action.triggered.connect(self.pause_requested.emit)
        self._mute_action.triggered.connect(self.mute_requested.emit)
        self._memory_action.triggered.connect(self.open_memory_requested.emit)
        self._reset_action.triggered.connect(self.reset_position_requested.emit)
        self._quit_action.triggered.connect(self.quit_requested.emit)

        self.setContextMenu(self._menu)
        self.activated.connect(self._on_activated)

    def set_persona(self, persona_key: str) -> None:
        profile = get_persona(persona_key)
        self._persona_key = profile.key
        self._jarvis_action.setChecked(profile.key == "jarvis")
        self._ultron_action.setChecked(profile.key == "ultron")
        if hasattr(self, "_friday_action"):
            self._friday_action.setChecked(profile.key == "friday")
        if hasattr(self, "_coach_action"):
            self._coach_action.setChecked(profile.key == "coach")
        self.setIcon(create_arc_reactor_icon(persona=profile.key))
        self.setToolTip(profile.display_name)
        if hasattr(self, "_quit_action"):
            self._quit_action.setText(f"Quit {profile.display_name}")

    def set_voice_id_status(self, enabled: bool, enrolled: bool) -> None:
        self._voice_id_toggle_action.blockSignals(True)
        self._voice_id_toggle_action.setChecked(bool(enabled))
        self._voice_id_toggle_action.blockSignals(False)
        suffix = "" if enrolled else " (Not Enrolled)"
        self._voice_id_toggle_action.setText(f"Only Obey My Voice{suffix}")

    def set_mode(self, mode: str) -> None:
        is_live = mode == "gemini_live"
        self._live_mode_action.setChecked(is_live)
        self._local_mode_action.setChecked(not is_live)

    def set_dry_run(self, enabled: bool) -> None:
        self._dry_run_action.blockSignals(True)
        self._dry_run_action.setChecked(bool(enabled))
        self._dry_run_action.blockSignals(False)

    def set_guide_mode(self, enabled: bool) -> None:
        self._guide_mode_action.blockSignals(True)
        self._guide_mode_action.setChecked(bool(enabled))
        self._guide_mode_action.blockSignals(False)

    def set_microphones(
        self,
        devices: list[tuple[int, str]],
        active_name: str | None = None,
        configured_pref: str | int | None = None,
    ) -> None:
        """Populate the Microphone submenu with checkable input devices."""
        self._mic_menu.clear()
        for existing in list(self._mic_group.actions()):
            self._mic_group.removeAction(existing)

        auto_action = self._mic_menu.addAction("System Default (Auto)")
        auto_action.setCheckable(True)
        auto_action.setChecked(configured_pref is None)
        auto_action.triggered.connect(lambda: self.mic_selected.emit(None))
        self._mic_group.addAction(auto_action)

        self._mic_menu.addSeparator()
        norm_active = (active_name or "").strip().lower()
        norm_pref = configured_pref.strip().lower() if isinstance(configured_pref, str) else ""

        for _idx, name in devices:
            action = self._mic_menu.addAction(name)
            action.setCheckable(True)
            norm_name = name.strip().lower()
            is_checked = (
                bool(norm_pref) and (norm_name == norm_pref or norm_name.startswith(norm_pref))
            ) or (configured_pref is None and bool(norm_active) and norm_name == norm_active)
            action.setChecked(is_checked)
            action.triggered.connect(lambda _checked=False, dev_name=name: self.mic_selected.emit(dev_name))
            self._mic_group.addAction(action)

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.wake_requested.emit()

    def set_snapshot(self, snapshot: StateSnapshot) -> None:
        if snapshot.state == AssistantState.PAUSED:
            self._pause_action.setText("Resume Listening")
        else:
            self._pause_action.setText("Pause Listening")
        if snapshot.muted:
            self._mute_action.setText("Unmute Voice")
        else:
            self._mute_action.setText("Mute Voice")
