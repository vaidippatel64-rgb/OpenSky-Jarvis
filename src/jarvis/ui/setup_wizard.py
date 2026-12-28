"""PySide6 First-Run Setup Wizard (AI key detection, mic check, persona & safety toggles)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from jarvis.config import _read_yaml_dict, _write_yaml_atomic

logger = logging.getLogger(__name__)


@dataclass
class WizardSettings:
    ai_mode: str = "gemini_live"  # gemini_live | openrouter | local
    api_key: str = ""
    mic_device: str | None = None
    persona: str = "jarvis"
    mouse_override_abort: bool = False
    guide_mode: bool = False


def detect_api_key_provider(raw_key: str) -> str:
    """Detect API key vendor without logging or exposing the secret value."""
    key = (raw_key or "").strip()
    if not key:
        return "none"
    if key.startswith("AIza"):
        return "gemini"
    if key.startswith("sk-or-"):
        return "openrouter"
    if key.startswith("sk-"):
        return "openai"
    return "unknown"


def needs_first_run_setup(env_path: Path | str = ".env", config_path: Path | str = "config.yaml") -> bool:
    """Return True only when neither .env nor config.yaml exists yet."""
    return (not Path(env_path).exists()) and (not Path(config_path).exists())


def _upsert_env_key(env_path: Path, key_name: str, value: str) -> None:
    lines: list[str] = []
    if env_path.exists():
        lines = env_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    prefix = f"{key_name}="
    replaced = False
    out: list[str] = []
    for line in lines:
        if line.strip().startswith(prefix):
            out.append(f"{key_name}={value}")
            replaced = True
        else:
            out.append(line)
    if not replaced:
        out.append(f"{key_name}={value}")
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")


def apply_wizard_settings(
    settings: WizardSettings,
    *,
    env_path: Path | str = ".env",
    config_path: Path | str = "config.yaml",
) -> dict[str, Any]:
    """Persist wizard choices cleanly to .env and config.yaml without echoing secrets."""
    env_file = Path(env_path)
    cfg_file = Path(config_path)

    existing_cfg = _read_yaml_dict(cfg_file)
    ai_mode = (settings.ai_mode or "auto").strip().lower()
    if ai_mode == "openrouter":
        existing_cfg["mode"] = "local"
        gl = existing_cfg.setdefault("gemini_live", {})
        if isinstance(gl, dict):
            gl["vision_provider"] = "openrouter"
    elif ai_mode == "local":
        existing_cfg["mode"] = "local"
        gl = existing_cfg.setdefault("gemini_live", {})
        if isinstance(gl, dict):
            gl["vision_provider"] = "local"
    else:
        existing_cfg["mode"] = "auto"
        gl = existing_cfg.setdefault("gemini_live", {})
        if isinstance(gl, dict):
            gl["vision_provider"] = "auto"

    ui_sec = existing_cfg.setdefault("ui", {})
    if isinstance(ui_sec, dict):
        ui_sec["persona"] = (settings.persona or "jarvis").strip().lower()

    mic_sec = existing_cfg.setdefault("mic", {})
    if isinstance(mic_sec, dict):
        mic_sec["device"] = settings.mic_device

    safety_sec = existing_cfg.setdefault("safety", {})
    if isinstance(safety_sec, dict):
        safety_sec["mouse_override_abort"] = bool(settings.mouse_override_abort)
        safety_sec["guide_mode"] = bool(settings.guide_mode)

    _write_yaml_atomic(cfg_file, existing_cfg)

    provider = detect_api_key_provider(settings.api_key)
    key_env_written = ""
    clean_key = (settings.api_key or "").strip()
    if clean_key:
        if provider == "gemini":
            key_env_written = "GEMINI_API_KEY"
        elif provider == "openrouter":
            key_env_written = "OPENROUTER_API_KEY"
        elif provider == "openai":
            key_env_written = "OPENAI_API_KEY"
        elif ai_mode == "openrouter":
            key_env_written = "OPENROUTER_API_KEY"
        else:
            key_env_written = "GEMINI_API_KEY"
        _upsert_env_key(env_file, key_env_written, clean_key)
    elif not env_file.exists():
        env_file.parent.mkdir(parents=True, exist_ok=True)
        env_file.write_text("# Add GEMINI_API_KEY= or OPENROUTER_API_KEY= anytime.\n", encoding="utf-8")

    return {
        "mode": existing_cfg.get("mode", "auto"),
        "provider": provider,
        "key_var": key_env_written,
        "persona": (settings.persona or "jarvis").strip().lower(),
        "mic_device": settings.mic_device,
        "mouse_override_abort": bool(settings.mouse_override_abort),
        "guide_mode": bool(settings.guide_mode),
    }


class SetupWizardDialog(QDialog):
    """3-step Stark-themed onboarding wizard for OpenSky-Jarvis."""

    def __init__(
        self,
        *,
        env_path: Path | str = ".env",
        config_path: Path | str = "config.yaml",
        devices_fn: Callable[[], list[tuple[int, str]]] | None = None,
        mic_level_fn: Callable[[str | None], float] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._env_path = Path(env_path)
        self._config_path = Path(config_path)
        self._devices_fn = devices_fn
        self._mic_level_fn = mic_level_fn
        self.saved_summary: dict[str, Any] | None = None

        self.setWindowTitle("OpenSky-Jarvis — Setup Wizard")
        self.setMinimumWidth(480)
        self.setStyleSheet(
            """
            QDialog { background: #07111a; color: #e6f7ff; font-family: 'Segoe UI'; }
            QLabel#title { color: #38e8ff; font-size: 16px; font-weight: bold; }
            QLabel#sub { color: #9ecae0; font-size: 12px; }
            QLineEdit, QComboBox {
                background: #0d1d2c; color: #e6f7ff; border: 1px solid #1e526e;
                border-radius: 6px; padding: 6px 8px;
            }
            QRadioButton, QCheckBox { color: #d8f2ff; font-size: 13px; spacing: 8px; }
            QProgressBar {
                background: #0d1d2c; border: 1px solid #1e526e; border-radius: 4px;
                height: 14px; text-align: center; color: #e6f7ff;
            }
            QProgressBar::chunk { background: #00d2ff; border-radius: 3px; }
            QPushButton {
                background: #0f3045; color: #e6f7ff; border: 1px solid #2b7b9e;
                border-radius: 6px; padding: 7px 16px; font-weight: 600;
            }
            QPushButton:hover { background: #154563; }
            QPushButton#primary { background: #00a8d6; color: #041019; border: none; }
            QPushButton#primary:hover { background: #33c5ec; }
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        header = QLabel("Welcome to OpenSky-Jarvis")
        header.setObjectName("title")
        root.addWidget(header)

        self._step_label = QLabel("Step 1 of 3 — Choose Your AI Brain")
        self._step_label.setObjectName("sub")
        root.addWidget(self._step_label)

        self._stack = QStackedWidget(self)
        root.addWidget(self._stack)

        # Page 1: AI Brain & API key
        page1 = QWidget()
        p1 = QVBoxLayout(page1)
        p1.setContentsMargins(0, 6, 0, 6)
        self._mode_group = QButtonGroup(page1)
        self._rb_gemini = QRadioButton("Gemini 4 Live (Recommended — real-time voice + screen)")
        self._rb_openrouter = QRadioButton("OpenRouter / OpenAI-Compatible Key (Vision fallback)")
        self._rb_local = QRadioButton("100% Offline (Local Ollama + Kokoro + Whisper)")
        self._rb_gemini.setChecked(True)
        for rb in (self._rb_gemini, self._rb_openrouter, self._rb_local):
            self._mode_group.addButton(rb)
            p1.addWidget(rb)

        key_lbl = QLabel("API Key (optional for Offline mode — stored only in your local .env):")
        key_lbl.setObjectName("sub")
        p1.addWidget(key_lbl)

        self._key_input = QLineEdit()
        self._key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self._key_input.setPlaceholderText("Paste GEMINI_API_KEY, OPENROUTER_API_KEY, or leave blank")
        self._key_input.textChanged.connect(self._update_provider_badge)
        p1.addWidget(self._key_input)

        self._provider_lbl = QLabel("Detected provider: none (you can add or change keys anytime)")
        self._provider_lbl.setObjectName("sub")
        p1.addWidget(self._provider_lbl)
        p1.addStretch(1)
        self._stack.addWidget(page1)

        # Page 2: Microphone test
        page2 = QWidget()
        p2 = QVBoxLayout(page2)
        p2.setContentsMargins(0, 6, 0, 6)
        mic_lbl = QLabel("Select your microphone device:")
        mic_lbl.setObjectName("sub")
        p2.addWidget(mic_lbl)

        self._mic_combo = QComboBox()
        self._mic_combo.addItem("System Default (Auto)", userData=None)
        if self._devices_fn is not None:
            try:
                for _idx, name in self._devices_fn():
                    self._mic_combo.addItem(name, userData=name)
            except Exception:
                pass
        p2.addWidget(self._mic_combo)

        test_row = QHBoxLayout()
        self._mic_test_btn = QPushButton("Test Mic Level")
        self._mic_test_btn.clicked.connect(self._run_mic_test)
        test_row.addWidget(self._mic_test_btn)
        self._mic_status_lbl = QLabel("Ready to test")
        self._mic_status_lbl.setObjectName("sub")
        test_row.addWidget(self._mic_status_lbl, 1)
        p2.addLayout(test_row)

        self._mic_bar = QProgressBar()
        self._mic_bar.setRange(0, 100)
        self._mic_bar.setValue(0)
        p2.addWidget(self._mic_bar)
        p2.addStretch(1)
        self._stack.addWidget(page2)

        # Page 3: Persona & Safety
        page3 = QWidget()
        p3 = QVBoxLayout(page3)
        p3.setContentsMargins(0, 6, 0, 6)
        p_lbl = QLabel("Choose your default assistant persona:")
        p_lbl.setObjectName("sub")
        p3.addWidget(p_lbl)

        self._persona_combo = QComboBox()
        for key, label in (
            ("jarvis", "J.A.R.V.I.S. (Cyan)"),
            ("ultron", "U.L.T.R.O.N. (Crimson)"),
            ("friday", "F.R.I.D.A.Y. (Emerald)"),
            ("coach", "Study Coach (Solar Gold)"),
        ):
            self._persona_combo.addItem(label, userData=key)
        p3.addWidget(self._persona_combo)

        self._mouse_abort_chk = QCheckBox("Pause immediately if I move my mouse or press a key")
        self._mouse_abort_chk.setChecked(False)
        p3.addWidget(self._mouse_abort_chk)

        self._guide_mode_chk = QCheckBox("Start in Guide Mode (draw arrows/circles only, never click)")
        self._guide_mode_chk.setChecked(False)
        p3.addWidget(self._guide_mode_chk)

        note = QLabel("Tip: Double-press Escape anytime to abort active automation immediately.")
        note.setObjectName("sub")
        p3.addWidget(note)
        p3.addStretch(1)
        self._stack.addWidget(page3)

        # Footer navigation
        nav = QHBoxLayout()
        self._skip_btn = QPushButton("Skip")
        self._skip_btn.clicked.connect(self.reject)
        nav.addWidget(self._skip_btn)
        nav.addStretch(1)
        self._back_btn = QPushButton("Back")
        self._back_btn.setEnabled(False)
        self._back_btn.clicked.connect(self._go_back)
        nav.addWidget(self._back_btn)
        self._next_btn = QPushButton("Next")
        self._next_btn.setObjectName("primary")
        self._next_btn.clicked.connect(self._go_next)
        nav.addWidget(self._next_btn)
        root.addLayout(nav)

        self._mic_timer = QTimer(self)
        self._mic_timer.setSingleShot(True)
        self._mic_timer.timeout.connect(lambda: self._mic_status_lbl.setText("Mic check complete."))

    def _update_provider_badge(self, text: str) -> None:
        provider = detect_api_key_provider(text)
        labels = {
            "gemini": "Detected provider: Google Gemini (GEMINI_API_KEY)",
            "openrouter": "Detected provider: OpenRouter (OPENROUTER_API_KEY)",
            "openai": "Detected provider: OpenAI-compatible (OPENAI_API_KEY)",
            "unknown": "Detected provider: custom key (will save to selected AI mode)",
            "none": "Detected provider: none (you can add or change keys anytime)",
        }
        self._provider_lbl.setText(labels.get(provider, labels["none"]))

    def _run_mic_test(self) -> None:
        dev = self._mic_combo.currentData()
        level = 0.0
        if self._mic_level_fn is not None:
            try:
                level = max(0.0, min(1.0, float(self._mic_level_fn(dev))))
            except Exception as exc:
                self._mic_status_lbl.setText(f"Mic test failed: {exc}")
                self._mic_bar.setValue(0)
                return
        else:
            self._mic_status_lbl.setText("Selected device saved (live meter unavailable here).")
            self._mic_bar.setValue(0)
            return
        pct = int(round(level * 100.0))
        self._mic_bar.setValue(pct)
        self._mic_status_lbl.setText(f"Level: {pct}%")
        self._mic_timer.start(1500)

    def _sync_header(self) -> None:
        idx = self._stack.currentIndex()
        titles = (
            "Step 1 of 3 — Choose Your AI Brain",
            "Step 2 of 3 — Microphone Check",
            "Step 3 of 3 — Persona & Safety",
        )
        self._step_label.setText(titles[idx])
        self._back_btn.setEnabled(idx > 0)
        self._next_btn.setText("Finish" if idx == 2 else "Next")

    def _go_back(self) -> None:
        idx = self._stack.currentIndex()
        if idx > 0:
            self._stack.setCurrentIndex(idx - 1)
            self._sync_header()

    def _go_next(self) -> None:
        idx = self._stack.currentIndex()
        if idx < 2:
            self._stack.setCurrentIndex(idx + 1)
            self._sync_header()
            return
        settings = self.current_settings()
        self.saved_summary = apply_wizard_settings(
            settings,
            env_path=self._env_path,
            config_path=self._config_path,
        )
        self.accept()

    def current_settings(self) -> WizardSettings:
        if self._rb_openrouter.isChecked():
            mode = "openrouter"
        elif self._rb_local.isChecked():
            mode = "local"
        else:
            mode = "gemini_live"
        return WizardSettings(
            ai_mode=mode,
            api_key=self._key_input.text().strip(),
            mic_device=self._mic_combo.currentData(),
            persona=str(self._persona_combo.currentData() or "jarvis"),
            mouse_override_abort=self._mouse_abort_chk.isChecked(),
            guide_mode=self._guide_mode_chk.isChecked(),
        )
