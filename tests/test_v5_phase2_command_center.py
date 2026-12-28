"""Phase 2 tests: Stark Command-Center HUD & drag-and-drop file context extractor."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from jarvis.services.file_drop import extract_dropped_file_context


def test_extract_dropped_file_context_text_image_pdf_and_errors(tmp_path: Path) -> None:
    txt_file = tmp_path / "notes.py"
    txt_file.write_text("print('hello jarvis')\n# line 2\n", encoding="utf-8")
    out_txt = extract_dropped_file_context(txt_file)
    assert out_txt["ok"] is True
    assert out_txt["kind"] == "text"
    assert out_txt["lines"] == 2
    assert "hello jarvis" in out_txt["content"]

    img_file = tmp_path / "sample.png"
    Image.new("RGB", (120, 80), (10, 20, 30)).save(img_file)
    out_img = extract_dropped_file_context(img_file)
    assert out_img["ok"] is True
    assert out_img["kind"] == "image"
    assert out_img["width"] == 120 and out_img["height"] == 80

    pdf_file = tmp_path / "doc.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 mock")
    fake_reader = SimpleNamespace(
        pages=[SimpleNamespace(extract_text=lambda: "Quantum mechanics summary")]
    )
    with patch("pypdf.PdfReader", return_value=fake_reader):
        out_pdf = extract_dropped_file_context(pdf_file)
    assert out_pdf["ok"] is True
    assert out_pdf["kind"] == "pdf"
    assert out_pdf["pages"] == 1
    assert "Quantum mechanics" in out_pdf["content"]

    bin_file = tmp_path / "blob.bin"
    bin_file.write_bytes(b"\x00\x01\x02")
    out_bin = extract_dropped_file_context(bin_file)
    assert out_bin["ok"] is True
    assert out_bin["kind"] == "binary"

    out_missing = extract_dropped_file_context(tmp_path / "nope.txt")
    assert out_missing["ok"] is False

    out_dir = extract_dropped_file_context(tmp_path)
    assert out_dir["ok"] is False


def test_command_center_hud_controls_console_meter_and_dry_run() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from jarvis.ui.hud import HolographicHUDWidget

    _app = QApplication.instance() or QApplication([])
    dry_state = {"dry_run": False}
    hud = HolographicHUDWidget(
        persona="jarvis",
        status_provider=lambda: {
            "mode": "gemini_live",
            "vision_provider": "openrouter",
            "mcp_servers": 3,
            "cdp": True,
            "skills": 2,
            "dry_run": dry_state["dry_run"],
            "gestures": False,
            "face_shield": False,
            "focus": False,
            "screen_memory": False,
        },
    )
    assert not hud.isVisible()
    assert hud.acceptDrops() is True

    # Command submission via input bar + Run button.
    submitted: list[str] = []
    hud.command_submitted.connect(submitted.append)
    hud._cmd_input.setText("open spotify")
    hud._run_btn.click()
    assert submitted == ["open spotify"]
    assert hud._cmd_input.text() == ""

    # Console log cap & append.
    for i in range(90):
        hud.append_log("Jarvis", f"msg-{i}")
    lines = hud._console.toPlainText().splitlines()
    assert len(lines) == 80
    assert lines[-1] == "[Jarvis] msg-89"

    # Audio meter clamping.
    hud.set_audio_level(1.5)
    assert hud._audio_meter.value() == 100
    hud.set_audio_level(-0.2)
    assert hud._audio_meter.value() == 0
    hud.set_audio_level(0.42)
    assert hud._audio_meter.value() == 42

    # Telemetry & amber Dry-Run styling.
    hud.refresh_telemetry()
    assert "OPENROUTER" in hud._mode_lbl.text()
    assert "MCP: 3" in hud._mode_lbl.text()
    assert "CDP: ON" in hud._sensors_lbl.text()
    assert "Skills: 2" in hud._focus_lbl.text()
    assert hud._dry_btn.text() == "Dry-Run"

    dry_state["dry_run"] = True
    hud.refresh_telemetry()
    assert hud._dry_btn.text() == "Dry-Run: ON"
    assert "255,180,30" in hud._dry_btn.styleSheet()

    # Persona switch & visibility lifecycle still work.
    hud.set_persona("ultron")
    assert "ULTRON" in hud._title_lbl.text()
    assert hud.toggle_visibility() is True
    assert hud._refresh_timer.isActive() is True
    hud.stop()
    assert not hud.isVisible()
    assert not hud._refresh_timer.isActive()
