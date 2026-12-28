"""Tests for v4.0 Phase 5: CameraHub, Hand Gestures, Face Shield, HUD, Stark Audio, AI Crew & Multilingual."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from jarvis.audio.chimes import ChimePlayer
from jarvis.commands.registry import create_default_registry
from jarvis.commands.stark_lab import StarkLabPlugin
from jarvis.config import JarvisConfig
from jarvis.live.gemini_live import build_live_config, build_system_instruction
from jarvis.personas import build_language_instruction, get_persona, list_personas, save_custom_persona
from jarvis.services.face_shield import FaceShieldService
from jarvis.services.hand_gestures import HandGestureService, classify_hand_landmarks
from jarvis.ui.hud import HolographicHUDWidget
from jarvis.ui.orb import JarvisOrbWidget
from jarvis.vision.camera_hub import CameraHub


def _base_hand() -> list[tuple[float, float]]:
    # 21 landmarks anchored at wrist (0.5, 0.9); curled by default.
    pts = [(0.5, 0.9)] * 21
    pts[9] = (0.5, 0.65)
    # Thumb curled near center
    pts[2], pts[3], pts[4] = (0.45, 0.72), (0.44, 0.68), (0.45, 0.66)
    # PIPs at y=0.70, tips curled at y=0.74
    for pip, tip, x in ((6, 8, 0.42), (10, 12, 0.50), (14, 16, 0.58), (18, 20, 0.66)):
        pts[pip] = (x, 0.70)
        pts[tip] = (x, 0.74)
    return pts


def test_camera_hub_refcounted_open_and_release() -> None:
    hub = CameraHub(fps=30.0, frame_source=lambda: None)
    assert hub.subscriber_count == 0 and hub.open_count == 0
    hub.subscribe("g", lambda _f: None)
    hub.subscribe("f", lambda _f: None)
    assert hub.subscriber_count == 2 and hub.open_count == 1
    hub.unsubscribe("g")
    assert hub.subscriber_count == 1 and hub.release_count == 0
    hub.unsubscribe("f")
    assert hub.subscriber_count == 0 and hub.release_count == 1


def test_hand_gesture_classifier_and_stability_cooldown() -> None:
    palm = _base_hand()
    for tip, x in ((8, 0.42), (12, 0.50), (16, 0.58), (20, 0.66)):
        palm[tip] = (x, 0.30)
    assert classify_hand_landmarks(palm) == "open_palm"

    peace = _base_hand()
    peace[8] = (0.42, 0.30)
    peace[12] = (0.50, 0.30)
    assert classify_hand_landmarks(peace) == "peace"

    thumb_up = _base_hand()
    thumb_up[2], thumb_up[3], thumb_up[4] = (0.42, 0.70), (0.42, 0.60), (0.42, 0.46)
    assert classify_hand_landmarks(thumb_up) == "thumbs_up"

    pinch = _base_hand()
    pinch[4] = (0.42, 0.55)
    pinch[8] = (0.43, 0.55)
    pinch[12] = (0.50, 0.30)
    assert classify_hand_landmarks(pinch) == "pinch"

    now = [10.0]
    fired: list[str] = []
    hub = CameraHub(frame_source=lambda: None)
    svc = HandGestureService(
        hub,
        on_gesture=fired.append,
        detect_landmarks_fn=lambda _f: palm,
        stability_frames=3,
        cooldown_seconds=1.2,
        clock_fn=lambda: now[0],
    )
    assert svc.process_frame("f") is None
    assert svc.process_frame("f") is None
    assert svc.process_frame("f") == "open_palm"
    # Immediate repeat suppressed by cooldown.
    assert svc.process_frame("f") is None
    assert fired == ["open_palm"]


def test_face_shield_snooper_away_and_return() -> None:
    now = [100.0]
    faces = [1]
    events: list[str] = []
    hub = CameraHub(frame_source=lambda: None)
    shield = FaceShieldService(
        hub,
        away_pause_seconds=30.0,
        snooper_frames=2,
        snooper_cooldown_seconds=10.0,
        detect_faces_fn=lambda _f: faces[0],
        on_snooper=lambda n: events.append(f"snooper:{n}"),
        on_away=lambda: events.append("away"),
        on_return=lambda: events.append("return"),
        clock_fn=lambda: now[0],
    )
    assert shield.process_frame("x") is None
    faces[0] = 2
    assert shield.process_frame("x") is None
    assert shield.process_frame("x") == "snooper"
    faces[0] = 0
    now[0] += 35.0
    assert shield.process_frame("x") == "away"
    faces[0] = 1
    assert shield.process_frame("x") == "return"
    assert events == ["snooper:2", "away", "return"]


def test_stark_chimes_personas_multilingual_and_hud(tmp_path: Path) -> None:
    chimes = ChimePlayer(enabled=False, sound_pack="stark", persona="ultron")
    assert chimes.sound_pack == "stark"
    chimes.set_persona("friday")
    assert chimes.set_sound_pack("classic") == "classic"

    custom_path = tmp_path / "personas.json"
    saved = save_custom_persona("mentor", "Code Mentor", "Be concise and practical.", path=custom_path)
    assert saved.key == "mentor"
    crew = list_personas(custom_path)
    assert {"jarvis", "ultron", "friday", "coach", "mentor"}.issubset(crew.keys())
    assert get_persona("coach").display_name == "Study Coach"

    assert "Hinglish" in build_language_instruction("hinglish")
    assert "Gujarati" in build_language_instruction("gu")
    sys_prompt = build_system_instruction("User info", language_mode="hinglish")
    assert "Hinglish" in sys_prompt

    plugin = StarkLabPlugin(custom_personas_path=custom_path)
    assert plugin.execute({"action": "list_personas"}).success
    assert plugin.execute({"action": "set_language", "language": "gu"}).success
    assert plugin.execute({"action": "create_persona", "display_name": "Nova", "prompt": "Space AI."}).success

    app = QApplication.instance() or QApplication([])
    assert app is not None
    hud = HolographicHUDWidget(persona="friday", status_provider=lambda: {"mode": "local", "language": "hinglish"})
    assert not hud.isVisible()
    hud.refresh_telemetry()
    hud.set_persona("coach")
    orb = JarvisOrbWidget(persona="friday")
    orb.set_persona("coach")

    cfg = JarvisConfig()
    cfg.gemini_live.slim_toolset = False
    reg = create_default_registry(cfg)
    live_cfg = build_live_config(cfg.gemini_live, reg, language_mode="hinglish")
    names = [d.name for d in live_cfg.tools[0].function_declarations]
    assert len(names) >= 58
    assert "stark_lab" in names


def test_camera_snapshot_look_at_camera_english_lock_and_hand_landmarker() -> None:
    import asyncio
    from pathlib import Path

    import numpy as np

    from jarvis.live.gemini_live import execute_live_tool_call

    # 1. CameraHub snapshot returns valid JPEG bytes from a synthetic BGR frame.
    hub = CameraHub(frame_source=lambda: np.full((60, 80, 3), 128, dtype=np.uint8))
    jpg = hub.capture_snapshot_jpeg(max_width=64, quality=75)
    assert jpg.startswith(b"\xff\xd8") and len(jpg) > 100

    # 2. look_at_camera invokes send_camera_fn and attaches webcam frame.
    reg = create_default_registry(JarvisConfig())
    cam_calls: list[bool] = []

    async def _fake_send_camera() -> bool:
        cam_calls.append(True)
        return True

    res = asyncio.run(
        execute_live_tool_call(reg, "look_at_camera", {}, send_camera_fn=_fake_send_camera)
    )
    assert res["ok"] is True and res.get("camera_attached") is True
    assert cam_calls == [True]

    # 3. English language mode explicitly locks English responses.
    assert "english" in build_language_instruction("en").lower()

    # 4. MediaPipe 1.5 HandLandmarker loads cleanly when model file is present.
    model_file = Path("models/mediapipe/hand_landmarker.task")
    if model_file.exists():
        svc = HandGestureService(hub, model_path=model_file)
        blank = np.zeros((120, 160, 3), dtype=np.uint8)
        assert svc._detect_landmarks(blank) is None
        assert svc._mp_mode == "tasks"
        svc._close_detector()


def test_camera_snapshot_jpeg_works_without_cv2_and_preserves_rgb(monkeypatch) -> None:
    import io
    import sys

    import numpy as np
    from PIL import Image

    monkeypatch.setitem(sys.modules, "cv2", None)
    blue_bgr = np.zeros((40, 60, 3), dtype=np.uint8)
    blue_bgr[:, :, 0] = 255  # BGR pure blue
    hub = CameraHub(frame_source=lambda: blue_bgr)
    jpg = hub.capture_snapshot_jpeg(max_width=40, quality=90)
    assert jpg.startswith(b"\xff\xd8") and len(jpg) > 100
    decoded = Image.open(io.BytesIO(jpg))
    r, g, b = decoded.getpixel((decoded.width // 2, decoded.height // 2))
    assert b > r + 150 and b > g + 150
