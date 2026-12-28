"""Tests for local Voice ID, Jarvis/Ultron personas, and Gmail/Calendar plugins."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from jarvis.audio.voice_id import VoiceIdentifier, cosine_similarity
from jarvis.commands.base import RiskLevel
from jarvis.commands.google_ws import (
    CheckCalendarPlugin,
    CheckEmailPlugin,
    CreateCalendarEventPlugin,
    SendEmailPlugin,
)
from jarvis.commands.registry import CommandRegistry
from jarvis.config import (
    JarvisConfig,
    VoiceIDConfig,
    load_config,
    save_persona,
    save_voice_id_enabled,
)
from jarvis.controller import JarvisController
from jarvis.events import AssistantState
from jarvis.integrations.google_workspace import (
    GoogleNotConfiguredError,
    GoogleWorkspaceClient,
)
from jarvis.live.gemini_live import build_function_declarations
from jarvis.personas import get_persona
from jarvis.state_machine import AssistantStateMachine


def test_cosine_similarity_and_voice_id_enrollment_verify(tmp_path: Path) -> None:
    assert abs(cosine_similarity(np.array([1.0, 0.0]), np.array([1.0, 0.0])) - 1.0) < 1e-5
    assert abs(cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0]))) < 1e-5
    assert cosine_similarity(np.array([]), np.array([])) == 0.0

    # Embedding function maps amplitude sign to distinct speakers
    def fake_embed(audio: np.ndarray, _sr: int) -> np.ndarray:
        if float(np.mean(audio)) >= 0.0:
            return np.array([1.0, 0.1, 0.0], dtype=np.float32)
        return np.array([0.0, 0.1, 1.0], dtype=np.float32)

    cfg = VoiceIDConfig(
        enabled=True,
        threshold=0.55,
        voiceprint_path=str(tmp_path / "owner_voiceprint.npy"),
    )
    vid = VoiceIdentifier(cfg, embed_fn=fake_embed)
    assert vid.is_enrolled is False
    # Not enrolled yet -> fails open cleanly
    ok_open, _ = vid.verify(np.full(16000, -0.2, dtype=np.float32))
    assert ok_open is True

    owner_clips = [np.full(16000, 0.2, dtype=np.float32) for _ in range(3)]
    vp_path, self_sim = vid.enroll_from_samples(owner_clips)
    assert vp_path.exists()
    assert self_sim > 0.99
    assert vid.is_enrolled is True

    # Reload into fresh instance
    vid2 = VoiceIdentifier(cfg, embed_fn=fake_embed)
    assert vid2.is_enrolled is True
    ok_owner, score_owner = vid2.verify(np.full(16000, 0.2, dtype=np.float32))
    assert ok_owner is True
    assert score_owner > 0.95

    ok_imp, score_imp = vid2.verify(np.full(16000, -0.2, dtype=np.float32))
    assert ok_imp is False
    assert score_imp < 0.2

    # Disabled -> fails open
    vid2.set_enabled(False)
    assert vid2.verify(np.full(16000, -0.2, dtype=np.float32))[0] is True


def test_controller_voice_id_rejects_imposter_and_accepts_owner() -> None:
    cfg = JarvisConfig()
    sm = AssistantStateMachine()
    chimes = MagicMock()
    wake_calls = [0]

    class FakeMic:
        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def set_gated(self, _g: bool) -> None:
            pass

        def get_preroll(self):
            return [np.full(1280, 1000, dtype=np.int16) for _ in range(8)]

        def read_frame(self, timeout: float = 0.05):
            time.sleep(min(timeout, 0.01))
            return np.zeros(1280, dtype=np.int16)

        def clear_queue(self) -> None:
            pass

    class OneShotWake:
        def __init__(self) -> None:
            self.fired = 0

        def process_frame(self, _frame: np.ndarray) -> bool:
            if self.fired < 2:
                self.fired += 1
                return True
            return False

        def reset(self) -> None:
            pass

    class StubVoiceID:
        enabled = True
        is_enrolled = True
        threshold = 0.55

        def __init__(self) -> None:
            self.results = [(False, 0.12), (True, 0.89)]

        def verify(self, _audio, sample_rate=16000):
            return self.results.pop(0) if self.results else (True, 1.0)

    class FakeRecorder:
        def record(self, frame_source, cancel_event, initial_timeout=None, preroll=None, on_level=None):
            wake_calls[0] += 1
            return None

    ctrl = JarvisController(
        config=cfg,
        state_machine=sm,
        mic=FakeMic(),
        wakeword=OneShotWake(),
        recorder=FakeRecorder(),
        transcriber=MagicMock(),
        router=MagicMock(),
        tts=MagicMock(),
        chimes=chimes,
        voice_id=StubVoiceID(),
    )
    ctrl.start()
    try:
        deadline = time.monotonic() + 2.0
        while wake_calls[0] < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert wake_calls[0] == 1
        # Only the second (owner) wake triggered the chime!
        assert chimes.play_wake.call_count == 1
        assert sm.state == AssistantState.IDLE
    finally:
        ctrl.stop()


def test_personas_and_config_persistence(tmp_path: Path) -> None:
    jarvis = get_persona("jarvis")
    ultron = get_persona("ultron")
    assert jarvis.key == "jarvis"
    assert ultron.key == "ultron"
    assert jarvis.primary_rgb != ultron.primary_rgb
    assert jarvis.gemini_voice != ultron.gemini_voice
    assert jarvis.kokoro_voice != ultron.kokoro_voice
    assert get_persona("unknown_name").key == "jarvis"

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("ui:\n  orb_size: 72\n", encoding="utf-8")
    save_persona(cfg_file, "ultron")
    save_voice_id_enabled(cfg_file, False)
    loaded = load_config(cfg_file)
    assert loaded.ui.persona == "ultron"
    assert loaded.voice_id.enabled is False


def test_gmail_and_calendar_plugins_and_declarations() -> None:
    # Unconfigured client returns friendly message without crashing
    unconf = GoogleWorkspaceClient(Path("missing_creds.json"), Path("missing_token.json"))
    assert CheckEmailPlugin(unconf).execute({}).success is False
    assert CheckCalendarPlugin(unconf).execute({}).success is False

    # Configured mocked client
    mock_client = MagicMock(spec=GoogleWorkspaceClient)
    mock_client.list_emails.return_value = [
        {"id": "1", "from": "Alice <alice@example.com>", "subject": "Project Update", "date": "", "snippet": "Hi!"}
    ]
    mock_client.send_email.return_value = {"id": "msg-42"}
    mock_client.list_upcoming_events.return_value = [
        {"summary": "Standup", "start": "2026-12-20T10:00:00+05:30", "end": "", "location": ""}
    ]
    mock_client.create_event.return_value = {"id": "ev-9", "htmlLink": "https://calendar.google.com"}

    check_mail = CheckEmailPlugin(mock_client)
    send_mail = SendEmailPlugin(mock_client)
    check_cal = CheckCalendarPlugin(mock_client)
    create_ev = CreateCalendarEventPlugin(mock_client)

    assert send_mail.spec.risk == RiskLevel.CONFIRM
    assert create_ev.spec.risk == RiskLevel.CONFIRM
    assert "Project Update" in check_mail.execute({}).spoken_response
    assert "Standup" in check_cal.execute({}).spoken_response
    assert send_mail.execute({"to": "bob@example.com", "subject": "Hello", "body": "Testing"}).success is True
    assert create_ev.execute(
        {"summary": "Demo", "start_iso": "2026-12-21T15:00:00+05:30", "end_iso": "2026-12-21T16:00:00+05:30"}
    ).success is True

    reg = CommandRegistry()
    for p in (check_mail, send_mail, check_cal, create_ev):
        reg.register(p)
    decls = {d["name"]: d for d in build_function_declarations(reg)}
    assert "confirmed" in decls["send_email"]["parameters"]["properties"]
    assert "confirmed" in decls["create_calendar_event"]["parameters"]["properties"]
    assert "confirmed" not in decls["check_email"]["parameters"]["properties"]
    assert "confirmed" not in decls["check_calendar"]["parameters"]["properties"]
