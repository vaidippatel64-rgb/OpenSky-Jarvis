"""Tests for JarvisController orchestration, orb bounds clamping, and hotkey parsing."""

from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from jarvis.brain.router import RouteOutcome
from jarvis.config import JarvisConfig
from jarvis.controller import JarvisController
from jarvis.events import AssistantState
from jarvis.state_machine import AssistantStateMachine
from jarvis.ui.hotkey import MOD_ALT, MOD_CONTROL, MOD_SHIFT, MOD_WIN, parse_hotkey
from jarvis.ui.orb import clamp_to_available_geometry


def test_clamp_to_available_geometry() -> None:
    screens = [(0, 0, 1920, 1080)]
    # First launch bottom-right placement
    assert clamp_to_available_geometry(None, (116, 116), screens, margin=28) == (
        1920 - 116 - 28,
        1080 - 116 - 28,
    )
    # Valid position stays unchanged
    assert clamp_to_available_geometry((500, 400), (116, 116), screens) == (500, 400)
    # Off-screen position (e.g. unplugged second monitor) clamps inside primary
    assert clamp_to_available_geometry((3000, -200), (116, 116), screens) == (
        1920 - 116,
        0,
    )
    # Second monitor in-bounds stays on second monitor
    multi = [(0, 0, 1920, 1080), (1920, 0, 1280, 1024)]
    assert clamp_to_available_geometry((2100, 300), (116, 116), multi) == (2100, 300)


def test_parse_hotkey_valid_and_invalid() -> None:
    mods, vk = parse_hotkey("Ctrl+Alt+Space")
    assert mods == (MOD_CONTROL | MOD_ALT)
    assert vk == 0x20

    mods2, vk2 = parse_hotkey("Win+Shift+J")
    assert mods2 == (MOD_WIN | MOD_SHIFT)
    assert vk2 == ord("J")

    with pytest.raises(ValueError):
        parse_hotkey("")
    with pytest.raises(ValueError):
        parse_hotkey("Space")
    with pytest.raises(ValueError):
        parse_hotkey("Ctrl+Alt")
    with pytest.raises(ValueError):
        parse_hotkey("Ctrl+UnknownKey")


def test_controller_wake_command_speak_followup_and_interrupt() -> None:
    cfg = JarvisConfig()
    cfg.stt.followup_seconds = 0.25
    sm = AssistantStateMachine()

    class FakeMic:
        def __init__(self) -> None:
            self.gated = False

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def set_gated(self, g: bool) -> None:
            self.gated = g

        def get_preroll(self) -> list[np.ndarray]:
            return []

        def read_frame(self, timeout: float = 0.1) -> np.ndarray | None:
            time.sleep(min(timeout, 0.01))
            return np.zeros(1280, dtype=np.int16)

        def clear_queue(self) -> None:
            pass

    class FakeWakeWord:
        def __init__(self) -> None:
            self.fired = False

        def process_frame(self, _frame: np.ndarray) -> bool:
            if not self.fired:
                self.fired = True
                return True
            return False

        def reset(self) -> None:
            pass

    class FakeRecorder:
        def __init__(self) -> None:
            self.calls = 0

        def record(self, frame_source, cancel_event, initial_timeout=None, preroll=None, on_level=None):
            self.calls += 1
            if self.calls == 1:
                return np.ones(1600, dtype=np.float32) * 0.2
            # Second call is follow-up window -> timeout silently
            return None

    class FakeTranscriber:
        def transcribe(self, _audio: np.ndarray) -> str:
            return "open notepad"

    class FakeRouter:
        def route(self, _text: str, pending_confirmation=None) -> RouteOutcome:
            return RouteOutcome(spoken_response="Opening Notepad, sir.", executed_command="open_app")

    spoken: list[str] = []
    speaking_started = threading.Event()
    tts_release = threading.Event()

    class FakeTTS:
        def speak(self, text: str, cancel_event: threading.Event, muted: bool = False, on_level=None) -> bool:
            spoken.append(text)
            speaking_started.set()
            tts_release.wait(timeout=1.0)
            return not cancel_event.is_set()

    chimes = MagicMock()
    ctrl = JarvisController(
        config=cfg,
        state_machine=sm,
        mic=FakeMic(),
        wakeword=FakeWakeWord(),
        recorder=FakeRecorder(),
        transcriber=FakeTranscriber(),
        router=FakeRouter(),
        tts=FakeTTS(),
        chimes=chimes,
    )

    states: list[AssistantState] = []
    sm.subscribe(lambda s: states.append(s.state))

    ctrl.start()
    try:
        assert speaking_started.wait(timeout=2.0)
        assert spoken == ["Opening Notepad, sir."]
        tts_release.set()

        # Wait until follow-up times out and controller returns to IDLE
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and AssistantState.FOLLOWUP not in states:
            time.sleep(0.01)
        assert AssistantState.FOLLOWUP in states
        while time.monotonic() < deadline and sm.state != AssistantState.IDLE:
            time.sleep(0.01)
        assert sm.state == AssistantState.IDLE

        # Verify manual wake -> immediate interrupt returns cleanly to IDLE
        ctrl.handle_orb_or_hotkey()
        assert sm.state == AssistantState.LISTENING
        ctrl.handle_orb_or_hotkey()
        assert sm.state == AssistantState.IDLE
        chimes.play_cancel.assert_called()
    finally:
        ctrl.stop()
