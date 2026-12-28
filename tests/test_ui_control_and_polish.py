"""Tests for Win32 UI automation plugins, safety guards, clean logs, end_session, and fallback."""

from __future__ import annotations

import asyncio
import ctypes
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from jarvis.audio.stream_player import StreamingAudioPlayer
from jarvis.commands.registry import CommandRegistry
from jarvis.commands.ui_control import (
    INPUT,
    ClickScreenPlugin,
    PressKeyPlugin,
    ScrollScreenPlugin,
    TypeTextPlugin,
    UIAutomationGuard,
    norm_to_abs_mouse,
    norm_to_screen_pixel,
)
from jarvis.config import GeminiLiveConfig, JarvisConfig
from jarvis.controller import JarvisController
from jarvis.events import AssistantState
from jarvis.live.gemini_live import (
    GeminiLiveSessionRunner,
    TranscriptBuffer,
    execute_live_tool_call,
    is_rate_limit_error,
)
from jarvis.state_machine import AssistantStateMachine


def test_win32_input_struct_size_and_coordinate_mapping() -> None:
    if sys.platform == "win32" and sys.maxsize > 2**32:
        assert ctypes.sizeof(INPUT) == 40

    assert norm_to_abs_mouse(0, 0) == (0, 0)
    assert norm_to_abs_mouse(500, 500) == (32768, 32768)
    assert norm_to_abs_mouse(1000, 1000) == (65535, 65535)
    assert norm_to_abs_mouse(-50, 1500) == (0, 65535)
    assert norm_to_screen_pixel(250, 500, 1920, 1080) == (480, 540)


def test_click_screen_plugin_visual_sensitive_guard_and_kill_switch() -> None:
    guard = UIAutomationGuard(enabled=True)
    clicks: list[tuple] = []
    ripples: list[tuple] = []
    plugin = ClickScreenPlugin(
        guard,
        click_fn=lambda x, y, btn, dbl: clicks.append((x, y, btn, dbl)),
        on_click_visual=lambda x, y: ripples.append((x, y)),
    )

    # Normal click executes and flashes ripple
    ok = plugin.execute({"x": 120, "y": 480, "target_description": "Gaming tab"})
    assert ok.success is True
    assert clicks == [(120.0, 480.0, "left", False)]
    assert ripples == [(120.0, 480.0)]

    # Sensitive click without confirmation MUST ask first
    ask = plugin.execute({"x": 500, "y": 500, "target_description": "Delete account button"})
    assert ask.success is False
    assert ask.data["needs_confirmation"] is True
    assert len(clicks) == 1

    # Confirmed sensitive click executes
    yes = plugin.execute(
        {"x": 500, "y": 500, "target_description": "Delete account button", "confirmed": True}
    )
    assert yes.success is True
    assert len(clicks) == 2

    # Kill-switch blocks all clicks
    guard.set_enabled(False)
    blocked = plugin.execute({"x": 100, "y": 100, "target_description": "Gaming tab"})
    assert blocked.success is False
    assert len(clicks) == 2


def test_press_key_type_text_and_scroll_guards() -> None:
    guard = UIAutomationGuard(enabled=True)
    pressed: list[str] = []
    typed: list[tuple[str, bool]] = []
    scrolled: list[tuple[str, int]] = []

    key_plugin = PressKeyPlugin(guard, press_fn=pressed.append)
    type_plugin = TypeTextPlugin(guard, type_fn=lambda t, e: typed.append((t, e)))
    scroll_plugin = ScrollScreenPlugin(guard, scroll_fn=lambda d, a: scrolled.append((d, a)))

    assert key_plugin.execute({"keys": "ctrl+c"}).success is True
    assert pressed == ["ctrl+c"]

    # Guarded combo needs confirmation
    alt_f4 = key_plugin.execute({"keys": "alt+f4"})
    assert alt_f4.success is False
    assert alt_f4.data["needs_confirmation"] is True

    # Ctrl+Alt+Del is permanently blocked even with confirmed=True
    cad = key_plugin.execute({"keys": "ctrl+alt+del", "confirmed": True})
    assert cad.success is False

    assert type_plugin.execute({"text": "hello", "press_enter": True}).success is True
    assert typed == [("hello", True)]
    assert scroll_plugin.execute({"direction": "down", "amount": 5}).success is True
    assert scrolled == [("down", 5)]

    guard.set_enabled(False)
    assert key_plugin.execute({"keys": "enter"}).success is False
    assert type_plugin.execute({"text": "hi"}).success is False
    assert scroll_plugin.execute({"direction": "up"}).success is False


def test_transcript_buffer_and_rate_limit_detection() -> None:
    buf = TranscriptBuffer()
    buf.append("Opening the ")
    buf.append("settings menu ")
    buf.append(" , sir.")
    assert buf.flush() == "Opening the settings menu, sir."
    assert buf.flush() == ""

    assert is_rate_limit_error(RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")) is True
    assert is_rate_limit_error(RuntimeError("rate_limit_exceeded")) is True
    assert is_rate_limit_error(RuntimeError("connection closed 1000")) is False


def test_post_action_screenshot_and_end_session_and_rate_limit() -> None:
    guard = UIAutomationGuard(enabled=True)
    reg = CommandRegistry()
    reg.register(ClickScreenPlugin(guard, click_fn=lambda *_a: None))

    sent_frames = 0

    async def fake_send_screen() -> bool:
        nonlocal sent_frames
        sent_frames += 1
        return True

    res = asyncio.run(
        execute_live_tool_call(
            reg,
            "click_screen",
            {"x": 120, "y": 480, "target_description": "Gaming tab"},
            send_screen_fn=fake_send_screen,
            post_action_delay=0.0,
        )
    )
    assert res["ok"] is True
    assert res["updated_screen_attached"] is True
    assert sent_frames == 1

    # end_session tool call closes gracefully with reason == "user_ended"
    tool_responses: list = []

    class EndSessionFake:
        def __init__(self) -> None:
            self._sent = False

        async def send_realtime_input(self, **_kw) -> None:
            pass

        async def send_tool_response(self, function_responses) -> None:
            tool_responses.extend(function_responses)

        async def receive(self):
            if not self._sent:
                self._sent = True
                yield SimpleNamespace(
                    go_away=None,
                    server_content=None,
                    tool_call=SimpleNamespace(
                        function_calls=[
                            SimpleNamespace(id="end-1", name="end_session", args={})
                        ]
                    ),
                )
                yield SimpleNamespace(
                    go_away=None,
                    tool_call=None,
                    server_content=SimpleNamespace(
                        interrupted=False,
                        model_turn=None,
                        input_transcription=None,
                        output_transcription=SimpleNamespace(text="Standing by, sir."),
                        turn_complete=True,
                    ),
                )
            else:
                await asyncio.sleep(0.05)

    class FakeCM:
        def __init__(self, exc: Exception | None = None) -> None:
            self._exc = exc

        async def __aenter__(self):
            if self._exc is not None:
                raise self._exc
            return EndSessionFake()

        async def __aexit__(self, *_a):
            return False

    class FakeMic:
        def set_gated(self, _g: bool) -> None:
            pass

        def get_preroll(self):
            return []

        def read_frame(self, timeout: float = 0.05):
            time.sleep(min(timeout, 0.01))
            return None

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(live=SimpleNamespace(connect=lambda **_kw: FakeCM()))
    )
    player = StreamingAudioPlayer(sample_rate=24000, output_writer=lambda _c, _sr: None)
    runner = GeminiLiveSessionRunner(
        config=GeminiLiveConfig(model="gemini-4-live"),
        registry=reg,
        api_key="test-key",
        client_override=fake_client,
    )
    reason = runner.run_session(threading.Event(), FakeMic(), player)
    player.stop()
    assert reason == "user_ended"
    assert len(tool_responses) == 1
    assert tool_responses[0].name == "end_session"

    # Rate-limit exception returns "rate_limited"
    rl_client = SimpleNamespace(
        aio=SimpleNamespace(
            live=SimpleNamespace(
                connect=lambda **_kw: FakeCM(RuntimeError("429 RESOURCE_EXHAUSTED"))
            )
        )
    )
    rl_runner = GeminiLiveSessionRunner(
        config=GeminiLiveConfig(model="gemini-4-live"),
        registry=reg,
        api_key="test-key",
        client_override=rl_client,
    )
    player2 = StreamingAudioPlayer(sample_rate=24000, output_writer=lambda _c, _sr: None)
    rl_reason = rl_runner.run_session(threading.Event(), FakeMic(), player2)
    player2.stop()
    assert rl_reason == "rate_limited"


def test_controller_auto_fallback_to_local_on_rate_limit() -> None:
    cfg = JarvisConfig()
    sm = AssistantStateMachine()
    modes: list[str] = []
    spoken: list[str] = []

    class FakeMic:
        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def set_gated(self, _g: bool) -> None:
            pass

        def clear_queue(self) -> None:
            pass

    class FakeTTS:
        def speak(self, text: str, cancel_event, muted=False, on_level=None) -> bool:
            spoken.append(text)
            return True

    class RateLimitedRunner:
        def run_session(self, **_kw) -> str:
            return "rate_limited"

    class FakePlayer:
        def set_muted(self, _m: bool) -> None:
            pass

        def clear(self) -> None:
            pass

        def stop(self) -> None:
            pass

    ctrl = JarvisController(
        config=cfg,
        state_machine=sm,
        mic=FakeMic(),
        wakeword=None,
        recorder=MagicMock(),
        transcriber=MagicMock(),
        router=MagicMock(),
        tts=FakeTTS(),
        chimes=MagicMock(),
        live_runner=RateLimitedRunner(),
        stream_player=FakePlayer(),
        active_mode="gemini_live",
    )
    ctrl.mode_changed.connect(modes.append)
    gen = sm.on_wake()
    ctrl._handle_gemini_live_session(gen)

    assert ctrl.active_mode == "local"
    assert "local" in modes
    assert any("local mode" in s.lower() for s in spoken)
    assert sm.state == AssistantState.IDLE
