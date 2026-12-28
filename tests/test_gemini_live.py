"""Tests for Gemini 4 Live declarations, tool safety, streaming player, and session runner."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import numpy as np

from jarvis.audio.stream_player import StreamingAudioPlayer
from jarvis.commands.base import CommandPlugin, CommandResult, CommandSpec, RiskLevel
from jarvis.commands.registry import CommandRegistry
from jarvis.config import GeminiLiveConfig, JarvisConfig, resolve_engine_mode
from jarvis.events import AssistantState
from jarvis.live.gemini_live import (
    GeminiLiveSessionRunner,
    build_function_declarations,
    execute_live_tool_call,
)
from jarvis.vision.screen import LookAtScreenPlugin


class _DummyPlugin(CommandPlugin):
    def __init__(self, name: str, risk: RiskLevel) -> None:
        self._spec = CommandSpec(
            name=name,
            description=f"Dummy {name}",
            risk=risk,
            parameters={"app": "App name"},
        )
        self.calls: list[dict] = []

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list:
        return []

    def confirm_prompt(self, args: dict) -> str:
        return f"Shall I close {args.get('app', 'it')}, sir?"

    def execute(self, args: dict) -> CommandResult:
        self.calls.append(dict(args))
        return CommandResult(success=True, spoken_response=f"Executed {self._spec.name}.")


def _make_registry() -> tuple[CommandRegistry, dict[str, CommandPlugin]]:
    reg = CommandRegistry()
    open_app = _DummyPlugin("open_app", RiskLevel.SAFE)
    close_app = _DummyPlugin("close_app", RiskLevel.CONFIRM)
    power = _DummyPlugin("power_control", RiskLevel.DISABLED)
    look = LookAtScreenPlugin()
    for p in (open_app, close_app, power, look):
        reg.register(p)
    return reg, {
        "open_app": open_app,
        "close_app": close_app,
        "power_control": power,
        "look_at_screen": look,
    }


def test_resolve_engine_mode() -> None:
    cfg = JarvisConfig(mode="auto")
    assert resolve_engine_mode(cfg, env={}) == "local"
    assert resolve_engine_mode(cfg, env={"GEMINI_API_KEY": "abc"}) == "gemini_live"

    cfg_local = JarvisConfig(mode="local")
    assert resolve_engine_mode(cfg_local, env={"GEMINI_API_KEY": "abc"}) == "local"

    cfg_live = JarvisConfig(mode="gemini_live")
    assert resolve_engine_mode(cfg_live, env={}) == "local"
    assert resolve_engine_mode(cfg_live, env={"GEMINI_API_KEY": "abc"}) == "gemini_live"


def test_build_function_declarations_safety_and_schema() -> None:
    reg, _ = _make_registry()
    decls = build_function_declarations(reg)
    by_name = {d["name"]: d for d in decls}

    assert "power_control" not in by_name
    assert "open_app" in by_name
    assert "close_app" in by_name
    assert by_name["open_app"]["behavior"] == "NON_BLOCKING"
    assert "confirmed" not in by_name["open_app"]["parameters"]["properties"]
    assert "confirmed" in by_name["close_app"]["parameters"]["properties"]
    assert by_name["close_app"]["parameters"]["properties"]["confirmed"]["type"] == "BOOLEAN"


def test_execute_live_tool_call_enforces_risk_levels() -> None:
    reg, plugins = _make_registry()

    # 1. SAFE executes immediately
    ok_res = asyncio.run(execute_live_tool_call(reg, "open_app", {"app": "notepad"}))
    assert ok_res["ok"] is True
    assert plugins["open_app"].calls == [{"app": "notepad"}]

    # 2. DISABLED is hard-blocked
    dis_res = asyncio.run(execute_live_tool_call(reg, "power_control", {"action": "shutdown"}))
    assert dis_res["ok"] is False
    assert plugins["power_control"].calls == []

    # 3. CONFIRM requires confirmed=True
    ask_res = asyncio.run(execute_live_tool_call(reg, "close_app", {"app": "chrome"}))
    assert ask_res["ok"] is False
    assert ask_res["needs_confirmation"] is True
    assert plugins["close_app"].calls == []

    done_res = asyncio.run(
        execute_live_tool_call(reg, "close_app", {"app": "chrome", "confirmed": True})
    )
    assert done_res["ok"] is True
    assert plugins["close_app"].calls == [{"app": "chrome"}]

    # 4. look_at_screen invokes send_screen_fn
    sent = []

    async def fake_send() -> bool:
        sent.append(True)
        return True

    vis_res = asyncio.run(
        execute_live_tool_call(reg, "look_at_screen", {}, send_screen_fn=fake_send)
    )
    assert vis_res["ok"] is True
    assert vis_res["screen_attached"] is True
    assert sent == [True]


def test_streaming_audio_player_enqueue_levels_and_clear() -> None:
    written: list[int] = []
    levels: list[float] = []
    player = StreamingAudioPlayer(
        sample_rate=24000,
        chunk_ms=25,
        on_level=levels.append,
        output_writer=lambda c, _sr: written.append(c.size),
    )
    player.start()
    try:
        tone = (np.sin(np.linspace(0, 10, 1200, dtype=np.float32)) * 12000).astype(np.int16)
        player.enqueue(tone.tobytes())
        deadline = time.monotonic() + 1.0
        while sum(written) < 1200 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert sum(written) == 1200
        assert any(lvl > 0.0 for lvl in levels)

        # Muted enqueue is ignored and clear resets level to 0
        player.set_muted(True)
        before = sum(written)
        player.enqueue(tone.tobytes())
        time.sleep(0.05)
        assert sum(written) == before
        assert levels[-1] == 0.0
    finally:
        player.stop()


def test_gemini_live_runner_audio_interrupt_tool_call_and_idle() -> None:
    reg, plugins = _make_registry()
    sent_audio: list[bytes] = []
    tool_responses: list = []
    pcm_chunk = np.full(600, 4000, dtype=np.int16).tobytes()

    class FakeSession:
        def __init__(self) -> None:
            self._turn = 0

        async def send_realtime_input(self, **kwargs) -> None:
            if "audio" in kwargs:
                sent_audio.append(kwargs["audio"].data)

        async def send_tool_response(self, function_responses) -> None:
            tool_responses.extend(function_responses)

        async def receive(self):
            self._turn += 1
            if self._turn == 1:
                # 1. Server streams audio
                yield SimpleNamespace(
                    go_away=None,
                    tool_call=None,
                    server_content=SimpleNamespace(
                        interrupted=False,
                        model_turn=SimpleNamespace(
                            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=pcm_chunk))]
                        ),
                        input_transcription=SimpleNamespace(text="open notepad"),
                        output_transcription=SimpleNamespace(text="Opening Notepad, sir."),
                        turn_complete=False,
                    ),
                )
                # 2. Server requests safe tool call
                yield SimpleNamespace(
                    go_away=None,
                    server_content=None,
                    tool_call=SimpleNamespace(
                        function_calls=[
                            SimpleNamespace(id="call-1", name="open_app", args={"app": "notepad"})
                        ]
                    ),
                )
                # 3. User interrupts mid-sentence
                yield SimpleNamespace(
                    go_away=None,
                    tool_call=None,
                    server_content=SimpleNamespace(
                        interrupted=True,
                        model_turn=None,
                        input_transcription=None,
                        output_transcription=None,
                        turn_complete=True,
                    ),
                )
                # 4. Clean GoAway ends session
                yield SimpleNamespace(
                    go_away=SimpleNamespace(time_left="5s"),
                    tool_call=None,
                    server_content=None,
                )
            else:
                await asyncio.sleep(0.05)

    class FakeConnectCM:
        async def __aenter__(self):
            return FakeSession()

        async def __aexit__(self, *_args):
            return False

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(live=SimpleNamespace(connect=lambda **_kw: FakeConnectCM()))
    )

    class FakeMic:
        def set_gated(self, _g: bool) -> None:
            pass

        def get_preroll(self):
            return [np.zeros(1280, dtype=np.int16)]

        def read_frame(self, timeout: float = 0.05):
            time.sleep(min(timeout, 0.01))
            return np.zeros(1280, dtype=np.int16)

    states: list[AssistantState] = []
    player = StreamingAudioPlayer(sample_rate=24000, output_writer=lambda _c, _sr: None)
    runner = GeminiLiveSessionRunner(
        config=GeminiLiveConfig(model="gemini-4-live", idle_disconnect_seconds=30.0),
        registry=reg,
        api_key="test-key",
        client_override=fake_client,
    )
    reason = runner.run_session(
        stop_event=threading.Event(),
        mic=FakeMic(),
        player=player,
        on_state=states.append,
    )
    player.stop()

    assert reason == "go_away"
    assert len(sent_audio) >= 1
    assert plugins["open_app"].calls == [{"app": "notepad"}]
    assert len(tool_responses) == 1
    assert tool_responses[0].name == "open_app"
    assert tool_responses[0].response["ok"] is True
    assert AssistantState.SPEAKING in states
    assert states[-1] == AssistantState.LISTENING
