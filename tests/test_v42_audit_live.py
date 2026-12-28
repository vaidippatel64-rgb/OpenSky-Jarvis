"""Regression tests from the Jarvis v4.2 live audio, barge-in, slim toolset & controller audit."""

from __future__ import annotations

import asyncio
import re
import threading
import time
from types import SimpleNamespace

import numpy as np

from jarvis.audio.stream_player import StreamingAudioPlayer
from jarvis.commands.base import CommandPlugin, CommandResult, CommandSpec, RiskLevel
from jarvis.commands.registry import CommandRegistry, create_default_registry
from jarvis.config import GeminiLiveConfig, JarvisConfig
from jarvis.controller import JarvisController
from jarvis.events import AssistantState
from jarvis.live.gemini_live import (
    _LIVE_SYSTEM_PROMPT,
    GeminiLiveSessionRunner,
    build_function_declarations,
)
from jarvis.live.quota import GeminiKeyPool
from jarvis.personas import _COMMON_LIVE_RULES, _JARVIS_LIVE_PROMPT, _ULTRON_LIVE_PROMPT
from jarvis.state_machine import AssistantStateMachine


class _SlowUIPlugin(CommandPlugin):
    def __init__(self, name: str, started: threading.Event, release: threading.Event) -> None:
        self._name = name
        self._started = started
        self._release = release

    @property
    def spec(self) -> CommandSpec:
        return CommandSpec(name=self._name, description=f"Slow {self._name}", risk=RiskLevel.SAFE)

    @property
    def patterns(self) -> list:
        return []

    def execute(self, args: dict) -> CommandResult:
        self._started.set()
        self._release.wait(timeout=2.0)
        return CommandResult(True, "Done.")


class _LearnPlugin(CommandPlugin):
    @property
    def spec(self) -> CommandSpec:
        return CommandSpec(
            name="learn_lesson",
            description="Learn a rule",
            risk=RiskLevel.SAFE,
            parameters={"rule": "Rule text"},
        )

    @property
    def patterns(self) -> list:
        return []

    def execute(self, args: dict) -> CommandResult:
        return CommandResult(True, f"Learned {args.get('rule', '')}.")


def test_stream_player_handles_odd_pcm_chunks_and_clears_remainder() -> None:
    written_bytes = bytearray()
    player = StreamingAudioPlayer(
        sample_rate=24000,
        chunk_ms=25,
        output_writer=lambda c, _sr: written_bytes.extend(c.tobytes()),
    )
    player.start()
    try:
        samples = np.array([100, -200, 300, -400], dtype=np.int16)
        raw = samples.tobytes()
        # Split mid-sample (odd byte counts) across two enqueue calls.
        player.enqueue(raw[:3])
        player.enqueue(raw[3:])
        deadline = time.monotonic() + 1.0
        while len(written_bytes) < len(raw) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert bytes(written_bytes) == raw

        # Odd tail discarded cleanly on clear() so next turn is never misaligned.
        written_bytes.clear()
        player.enqueue(b"\x7f")
        time.sleep(0.03)
        player.clear()
        assert player.is_playing is False

        clean = np.array([500, -500], dtype=np.int16).tobytes()
        player.enqueue(clean)
        deadline = time.monotonic() + 1.0
        while len(written_bytes) < len(clean) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert bytes(written_bytes) == clean
    finally:
        player.stop()


def test_stream_player_clear_is_atomic_with_queue_and_playing_state() -> None:
    release = threading.Event()
    in_writer = threading.Event()
    levels: list[float] = []

    def _blocking_writer(_chunk: np.ndarray, _sr: int) -> None:
        in_writer.set()
        release.wait(timeout=1.0)

    player = StreamingAudioPlayer(
        sample_rate=24000,
        chunk_ms=25,
        on_level=levels.append,
        output_writer=_blocking_writer,
    )
    player.start()
    try:
        pcm = np.full(2400, 2000, dtype=np.int16).tobytes()
        player.enqueue(pcm)
        assert in_writer.wait(timeout=1.0)
        player.clear()
        assert player.is_playing is False
        assert levels[-1] == 0.0
        release.set()
        time.sleep(0.05)
        # No subsequent chunk may flip is_playing back to True after clear().
        assert player.is_playing is False
    finally:
        release.set()
        player.stop()


def test_learning_hot_reload_preserves_language_mode() -> None:
    reg = CommandRegistry()
    reg.register(_LearnPlugin())
    context_updates: list[str] = []

    class FakeLearningStore:
        def format_for_prompt(self) -> str:
            return "- Always reply concisely."

    class FakeSession:
        def __init__(self) -> None:
            self._turn = 0

        async def send_realtime_input(self, **_kwargs) -> None:
            pass

        async def send_tool_response(self, **_kwargs) -> None:
            pass

        async def send_context_update(self, system_instruction) -> None:
            context_updates.append(system_instruction.parts[0].text)

        async def receive(self):
            self._turn += 1
            if self._turn == 1:
                yield SimpleNamespace(
                    go_away=None,
                    server_content=None,
                    tool_call=SimpleNamespace(
                        function_calls=[
                            SimpleNamespace(id="c1", name="learn_lesson", args={"rule": "test"})
                        ]
                    ),
                )
                await asyncio.sleep(0.08)
                yield SimpleNamespace(
                    go_away=SimpleNamespace(time_left="2s"),
                    server_content=None,
                    tool_call=None,
                )
            else:
                await asyncio.sleep(0.05)

    class FakeCM:
        async def __aenter__(self):
            return FakeSession()

        async def __aexit__(self, *_a):
            return False

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(live=SimpleNamespace(connect=lambda **_kw: FakeCM()))
    )

    class FakeMic:
        def set_gated(self, _g: bool) -> None:
            pass

        def get_preroll(self):
            return []

        def read_frame(self, timeout: float = 0.05):
            time.sleep(min(timeout, 0.01))
            return np.zeros(1280, dtype=np.int16)

    player = StreamingAudioPlayer(sample_rate=24000, output_writer=lambda _c, _sr: None)
    runner = GeminiLiveSessionRunner(
        config=GeminiLiveConfig(model="gemini-4-live", idle_disconnect_seconds=30.0),
        registry=reg,
        api_key="test-key",
        learning_store=FakeLearningStore(),  # type: ignore[arg-type]
        client_override=fake_client,
        persona="jarvis",
        language_mode="hinglish",
    )
    reason = runner.run_session(stop_event=threading.Event(), mic=FakeMic(), player=player)
    player.stop()

    assert reason == "go_away"
    assert len(context_updates) == 1
    assert "Language Mode:" in context_updates[0]
    assert "Hinglish" in context_updates[0]
    assert "Always reply concisely." in context_updates[0]


def test_turn_complete_during_playback_transitions_to_listening_after_drain() -> None:
    reg = CommandRegistry()
    # 150ms of 24kHz audio so playback is still active when turn_complete fires.
    pcm_chunk = np.full(3600, 3000, dtype=np.int16).tobytes()
    states: list[AssistantState] = []

    class FakeSession:
        def __init__(self) -> None:
            self._turn = 0

        async def send_realtime_input(self, **_kwargs) -> None:
            pass

        async def send_tool_response(self, **_kwargs) -> None:
            pass

        async def receive(self):
            self._turn += 1
            if self._turn == 1:
                yield SimpleNamespace(
                    go_away=None,
                    tool_call=None,
                    server_content=SimpleNamespace(
                        interrupted=False,
                        model_turn=SimpleNamespace(
                            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=pcm_chunk))]
                        ),
                        input_transcription=None,
                        output_transcription=None,
                        turn_complete=True,
                    ),
                )
                await asyncio.sleep(0.35)
                yield SimpleNamespace(
                    go_away=SimpleNamespace(time_left="1s"),
                    tool_call=None,
                    server_content=None,
                )
            else:
                await asyncio.sleep(0.05)

    class FakeCM:
        async def __aenter__(self):
            return FakeSession()

        async def __aexit__(self, *_a):
            return False

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(live=SimpleNamespace(connect=lambda **_kw: FakeCM()))
    )

    class FakeMic:
        def set_gated(self, _g: bool) -> None:
            pass

        def get_preroll(self):
            return []

        def read_frame(self, timeout: float = 0.05):
            time.sleep(min(timeout, 0.01))
            return np.zeros(1280, dtype=np.int16)

    def _paced_writer(chunk: np.ndarray, sr: int) -> None:
        time.sleep(chunk.size / float(sr))

    player = StreamingAudioPlayer(sample_rate=24000, chunk_ms=25, output_writer=_paced_writer)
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
    assert AssistantState.SPEAKING in states
    assert states[-1] == AssistantState.LISTENING


def test_key_pool_rotation_tries_all_keys_beyond_two() -> None:
    pool = GeminiKeyPool(["k1", "k2", "k3"], default_cooldown_seconds=60.0)
    tried: list[str] = []

    class _FakeRunner(GeminiLiveSessionRunner):
        async def _run_async(self, **_kw) -> str:
            tried.append(self._api_key)
            if self._api_key in ("k1", "k2"):
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return "user_ended"

    runner = _FakeRunner(
        config=GeminiLiveConfig(),
        registry=CommandRegistry(),
        api_key="k1",
        key_pool=pool,
    )
    player = StreamingAudioPlayer(output_writer=lambda _c, _sr: None)
    reason = runner.run_session(
        stop_event=threading.Event(),
        mic=SimpleNamespace(),
        player=player,
    )
    assert reason == "user_ended"
    assert tried == ["k1", "k2", "k3"]


def test_passive_screen_share_skips_while_ui_tool_is_executing() -> None:
    started = threading.Event()
    release = threading.Event()
    reg = CommandRegistry()
    reg.register(_SlowUIPlugin("open_app", started, release))
    screen_captures: list[int] = []

    class FakeSession:
        def __init__(self) -> None:
            self._turn = 0

        async def send_realtime_input(self, **_kwargs) -> None:
            pass

        async def send_tool_response(self, **_kwargs) -> None:
            pass

        async def receive(self):
            self._turn += 1
            if self._turn == 1:
                yield SimpleNamespace(
                    go_away=None,
                    server_content=None,
                    tool_call=SimpleNamespace(
                        function_calls=[SimpleNamespace(id="u1", name="open_app", args={})]
                    ),
                )
                await asyncio.sleep(0.65)
                release.set()
                await asyncio.sleep(0.05)
                yield SimpleNamespace(
                    go_away=SimpleNamespace(time_left="1s"),
                    server_content=None,
                    tool_call=None,
                )
            else:
                await asyncio.sleep(0.05)

    class FakeCM:
        async def __aenter__(self):
            return FakeSession()

        async def __aexit__(self, *_a):
            return False

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(live=SimpleNamespace(connect=lambda **_kw: FakeCM()))
    )

    class FakeMic:
        def set_gated(self, _g: bool) -> None:
            pass

        def get_preroll(self):
            return []

        def read_frame(self, timeout: float = 0.05):
            time.sleep(min(timeout, 0.01))
            return np.zeros(1280, dtype=np.int16)

    def _capture() -> bytes:
        if started.is_set() and not release.is_set():
            screen_captures.append(1)
        return b"jpg"

    player = StreamingAudioPlayer(output_writer=lambda _c, _sr: None)
    runner = GeminiLiveSessionRunner(
        config=GeminiLiveConfig(
            screen_share_enabled=True,
            screen_fps_interval_seconds=0.5,
            idle_disconnect_seconds=30.0,
        ),
        registry=reg,
        api_key="k1",
        client_override=fake_client,
        screen_capture_fn=_capture,
    )
    reason = runner.run_session(stop_event=threading.Event(), mic=FakeMic(), player=player)
    player.stop()

    assert reason == "go_away"
    assert started.is_set()
    # Passive screen share loop must not fire while open_app is actively executing.
    assert screen_captures == []


def test_server_interrupt_clears_echo_tail_immediately() -> None:
    reg = CommandRegistry()
    # Soft user speech right after interrupt (rms ~0.015: below 0.024 echo gate, above 0.008 idle floor).
    soft_voice = np.full(1280, 500, dtype=np.int16)
    pcm_chunk = np.full(4800, 3000, dtype=np.int16).tobytes()
    sent_audio: list[np.ndarray] = []
    interrupted_sent = threading.Event()
    frames_after_interrupt: list[np.ndarray] = []

    class FakeSession:
        def __init__(self) -> None:
            self._turn = 0

        async def send_realtime_input(self, **kwargs) -> None:
            if "audio" in kwargs:
                arr = np.frombuffer(kwargs["audio"].data, dtype=np.int16)
                sent_audio.append(arr)
                if interrupted_sent.is_set():
                    frames_after_interrupt.append(arr)

        async def send_tool_response(self, **_kwargs) -> None:
            pass

        async def receive(self):
            self._turn += 1
            if self._turn == 1:
                yield SimpleNamespace(
                    go_away=None,
                    tool_call=None,
                    server_content=SimpleNamespace(
                        interrupted=False,
                        model_turn=SimpleNamespace(
                            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=pcm_chunk))]
                        ),
                        input_transcription=None,
                        output_transcription=None,
                        turn_complete=False,
                    ),
                )
                await asyncio.sleep(0.06)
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
                interrupted_sent.set()
                await asyncio.sleep(0.08)
                yield SimpleNamespace(
                    go_away=SimpleNamespace(time_left="1s"),
                    tool_call=None,
                    server_content=None,
                )
            else:
                await asyncio.sleep(0.05)

    class FakeCM:
        async def __aenter__(self):
            return FakeSession()

        async def __aexit__(self, *_a):
            return False

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(live=SimpleNamespace(connect=lambda **_kw: FakeCM()))
    )

    class FakeMic:
        def set_gated(self, _g: bool) -> None:
            pass

        def get_preroll(self):
            return []

        def read_frame(self, timeout: float = 0.05):
            time.sleep(min(timeout, 0.01))
            return soft_voice if interrupted_sent.is_set() else np.zeros(1280, dtype=np.int16)

    def _paced_writer(chunk: np.ndarray, sr: int) -> None:
        time.sleep(chunk.size / float(sr))

    player = StreamingAudioPlayer(sample_rate=24000, chunk_ms=25, output_writer=_paced_writer)
    runner = GeminiLiveSessionRunner(
        config=GeminiLiveConfig(idle_disconnect_seconds=30.0),
        registry=reg,
        api_key="k1",
        client_override=fake_client,
    )
    reason = runner.run_session(stop_event=threading.Event(), mic=FakeMic(), player=player)
    player.stop()

    assert reason == "go_away"
    assert frames_after_interrupt
    # Immediately after server interrupt, soft speech must pass through ungated (non-zero).
    assert any(int(np.max(np.abs(f))) > 0 for f in frames_after_interrupt[:3])


def test_prompts_reference_only_valid_enabled_tools() -> None:
    cfg = JarvisConfig()
    reg = create_default_registry(cfg)
    by_name = {p.spec.name: p.spec.risk for p in reg.plugins}
    known_tools = {k for k, v in by_name.items() if v != RiskLevel.DISABLED} | {
        "run_extended_tool",
        "end_session",
    }
    allowed_non_tools = {
        "expected_name",
        "mark_id",
        "tool_name",
        "args_json",
        "needs_confirmation",
        "press_enter",
        "clear_first",
        "user_cursor",
        "play_song",
        "open_playlist",
        "liked_songs",
        "play_pause",
        "click_element",
        "fill_input",
        "read_page",
        "list_tabs",
        "switch_tab",
        "close_tab",
        "launch_cdp",
        "click_text",
    }
    for name, prompt in (
        ("_LIVE_SYSTEM_PROMPT", _LIVE_SYSTEM_PROMPT),
        ("_JARVIS_LIVE_PROMPT", _JARVIS_LIVE_PROMPT),
        ("_ULTRON_LIVE_PROMPT", _ULTRON_LIVE_PROMPT),
        ("_COMMON_LIVE_RULES", _COMMON_LIVE_RULES),
    ):
        tokens = set(re.findall(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", prompt))
        unknown = sorted(t for t in tokens if t not in known_tools and t not in allowed_non_tools)
        assert not unknown, f"{name} references unknown/disabled tools: {unknown}"

    assert "expected_name" in _COMMON_LIVE_RULES
    assert "learn_lesson" in _COMMON_LIVE_RULES

    slim = build_function_declarations(reg, slim_mode=True)
    full = build_function_declarations(reg, slim_mode=False)
    assert len(slim) == 33
    assert len(full) == 63


def test_controller_set_mode_and_persona_clear_wake_event_and_level() -> None:
    sm = AssistantStateMachine()
    levels: list[float] = []
    ctrl = JarvisController(
        config=JarvisConfig(),
        state_machine=sm,
        mic=SimpleNamespace(),
        wakeword=None,
        recorder=None,
        transcriber=None,
        router=None,
        tts=SimpleNamespace(),
        chimes=SimpleNamespace(),
        live_runner=SimpleNamespace(set_persona=lambda _p: None, set_slim_toolset=lambda v: v),
        stream_player=SimpleNamespace(clear=lambda: None),
        active_mode="gemini_live",
        persona="jarvis",
    )
    ctrl.audio_level_changed.connect(levels.append)

    # set_mode clears pending wake event and resets audio level.
    sm.on_wake()
    ctrl._wake_event.set()
    ctrl.set_mode("local")
    assert ctrl._wake_event.is_set() is False
    assert levels[-1] == 0.0
    assert sm.state == AssistantState.IDLE

    # set_persona interrupts active state, clears wake event, and resets level.
    levels.clear()
    sm.on_wake()
    ctrl._wake_event.set()
    ctrl.set_persona("ultron")
    assert ctrl._wake_event.is_set() is False
    assert levels[-1] == 0.0
    assert sm.state == AssistantState.IDLE

    # set_slim_toolset updates config and forwards to runner.
    assert ctrl.set_slim_toolset(False) is False
    assert ctrl._config.gemini_live.slim_toolset is False
    assert ctrl.set_slim_toolset(True) is True
    assert ctrl._config.gemini_live.slim_toolset is True


def test_drain_pending_tools_waits_for_in_flight_ui_worker_on_go_away() -> None:
    started = threading.Event()
    release = threading.Event()
    tool_responses: list = []
    reg = CommandRegistry()
    reg.register(_SlowUIPlugin("open_app", started, release))

    class FakeSession:
        def __init__(self) -> None:
            self._turn = 0

        async def send_realtime_input(self, **_kwargs) -> None:
            pass

        async def send_tool_response(self, function_responses) -> None:
            tool_responses.extend(function_responses)

        async def receive(self):
            self._turn += 1
            if self._turn == 1:
                yield SimpleNamespace(
                    go_away=None,
                    server_content=None,
                    tool_call=SimpleNamespace(
                        function_calls=[SimpleNamespace(id="u2", name="open_app", args={})]
                    ),
                )
                # Wait until _ui_worker has popped open_app (ui_queue is now empty, ui_busy=True).
                while not started.is_set():
                    await asyncio.sleep(0.01)
                # Release open_app shortly after go_away so _drain_pending_tools must wait for it.
                threading.Timer(0.12, release.set).start()
                yield SimpleNamespace(
                    go_away=SimpleNamespace(time_left="2s"),
                    server_content=None,
                    tool_call=None,
                )
            else:
                await asyncio.sleep(0.05)

    class FakeCM:
        async def __aenter__(self):
            return FakeSession()

        async def __aexit__(self, *_a):
            return False

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(live=SimpleNamespace(connect=lambda **_kw: FakeCM()))
    )

    class FakeMic:
        def set_gated(self, _g: bool) -> None:
            pass

        def get_preroll(self):
            return []

        def read_frame(self, timeout: float = 0.05):
            time.sleep(min(timeout, 0.01))
            return np.zeros(1280, dtype=np.int16)

    player = StreamingAudioPlayer(output_writer=lambda _c, _sr: None)
    runner = GeminiLiveSessionRunner(
        config=GeminiLiveConfig(idle_disconnect_seconds=30.0),
        registry=reg,
        api_key="k1",
        client_override=fake_client,
    )
    reason = runner.run_session(stop_event=threading.Event(), mic=FakeMic(), player=player)
    player.stop()

    assert reason == "go_away"
    assert len(tool_responses) == 1
    assert tool_responses[0].name == "open_app"
    assert tool_responses[0].response["ok"] is True

