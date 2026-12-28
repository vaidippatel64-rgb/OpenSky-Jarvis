"""Tests for v4.0 Phase 1: Skydive speed, human takeover, spotlight, dry-run, cursor, and delta video."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

from jarvis.audio.stream_player import StreamingAudioPlayer
from jarvis.commands.base import CommandPlugin, CommandResult, CommandSpec, RiskLevel
from jarvis.commands.registry import CommandRegistry, create_default_registry
from jarvis.commands.ui_control import (
    ClickMarkPlugin,
    ClickScreenPlugin,
    ClickUIElementPlugin,
    HighlightScreenPlugin,
    PressKeyPlugin,
    RunUIStepsPlugin,
    ScrollScreenPlugin,
    TypeTextPlugin,
    UIAutomationGuard,
)
from jarvis.commands.whatsapp import WhatsAppActionPlugin
from jarvis.config import GeminiLiveConfig, JarvisConfig
from jarvis.live.gemini_live import (
    GeminiLiveSessionRunner,
    build_live_config,
    execute_live_tool_call,
)
from jarvis.services.takeover import VK_ESCAPE, HumanTakeoverMonitor
from jarvis.vision.screen import ScreenDeltaDetector, annotate_screen_grid
from jarvis.vision.som import MarkRegistry, ScreenMark
from jarvis.vision.ui_tree import UIElementMatch


def _sample_mark(mark_id: int = 3, name: str = "Settings") -> ScreenMark:
    return ScreenMark(
        id=mark_id,
        name=name,
        control_type="Button",
        x=300,
        y=400,
        left=260,
        top=375,
        right=340,
        bottom=425,
        window_title="Test",
    )


def test_human_takeover_double_esc_and_release() -> None:
    guard = UIAutomationGuard(enabled=True)
    now = [10.0]
    esc_down = [False]
    released: list[bool] = []
    reasons: list[str] = []

    monitor = HumanTakeoverMonitor(
        guard,
        on_takeover=reasons.append,
        cursor_pos_fn=lambda: (500, 500),
        key_down_fn=lambda vk: esc_down[0] if vk == VK_ESCAPE else False,
        release_keys_fn=lambda: released.append(True),
        clock_fn=lambda: now[0],
        double_esc_window=0.45,
    )

    # First tap + release.
    esc_down[0] = True
    assert monitor.poll_once() is None
    esc_down[0] = False
    assert monitor.poll_once() is None

    # Second tap too late (> 0.45s) should NOT trigger.
    now[0] += 0.60
    esc_down[0] = True
    assert monitor.poll_once() is None
    esc_down[0] = False
    assert monitor.poll_once() is None

    # Fast second tap (<= 0.45s) MUST trigger and release modifiers.
    now[0] += 0.25
    esc_down[0] = True
    assert monitor.poll_once() == "double_esc"
    assert guard.aborted is True
    assert guard.abort_reason == "double_esc"
    assert released == [True]
    assert reasons == ["double_esc"]


def test_human_takeover_mouse_override_and_bot_grace() -> None:
    guard = UIAutomationGuard(enabled=True)
    cursor = [(500, 500)]
    now = [100.0]
    reasons: list[str] = []
    released: list[bool] = []

    monitor = HumanTakeoverMonitor(
        guard,
        on_takeover=reasons.append,
        cursor_pos_fn=lambda: cursor[0],
        key_down_fn=lambda _vk: False,
        release_keys_fn=lambda: released.append(True),
        screen_size_fn=lambda: (1000, 1000),
        clock_fn=lambda: now[0],
        mouse_threshold_px=45,
        bot_grace_seconds=0.09,
    )

    # Idle mouse movement must NEVER trigger takeover.
    cursor[0] = (900, 900)
    assert monitor.poll_once() is None
    assert guard.aborted is False

    # Enter active UI automation scope at (500, 500).
    cursor[0] = (500, 500)
    with monitor.activity_scope():
        # Bot moves mouse to (200, 300) and records its move right inside grace.
        guard.record_bot_cursor(200, 300)
        now[0] = guard.last_bot_cursor()[2] + 0.02
        cursor[0] = (200, 300)
        assert monitor.poll_once() is None
        assert guard.aborted is False

        # Advance past bot grace; tiny jitter (<= 45px) ignored.
        now[0] += 0.25
        cursor[0] = (220, 310)
        assert monitor.poll_once() is None

        # User physically drags mouse > 45px -> instant takeover.
        cursor[0] = (320, 310)
        assert monitor.poll_once() == "mouse_override"
        assert guard.aborted is True
        assert released == [True]
        assert reasons == ["mouse_override"]


def test_dry_run_mode_blocks_real_inputs_and_previews() -> None:
    guard = UIAutomationGuard(enabled=True, dry_run=True)
    marks = MarkRegistry()
    marks.update([_sample_mark(3, "Settings"), _sample_mark(9, "Delete file")])

    real_calls: list[str] = []
    highlights: list[tuple[float, float, float, float]] = []

    class FakeLocator:
        def find_elements(self, **_kw):
            return [
                UIElementMatch(
                    name="Settings",
                    control_type="Button",
                    x=300,
                    y=400,
                    width=80,
                    height=50,
                    window_title="Test",
                )
            ]

    click_mark = ClickMarkPlugin(
        guard,
        marks,
        click_fn=lambda *a: real_calls.append(f"mark:{a}"),
        on_highlight_visual=lambda l, t, r, b: highlights.append((l, t, r, b)),
    )
    click_screen = ClickScreenPlugin(
        guard,
        click_fn=lambda *a: real_calls.append(f"screen:{a}"),
        on_highlight_visual=lambda l, t, r, b: highlights.append((l, t, r, b)),
    )
    click_uia = ClickUIElementPlugin(
        guard,
        FakeLocator(),  # type: ignore[arg-type]
        click_fn=lambda *a: real_calls.append(f"uia:{a}"),
        on_highlight_visual=lambda l, t, r, b: highlights.append((l, t, r, b)),
    )
    type_p = TypeTextPlugin(guard, type_fn=lambda *a: real_calls.append(f"type:{a}"))
    scroll_p = ScrollScreenPlugin(guard, scroll_fn=lambda *a: real_calls.append(f"scroll:{a}"))
    press_p = PressKeyPlugin(guard, press_fn=lambda *a: real_calls.append(f"press:{a}"))
    wa_p = WhatsAppActionPlugin(
        guard,
        FakeLocator(),  # type: ignore[arg-type]
        window_focus_fn=lambda: (real_calls.append("wa_focus") or True),  # type: ignore[func-returns-value]
        launch_fn=lambda: real_calls.append("wa_launch"),
        click_fn=lambda *a: real_calls.append(f"wa_click:{a}"),
        type_fn=lambda *a: real_calls.append(f"wa_type:{a}"),
        press_fn=lambda *a: real_calls.append(f"wa_press:{a}"),
    )

    r_mark = click_mark.execute({"mark_id": 3})
    assert r_mark.success and r_mark.data["dry_run"] is True

    # Sensitive target still enforces confirmation prompt even in Dry-Run.
    r_sens = click_mark.execute({"mark_id": 9})
    assert not r_sens.success and r_sens.data["needs_confirmation"] is True

    r_scr = click_screen.execute({"x": 400, "y": 500, "target_description": "Play"})
    assert r_scr.success and r_scr.data["dry_run"] is True

    r_uia = click_uia.execute({"name": "Settings"})
    assert r_uia.success and r_uia.data["dry_run"] is True

    r_type = type_p.execute({"text": "hello", "press_enter": True})
    assert r_type.success and r_type.data["dry_run"] is True

    r_scroll = scroll_p.execute({"direction": "down", "amount": 2})
    assert r_scroll.success and r_scroll.data["dry_run"] is True

    r_press = press_p.execute({"keys": "ctrl+t"})
    assert r_press.success and r_press.data["dry_run"] is True

    r_wa_open = wa_p.execute({"action": "open_chat", "contact": "Friend Circle"})
    assert r_wa_open.success and r_wa_open.data["dry_run"] is True

    r_wa_draft = wa_p.execute({"action": "draft_message", "contact": "Alex", "message": "Hey"})
    assert r_wa_draft.success and r_wa_draft.data["dry_run"] is True

    r_wa_send_unconf = wa_p.execute({"action": "send_message", "contact": "Alex", "message": "Hey"})
    assert not r_wa_send_unconf.success and r_wa_send_unconf.data["needs_confirmation"] is True

    r_wa_send_conf = wa_p.execute(
        {"action": "send_message", "contact": "Alex", "message": "Hey", "confirmed": True}
    )
    assert r_wa_send_conf.success and r_wa_send_conf.data["dry_run"] is True
    assert r_wa_send_conf.data["sent"] is False

    assert real_calls == []
    assert len(highlights) == 3


def test_highlight_screen_plugin_mark_uia_and_coords() -> None:
    marks = MarkRegistry()
    marks.update([_sample_mark(5, "Search")])
    boxes: list[tuple[float, float, float, float, str]] = []

    class FakeLocator:
        def find_elements(self, query="", **_kw):
            if "gaming" in query.lower():
                return [
                    UIElementMatch(
                        name="Gaming",
                        control_type="TabItem",
                        x=150,
                        y=300,
                        width=100,
                        height=40,
                        window_title="Settings",
                    )
                ]
            return []

    plugin = HighlightScreenPlugin(
        mark_registry=marks,
        locator=FakeLocator(),  # type: ignore[arg-type]
        on_highlight_visual=lambda l, t, r, b: boxes.append((l, t, r, b, "drawn")),
    )

    r1 = plugin.execute({"mark_id": 5})
    assert r1.success and r1.data["source"] == "mark"
    assert (r1.data["left"], r1.data["top"], r1.data["right"], r1.data["bottom"]) == (260, 375, 340, 425)

    r2 = plugin.execute({"name": "Gaming", "window": "Settings"})
    assert r2.success and r2.data["source"] == "uia"
    assert r2.data["left"] == 100 and r2.data["right"] == 200

    r3 = plugin.execute({"x": 500, "y": 600})
    assert r3.success and r3.data["source"] == "coordinates"
    assert (r3.data["left"], r3.data["top"], r3.data["right"], r3.data["bottom"]) == (475, 575, 525, 625)

    assert len(boxes) == 3


def test_run_ui_steps_chain_abort_confirmation_and_validation() -> None:
    guard = UIAutomationGuard(enabled=True)
    marks = MarkRegistry()
    marks.update([_sample_mark(2, "Search box"), _sample_mark(8, "Delete item")])
    events: list[str] = []

    reg = CommandRegistry()
    reg.register(ClickMarkPlugin(guard, marks, click_fn=lambda x, y, *_a: events.append(f"click:{x},{y}")))
    reg.register(TypeTextPlugin(guard, type_fn=lambda t, e: events.append(f"type:{t}:{e}")))
    reg.register(PressKeyPlugin(guard, press_fn=lambda k: events.append(f"key:{k}")))

    class StubMonitor:
        def __init__(self) -> None:
            self.active = False

        def activity_scope(self):
            from contextlib import contextmanager

            @contextmanager
            def _ctx():
                self.active = True
                try:
                    yield
                finally:
                    self.active = False

            return _ctx()

    mon = StubMonitor()
    runner = RunUIStepsPlugin(
        guard,
        lambda: reg,
        takeover_monitor=mon,
        sleep_fn=lambda _s: None,
    )

    # 1. Valid multi-step chain tracks last click (x, y).
    steps = [
        {"tool": "click_mark", "args": {"mark_id": 2}},
        {"tool": "wait_ms", "args": {"ms": 100}},
        {"tool": "type_text", "args": {"text": "jarvis", "press_enter": False}},
        {"tool": "press_key", "args": {"keys": "enter"}},
    ]
    res = runner.execute({"steps_json": json.dumps(steps)})
    assert res.success is True
    assert res.data["count"] == 4
    assert (res.data["x"], res.data["y"]) == (300.0, 400.0)
    assert events == ["click:300,400", "type:jarvis:False", "key:enter"]
    assert mon.active is False

    # 2. Rejects > 12 steps and disallowed tools.
    too_many = [{"tool": "wait_ms", "args": {"ms": 10}} for _ in range(13)]
    assert runner.execute({"steps_json": json.dumps(too_many)}).success is False
    bad_tool = [{"tool": "close_app", "args": {"app": "notepad"}}]
    assert runner.execute({"steps_json": json.dumps(bad_tool)}).success is False

    # 3. Halts immediately on needs_confirmation.
    events.clear()
    sens_steps = [
        {"tool": "click_mark", "args": {"mark_id": 2}},
        {"tool": "click_mark", "args": {"mark_id": 8}},
        {"tool": "press_key", "args": {"keys": "enter"}},
    ]
    sens_res = runner.execute({"steps_json": json.dumps(sens_steps)})
    assert sens_res.success is False
    assert sens_res.data["needs_confirmation"] is True
    assert sens_res.data["stopped_at_step"] == 1
    assert events == ["click:300,400"]

    # 4. Aborts mid-batch during wait_ms if takeover triggers.
    events.clear()

    def _trigger_during_sleep(_s: float) -> None:
        guard.trigger_takeover("mouse_override")

    abort_runner = RunUIStepsPlugin(
        guard,
        lambda: reg,
        takeover_monitor=mon,
        sleep_fn=_trigger_during_sleep,
    )
    abort_steps = [
        {"tool": "click_mark", "args": {"mark_id": 2}},
        {"tool": "wait_ms", "args": {"ms": 200}},
        {"tool": "type_text", "args": {"text": "should not run"}},
    ]
    abort_res = abort_runner.execute({"steps_json": json.dumps(abort_steps)})
    assert abort_res.success is False
    assert abort_res.data["aborted"] is True
    assert abort_res.data["abort_reason"] == "mouse_override"
    assert events == ["click:300,400"]

    # 5. Dry-run skips real input across the entire batch.
    events.clear()
    guard.set_dry_run(True)
    dry_res = runner.execute({"steps_json": json.dumps(steps)})
    assert dry_res.success is True
    assert dry_res.data["dry_run"] is True
    assert events == []


def test_delta_detector_and_cursor_overlay() -> None:
    detector = ScreenDeltaDetector(threshold=3.2, heartbeat_seconds=12.0)
    black = Image.new("RGB", (640, 360), (0, 0, 0))
    same = Image.new("RGB", (640, 360), (1, 1, 1))
    bright = Image.new("RGB", (640, 360), (40, 40, 40))

    assert detector.should_send(black, now=1.0) is True
    assert detector.should_send(same, now=2.0) is False
    assert detector.should_send(bright, now=3.0) is True
    assert detector.should_send(bright, now=4.0) is False
    assert detector.should_send(bright, now=16.0) is True  # Heartbeat expired.
    detector.reset()
    assert detector.should_send(bright, now=16.5) is True

    # Verify emerald-green cursor diamond is drawn around (500, 500).
    annotated = annotate_screen_grid(
        Image.new("RGB", (400, 300), (10, 10, 10)),
        show_grid=False,
        user_cursor=(500, 500),
    )
    arr = np.asarray(annotated)
    patch = arr[135:165, 185:215]
    emerald = (patch[:, :, 1] > 180) & (patch[:, :, 1] > patch[:, :, 0] + 60)
    assert bool(np.any(emerald))


def test_build_live_config_vad_and_cursor_in_look_at_screen() -> None:
    reg = create_default_registry(JarvisConfig())
    assert reg.get("highlight_screen") is not None
    assert reg.get("run_ui_steps") is not None

    rapid_cfg = build_live_config(GeminiLiveConfig(rapid_mode=True, vad_silence_ms=380, slim_toolset=False), reg)
    aad = rapid_cfg.realtime_input_config.automatic_activity_detection
    assert aad.silence_duration_ms == 380
    assert str(aad.end_of_speech_sensitivity).endswith("END_SENSITIVITY_HIGH")
    assert len(rapid_cfg.tools[0].function_declarations) >= 43
    decl_names = [d.name for d in rapid_cfg.tools[0].function_declarations]
    assert "highlight_screen" in decl_names and "run_ui_steps" in decl_names

    normal_cfg = build_live_config(GeminiLiveConfig(rapid_mode=False, vad_silence_ms=380), reg)
    aad_norm = normal_cfg.realtime_input_config.automatic_activity_detection
    assert aad_norm.silence_duration_ms == 800
    assert str(aad_norm.end_of_speech_sensitivity).endswith("END_SENSITIVITY_UNSPECIFIED")

    async def _noop_screen(**_kw) -> bool:
        return True

    cursor_sample = {"x": 420, "y": 510, "element_name": "Gaming", "control_type": "TabItem", "window": "Settings"}
    res = asyncio.run(
        execute_live_tool_call(
            reg,
            "look_at_screen",
            {},
            send_screen_fn=_noop_screen,
            get_cursor_info_fn=lambda: cursor_sample,
        )
    )
    assert res["ok"] is True
    assert res["user_cursor"] == cursor_sample


def test_gemini_live_two_lane_fifo_and_silent_scheduling() -> None:
    timeline: list[str] = []

    class SlowPressKey(CommandPlugin):
        @property
        def spec(self) -> CommandSpec:
            return CommandSpec(name="press_key", description="press", risk=RiskLevel.SAFE)

        @property
        def patterns(self):
            return []

        def execute(self, args):
            timeline.append("ui1_start")
            time.sleep(0.18)
            timeline.append("ui1_end")
            return CommandResult(success=True, spoken_response="Pressed.")

    class FastScroll(CommandPlugin):
        @property
        def spec(self) -> CommandSpec:
            return CommandSpec(name="scroll_screen", description="scroll", risk=RiskLevel.SAFE)

        @property
        def patterns(self):
            return []

        def execute(self, args):
            timeline.append("ui2_start")
            time.sleep(0.02)
            timeline.append("ui2_end")
            return CommandResult(success=True, spoken_response="Scrolled.")

    class InstantRead(CommandPlugin):
        @property
        def spec(self) -> CommandSpec:
            return CommandSpec(name="get_time", description="time", risk=RiskLevel.SAFE)

        @property
        def patterns(self):
            return []

        def execute(self, args):
            timeline.append("read_done")
            return CommandResult(success=True, spoken_response="12:00.")

    reg = CommandRegistry()
    reg.register(SlowPressKey())
    reg.register(FastScroll())
    reg.register(InstantRead())

    tool_responses = []

    class FakeSession:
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
                            SimpleNamespace(id="c1", name="press_key", args={"keys": "enter"}),
                            SimpleNamespace(id="c2", name="scroll_screen", args={"direction": "down"}),
                            SimpleNamespace(id="c3", name="get_time", args={}),
                        ]
                    ),
                )
                yield SimpleNamespace(
                    go_away=SimpleNamespace(time_left="2s"),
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
        config=GeminiLiveConfig(model="gemini-4-live", rapid_mode=True),
        registry=reg,
        api_key="test-key",
        client_override=fake_client,
    )
    reason = runner.run_session(threading.Event(), FakeMic(), player)
    player.stop()

    assert reason == "go_away"
    assert len(tool_responses) == 3

    # Strict FIFO on UI lane: press_key finishes before scroll_screen starts.
    assert timeline.index("ui1_end") < timeline.index("ui2_start")
    # Non-blocking read lane: get_time finishes BEFORE slow UI call completes.
    assert timeline.index("read_done") < timeline.index("ui1_end")

    by_id = {r.id: r for r in tool_responses}
    assert str(by_id["c1"].scheduling).endswith("SILENT")
    assert by_id["c2"].scheduling is None
    assert by_id["c3"].scheduling is None
