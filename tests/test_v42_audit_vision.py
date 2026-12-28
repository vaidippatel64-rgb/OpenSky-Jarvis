"""Regression tests for v4.2 Vision, Hybrid Thinking, Ghost Cursor, UI & Takeover audit fixes."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace
from unittest.mock import patch

from jarvis.commands.base import CommandResult
from jarvis.commands.registry import CommandRegistry
from jarvis.commands.ui_control import ClickMarkPlugin, UIAutomationGuard
from jarvis.events import AssistantState, StateSnapshot
from jarvis.live.quota import GeminiKeyPool
from jarvis.services.takeover import HumanTakeoverMonitor
from jarvis.vision.ocr import OCRWord
from jarvis.vision.som import (
    MarkRegistry,
    ScreenMark,
    is_hybrid_ocr_window,
    merge_ocr_marks,
)
from jarvis.vision.vision_agent import VisionActionAgent, _extract_json_object


def test_extract_json_object_handles_think_tags_prose_and_inline_fences() -> None:
    raw_prose = 'Sure, here is my decision: {"status":"done","action":"none","args":{},"summary":"All set {ok}."} Hope that helps!'
    parsed = _extract_json_object(raw_prose)
    assert parsed["status"] == "done"
    assert parsed["summary"] == "All set {ok}."

    raw_fenced = (
        "<think>Checking screen coordinates carefully.</think>\n"
        "Next step:\n"
        "```json\n"
        '{"status":"continue","action":"scroll_screen","args":{"direction":"down"},"summary":"Scroll down"}\n'
        "```\n"
        "Proceeding."
    )
    parsed2 = _extract_json_object(raw_fenced)
    assert parsed2["action"] == "scroll_screen"
    assert parsed2["args"] == {"direction": "down"}


def test_vision_agent_key_rotation_marks_last_key_and_tries_three_keys() -> None:
    guard = UIAutomationGuard(enabled=True)
    marks = MarkRegistry()
    reg = CommandRegistry()
    pool = GeminiKeyPool(["k1", "k2", "k3"], default_cooldown_seconds=60.0)
    tried: list[str] = []

    class _FakeClient:
        def __init__(self, api_key: str):
            self._key = api_key
            self.models = self

        def generate_content(self, **_kwargs):
            tried.append(self._key)
            if self._key in ("k1", "k2"):
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return SimpleNamespace(text='{"status":"done","action":"none","args":{},"summary":"ok"}')

    agent = VisionActionAgent(lambda: reg, guard, marks, key_pool=pool)
    with patch("google.genai.Client", _FakeClient):
        out = agent._default_model_call(b"jpg", "test")
    assert tried == ["k1", "k2", "k3"]
    assert '"status":"done"' in out

    # When ALL keys hit 429, the final key must also be marked rate-limited before local fallback.
    pool2 = GeminiKeyPool(["a1", "a2"], default_cooldown_seconds=60.0)

    class _AllFailClient:
        def __init__(self, api_key: str):
            self._key = api_key
            self.models = self

        def generate_content(self, **_kwargs):
            raise RuntimeError("429 quota exceeded")

    fb_agent = VisionActionAgent(
        lambda: reg,
        guard,
        marks,
        key_pool=pool2,
        local_thinking_fallback=True,
        local_model_call_fn=lambda _p: '{"status":"done","action":"none","args":{},"summary":"local"}',
    )
    with patch("google.genai.Client", _AllFailClient):
        fb_agent._default_model_call(b"jpg", "test")
    assert pool2.has_available_key() is False
    assert pool2.next_available_key() is None
    assert fb_agent._last_brain_used == "local_thinking"

    # Subsequent call when all keys are cooling down must skip Gemini and hit local thinking directly.
    with patch("google.genai.Client", side_effect=AssertionError("Should not call Gemini while all keys cooling down")):
        out_fast = fb_agent._default_model_call(b"jpg", "test2")
    assert '"summary":"local"' in out_fast


def test_vision_agent_aborts_before_executing_action_if_takeover_fires_during_model() -> None:
    guard = UIAutomationGuard(enabled=True)
    marks = MarkRegistry()
    marks.update([ScreenMark(1, "Save", "Button", 500, 500, 460, 480, 540, 520, "Notepad")])
    reg = CommandRegistry()
    clicks: list[tuple[float, float]] = []
    reg.register(ClickMarkPlugin(guard, marks, click_fn=lambda x, y, *_a: clicks.append((x, y))))

    def _model_with_takeover(_jpeg: bytes, _prompt: str) -> str:
        guard.trigger_takeover("double_esc")
        return '{"status":"continue","action":"click_mark","args":{"mark_id":1},"summary":"Click Save"}'

    agent = VisionActionAgent(
        lambda: reg,
        guard,
        marks,
        capture_fn=lambda _lc: (b"jpg", marks.compact_legend(), "Notepad"),
        model_call_fn=_model_with_takeover,
        sleep_fn=lambda _s: None,
    )
    res = agent.run("Click Save", max_steps=3)
    assert res.success is False
    assert res.data["aborted"] is True
    assert clicks == []


def test_vision_agent_default_capture_formats_foreground_window_dict() -> None:
    guard = UIAutomationGuard(enabled=True)
    marks = MarkRegistry()
    reg = CommandRegistry()
    agent = VisionActionAgent(lambda: reg, guard, marks)
    with (
        patch("jarvis.vision.vision_agent.collect_screen_marks", return_value=[]),
        patch("jarvis.vision.vision_agent.capture_screen_jpeg", return_value=b"jpg"),
        patch(
            "jarvis.vision.vision_agent.get_foreground_window_info",
            return_value={"title": "Amazon.in - Brave", "process": "brave.exe"},
        ),
    ):
        _jpeg, _legend, win_title = agent._default_capture(None)
    assert win_title == "Amazon.in - Brave (brave.exe)"


def test_som_phrase_grouping_preserves_narrow_words_and_tight_substring_ranking() -> None:
    assert is_hybrid_ocr_window("app.py - Code") is True
    assert is_hybrid_ocr_window("Visual Studio Code") is True
    assert is_hybrid_ocr_window("QR Barcode Scanner") is False

    # Narrow 1-char word "I" (width=4 norm units) must NOT be dropped before phrase grouping!
    words = [
        OCRWord("I", 302, 340, 300, 328, 304, 352, line=1),
        OCRWord("Love", 328, 340, 310, 328, 346, 352, line=1),
        OCRWord("You", 370, 340, 352, 328, 388, 352, line=1),
    ]
    merged = merge_ocr_marks([], words, group_phrases=True, content_pane_only=True)
    assert [m.name for m in merged] == ["I Love You"]

    # Tighter substring match ("Play Music") must outrank noisier longer match.
    reg = MarkRegistry()
    reg.update(
        [
            ScreenMark(1, "Play Store and Downloads History", "Button", 100, 100, 60, 80, 140, 120, "App"),
            ScreenMark(2, "Play Music", "Button", 200, 100, 160, 80, 240, 120, "App"),
        ]
    )
    best = reg.find_best_by_name("Play")
    assert best is not None and best.id == 2


def test_takeover_bot_grace_handles_double_click_timing_and_clock_skew() -> None:
    guard = UIAutomationGuard(enabled=True)
    now = [100.0]
    cursor = [(500, 500)]
    monitor = HumanTakeoverMonitor(
        guard,
        cursor_pos_fn=lambda: cursor[0],
        key_down_fn=lambda _vk: False,
        release_keys_fn=lambda: None,
        screen_size_fn=lambda: (1000, 1000),
        clock_fn=lambda: now[0],
    )
    # Default grace covers win32_click double_click + restore (~85ms) with headroom.
    assert monitor._bot_grace_seconds >= 0.15

    # Forward clock skew where now < bts must NOT permanently silence mouse override!
    with monitor.activity_scope():
        guard.record_bot_cursor(200, 200)
        bts = guard.last_bot_cursor()[2]
        now[0] = bts - 10.0  # Simulate skewed earlier clock
        assert monitor.poll_once() is None  # first poll consumes bts if cursor matches? Wait: cursor=(500,500)
        cursor[0] = (900, 900)
        # On next poll, negative delta must NOT keep suppressing takeover.
        assert monitor.poll_once() == "mouse_override"


def test_ui_overlays_stop_timers_cleanly_and_tray_respects_language_mode() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from jarvis.ui.click_ripple import ClickRippleOverlay
    from jarvis.ui.ghost_cursor import JarvisCursorOverlay
    from jarvis.ui.hud import HolographicHUDWidget
    from jarvis.ui.orb import JarvisOrbWidget
    from jarvis.ui.spotlight import SpotlightOverlay
    from jarvis.ui.tray import JarvisTray

    _app = QApplication.instance() or QApplication([])

    # Ghost cursor: stale action label cleared on re-activation, fade uses standby opacity, stop() halts timer.
    cursor = JarvisCursorOverlay(persona="jarvis", home_pos_provider=lambda: (float("nan"), 100.0))
    cursor.move_and_click_normalized(500, 500, "OldClick")
    cursor._action_until = time.monotonic() - 1.0
    cursor.stop()
    assert cursor._timer.isActive() is False
    assert cursor._phase == "idle"
    cursor.set_snapshot(StateSnapshot(state=AssistantState.LISTENING, generation=2))
    assert cursor._action_label == ""
    assert cursor._label == "Listening"
    cursor._opacity = 0.94
    cursor.set_snapshot(StateSnapshot(state=AssistantState.IDLE, generation=2))
    assert cursor._fade_start_opacity == 0.94
    cursor.stop()
    assert cursor._timer.isActive() is False

    # HUD: hide stops refresh timer cleanly (no background psutil polling leak).
    hud = HolographicHUDWidget(persona="jarvis")
    assert hud.toggle_visibility() is True
    assert hud._refresh_timer.isActive() is True
    hud.hide()
    assert hud._refresh_timer.isActive() is False
    hud.stop()

    # Orb, ClickRipple, Spotlight stop cleanly.
    orb = JarvisOrbWidget(persona="jarvis")
    assert orb._timer.isActive() is True
    orb.stop()
    assert orb._timer.isActive() is False

    ripple = ClickRippleOverlay(persona="jarvis")
    ripple.show_at_normalized(400, 400)
    assert ripple._timer.isActive() is True
    ripple.stop()
    assert ripple._timer.isActive() is False

    spot = SpotlightOverlay(persona="jarvis")
    spot.show_box_normalized(100, 100, 300, 300)
    assert spot._timer.isActive() is True
    spot.stop()
    assert spot._timer.isActive() is False

    # Tray checks configured language_mode instead of hardcoding English.
    tray = JarvisTray(has_gemini_key=True, language_mode="hinglish")
    assert tray._lang_actions["hinglish"].isChecked() is True
    assert tray._lang_actions["en"].isChecked() is False


def test_vision_agent_retries_v1beta_on_404_and_sets_fast_ollama_options() -> None:
    guard = UIAutomationGuard(enabled=True)
    marks = MarkRegistry()
    reg = CommandRegistry()
    pool = GeminiKeyPool(["k1"], default_cooldown_seconds=60.0)
    seen_versions: list[str | None] = []

    class _Fake404ThenOkClient:
        def __init__(self, api_key: str, http_options=None):
            self._ver = getattr(http_options, "api_version", None) if http_options is not None else None
            seen_versions.append(self._ver)
            self.models = self

        def generate_content(self, **_kwargs):
            if self._ver != "v1beta":
                raise RuntimeError("404 NOT_FOUND: model not found on v1")
            return SimpleNamespace(text='{"status":"done","action":"none","args":{},"summary":"via v1beta"}')

    agent = VisionActionAgent(lambda: reg, guard, marks, key_pool=pool)
    with patch("google.genai.Client", _Fake404ThenOkClient):
        out = agent._default_model_call(b"jpg", "test")
    assert seen_versions == [None, "v1beta"]
    assert '"summary":"via v1beta"' in out
    assert agent._last_brain_used == "gemini_thinking"

    captured: dict = {}

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"message": {"content": '{"status":"done","action":"none","args":{},"summary":"ok"}'}}

    def _fake_post(url: str, json: dict, timeout: float):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return _FakeResp()

    with patch("jarvis.vision.vision_agent.httpx.post", side_effect=_fake_post):
        out_local = agent._call_local_thinking_model("goal")
    assert '"status":"done"' in out_local
    assert captured["json"]["think"] is False
    assert captured["json"]["keep_alive"] == "15m"
    assert captured["timeout"] == 20.0

