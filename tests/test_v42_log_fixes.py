"""Regression tests for the v4.2.1 log-hardening fixes."""

from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from jarvis.commands.registry import CommandRegistry, create_default_registry
from jarvis.commands.spotify import SpotifyActionPlugin
from jarvis.commands.ui_control import (
    ClickScreenPlugin,
    PressKeyPlugin,
    RunUIStepsPlugin,
    ScrollScreenPlugin,
    UIAutomationGuard,
    _ensure_cursor_in_scrollable_area,
)
from jarvis.commands.whatsapp import WhatsAppActionPlugin
from jarvis.config import GeminiLiveConfig, JarvisConfig
from jarvis.live.gemini_live import build_live_config, execute_live_tool_call
from jarvis.live.quota import GeminiKeyPool
from jarvis.vision.ocr import OCRResult, OCRWord
from jarvis.vision.som import MarkRegistry
from jarvis.vision.ui_tree import UIElementMatch
from jarvis.vision.vision_agent import VisionActionAgent


def test_vision_agent_default_model_fallback_chain_and_fast_ollama_fallback() -> None:
    cfg = JarvisConfig()
    assert cfg.gemini_live.vision_model == "gemini-3.5-flash-lite"

    reg = CommandRegistry()
    guard = UIAutomationGuard(enabled=True)
    marks = MarkRegistry()
    pool = GeminiKeyPool(["k1"], default_cooldown_seconds=60.0)
    calls: list[tuple[str | None, str]] = []

    class _FallbackClient:
        def __init__(self, api_key: str, http_options=None):
            self._ver = getattr(http_options, "api_version", None) if http_options is not None else None
            self.models = self

        def generate_content(self, **kwargs):
            model = kwargs["model"]
            calls.append((self._ver, model))
            if model == "gemini-3.5-flash-lite":
                raise RuntimeError("404 NOT_FOUND: model no longer available")
            return SimpleNamespace(text='{"status":"done","action":"none","args":{},"summary":"fallback ok"}')

    agent = VisionActionAgent(lambda: reg, guard, marks, key_pool=pool)
    assert agent._model == "gemini-3.5-flash-lite"
    with patch("google.genai.Client", _FallbackClient):
        out = agent._default_model_call(b"jpg", "goal")
    assert '"summary":"fallback ok"' in out
    assert calls == [
        (None, "gemini-3.5-flash-lite"),
        ("v1beta", "gemini-3.5-flash-lite"),
        (None, "gemini-2.5-flash-lite"),
    ]
    assert agent._last_brain_used == "gemini_thinking"

    # Local Ollama timeout falls back to fast model with shorter timeout and compact prompt.
    post_calls: list[dict] = []

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"message": {"content": '{"status":"done","action":"none","args":{},"summary":"fast local"}'}}

    def _fake_post(url: str, json: dict, timeout: float):
        post_calls.append({"url": url, "json": json, "timeout": timeout})
        if json["model"] == "qwen3.5:9b":
            raise httpx.ReadTimeout("timed out")
        return _FakeResp()

    long_prompt = "X" * 4000
    with patch("jarvis.vision.vision_agent.httpx.post", side_effect=_fake_post):
        local_out = agent._call_local_thinking_model(long_prompt)
    assert '"summary":"fast local"' in local_out
    assert len(post_calls) == 2
    assert post_calls[0]["json"]["model"] == "qwen3.5:9b"
    assert post_calls[0]["timeout"] == 20.0
    assert post_calls[0]["json"]["options"]["num_predict"] == 256
    assert post_calls[1]["json"]["model"] == "qwen2.5:3b"
    assert post_calls[1]["timeout"] == 20.0
    assert len(post_calls[1]["json"]["messages"][0]["content"]) == 2400


def test_dry_run_tool_instruction_and_ui_indicators() -> None:
    guard = UIAutomationGuard(enabled=True, dry_run=True)
    reg = CommandRegistry()
    reg.register(ScrollScreenPlugin(guard, scroll_fn=lambda *_a: None))

    payload = asyncio.run(execute_live_tool_call(reg, "scroll_screen", {"direction": "down", "amount": 5}))
    assert payload["ok"] is True
    assert payload["dry_run_blocked"] is True
    assert "Dry-Run" in payload["instruction"]

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from jarvis.ui.ghost_cursor import JarvisCursorOverlay
    from jarvis.ui.tray import JarvisTray

    _app = QApplication.instance() or QApplication([])
    cursor = JarvisCursorOverlay(persona="jarvis")
    cursor.set_dry_run(True)
    assert cursor._dry_run is True
    assert cursor._width >= 296
    cursor.set_dry_run(False)
    assert cursor._dry_run is False

    tray = JarvisTray(has_gemini_key=True, dry_run_enabled=False)
    emitted: list[bool] = []
    tray.dry_run_toggled.connect(emitted.append)
    tray.set_dry_run(True)
    assert tray._dry_run_action.isChecked() is True
    assert emitted == []


def test_spotify_low_x_ocr_and_track_number_playback() -> None:
    guard = UIAutomationGuard(enabled=True)
    uris: list[str] = []
    clicks: list[tuple[float, float, str, bool]] = []

    fake_ocr = SimpleNamespace(
        recognize_screen=lambda: OCRResult(
            text="25 Paaro",
            words=[
                OCRWord("25", 88, 520, 76, 510, 100, 530, line=0),
                OCRWord("Paaro", 155, 520, 125, 508, 185, 532, line=0),
            ],
            lines=["25 Paaro"],
        )
    )
    plugin = SpotifyActionPlugin(
        guard,
        ocr_engine=fake_ocr,
        focus_fn=lambda: True,
        open_uri_fn=uris.append,
        click_fn=lambda x, y, b, dbl: clicks.append((x, y, b, dbl)),
        type_fn=lambda *_a: None,
        press_fn=lambda *_a: None,
        sleep_fn=lambda _s: None,
    )

    # Song at x=155 (< 220) is found via OCR fast path without leaving the playlist.
    r_song = plugin.execute({"action": "play_song", "query": "Paaro"})
    assert r_song.success is True
    assert r_song.data["fast_path"] is True
    assert uris == []
    assert clicks[-1] == (155, 520, "left", True)

    # Track number 25 at x=88 is single-clicked directly.
    r_num = plugin.execute({"action": "play_song", "track_number": 25})
    assert r_num.success is True
    assert r_num.data["track_number"] == 25
    assert clicks[-1] == (88, 520, "left", False)

    # Query string 'song number 25' also routes to track number lookup.
    r_num_q = plugin.execute({"action": "play_song", "query": "song number 25"})
    assert r_num_q.success is True
    assert r_num_q.data["track_number"] == 25

    # Missing track number does NOT navigate away to spotify:search:99.
    r_miss = plugin.execute({"action": "play_song", "track_number": 99})
    assert r_miss.success is False
    assert r_miss.data["found"] is False
    assert uris == []

    # Direct regex matching.
    reg = create_default_registry(JarvisConfig())
    m = reg.match_direct("play song 25 on spotify")
    assert m is not None and m[0].spec.name == "spotify_action"
    assert m[1]["track_number"] == 25


def test_click_screen_accepts_x_and_y_coordinate_aliases() -> None:
    guard = UIAutomationGuard(enabled=True)
    clicks: list[tuple[float, float, str, bool]] = []
    plugin = ClickScreenPlugin(
        guard,
        click_fn=lambda x, y, btn, dbl: clicks.append((x, y, btn, dbl)),
    )
    res = plugin.execute({"x_coordinate": 95, "y_coordinate": 625})
    assert res.success is True
    assert clicks == [(95.0, 625.0, "left", False)]


def test_whatsapp_draft_clears_existing_text_and_supports_clear_draft() -> None:
    guard = UIAutomationGuard(enabled=True)
    pressed: list[str] = []
    typed: list[tuple[str, bool]] = []
    locator = SimpleNamespace(
        find_elements=lambda query="", **_kw: (
            [UIElementMatch("Type a message", "Edit", 620, 900, 300, 40, "WhatsApp")]
            if query == "Type a message"
            else [UIElementMatch("Priya Group", "ListItem", 180, 260, 200, 60, "WhatsApp")]
        )
    )
    wa = WhatsAppActionPlugin(
        guard,
        locator,
        window_focus_fn=lambda: True,
        click_fn=lambda *_a: None,
        type_fn=lambda text, enter: typed.append((text, enter)),
        press_fn=pressed.append,
        sleep_fn=lambda _s: None,
    )

    # Default draft_message clears existing draft before typing.
    r_replace = wa.execute({"action": "draft_message", "contact": "Priya Group", "message": "New draft"})
    assert r_replace.success is True
    assert pressed == ["ctrl+a", "backspace"]
    assert typed[-1] == ("New draft", False)

    # append=True skips clearing.
    pressed.clear()
    r_append = wa.execute(
        {"action": "draft_message", "contact": "Priya Group", "message": " more", "append": True}
    )
    assert r_append.success is True
    assert pressed == []

    # clear_draft clears cleanly.
    pressed.clear()
    r_clear = wa.execute({"action": "clear_draft", "contact": "Priya Group"})
    assert r_clear.success is True
    assert r_clear.data["cleared"] is True
    assert pressed == ["ctrl+a", "backspace"]

    # draft_message with empty message clears instead of erroring.
    pressed.clear()
    r_empty = wa.execute({"action": "draft_message", "contact": "Priya Group", "message": ""})
    assert r_empty.success is True
    assert r_empty.data["cleared"] is True
    assert pressed == ["ctrl+a", "backspace"]

    # dry_run respects clear_draft.
    pressed.clear()
    guard.set_dry_run(True)
    r_dry = wa.execute({"action": "clear_draft", "contact": "Priya Group"})
    assert r_dry.success is True
    assert r_dry.data["dry_run"] is True
    assert pressed == []


def test_run_ui_steps_allows_10_and_rejects_13() -> None:
    guard = UIAutomationGuard(enabled=True)
    reg = CommandRegistry()
    reg.register(PressKeyPlugin(guard, press_fn=lambda _k: None))
    runner = RunUIStepsPlugin(guard, lambda: reg, sleep_fn=lambda _s: None)

    steps_10 = [{"tool": "wait_ms", "args": {"ms": 5}} for _ in range(10)]
    res_10 = runner.execute({"steps_json": json.dumps(steps_10)})
    assert res_10.success is True
    assert res_10.data["count"] == 10

    steps_13 = [{"tool": "wait_ms", "args": {"ms": 5}} for _ in range(13)]
    res_13 = runner.execute({"steps_json": json.dumps(steps_13)})
    assert res_13.success is False
    assert "12" in res_13.spoken_response


def test_scroll_recenter_handles_sidebars_and_preserves_center() -> None:
    guard = UIAutomationGuard(enabled=True)
    sent_positions: list[tuple[int, int]] = []

    def _run_case(px: int, py: int) -> None:
        sent_positions.clear()

        def _fake_get_cursor(pt_ref):
            pt_ref._obj.x = px
            pt_ref._obj.y = py
            return 1

        def _fake_metrics(idx: int) -> int:
            return 1000 if idx in (0, 1) else 0

        def _fake_send(inputs) -> None:
            for inp in inputs:
                sent_positions.append((int(inp.mi.dx), int(inp.mi.dy)))

        with (
            patch("jarvis.commands.ui_control.sys.platform", "win32"),
            patch("jarvis.commands.ui_control.ctypes.windll.user32.GetCursorPos", side_effect=_fake_get_cursor),
            patch("jarvis.commands.ui_control.ctypes.windll.user32.GetSystemMetrics", side_effect=_fake_metrics),
            patch("jarvis.commands.ui_control._send_inputs", side_effect=_fake_send),
            patch("jarvis.commands.ui_control.time.sleep", return_value=None),
        ):
            _ensure_cursor_in_scrollable_area(guard)

    _run_case(90, 500)
    assert sent_positions == [(round(500 * 65535 / 1000), round(500 * 65535 / 1000))]

    _run_case(920, 500)
    assert sent_positions == [(round(500 * 65535 / 1000), round(500 * 65535 / 1000))]

    _run_case(500, 500)
    assert sent_positions == []


def test_stark_lab_is_promoted_in_slim_mode() -> None:
    cfg = JarvisConfig()
    reg = create_default_registry(cfg)
    live_cfg = build_live_config(GeminiLiveConfig(slim_toolset=True), reg)
    slim_names = [d.name for d in live_cfg.tools[0].function_declarations]
    assert "stark_lab" in slim_names
