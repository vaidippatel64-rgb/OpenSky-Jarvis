"""Offline tests for Jarvis v4.2 (Stark Ghost Cursor, Hybrid Thinking Brain & Self-Verifying Clicks)."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from jarvis.commands.browser_tool import BrowserActionPlugin
from jarvis.commands.registry import CommandRegistry
from jarvis.commands.ui_control import ClickMarkPlugin, UIAutomationGuard, win32_click
from jarvis.integrations.browser_cdp import CDPBrowserClient
from jarvis.live.gemini_live import _SILENT_RAPID_TOOLS, LocalBargeInDetector, apply_idle_noise_gate
from jarvis.live.quota import GeminiKeyPool
from jarvis.vision.ocr import OCRResult, OCRWord
from jarvis.vision.som import MarkRegistry, ScreenMark
from jarvis.vision.vision_agent import VisionActionAgent


def test_click_mark_expected_name_auto_corrects_and_refuses_wrong_badge() -> None:
    guard = UIAutomationGuard(enabled=True)
    marks = MarkRegistry()
    marks.update(
        [
            ScreenMark(14, "Amazon", "Hyperlink", 200, 180, 160, 165, 240, 195, "Brave"),
            ScreenMark(34, "SWIPE", "Hyperlink", 420, 180, 380, 165, 460, 195, "Brave"),
        ]
    )
    clicks: list[tuple[float, float]] = []
    visuals: list[tuple[float, float, str]] = []
    fake_ocr = SimpleNamespace(
        recognize_screen=lambda: OCRResult(
            text="Create Invoice",
            words=[
                OCRWord("Create", 620, 310, 585, 296, 655, 324, line=0),
                OCRWord("Invoice", 700, 310, 662, 296, 738, 324, line=0),
            ],
            lines=["Create Invoice"],
        )
    )
    plugin = ClickMarkPlugin(
        guard,
        marks,
        click_fn=lambda x, y, *_a: clicks.append((x, y)),
        on_click_visual=lambda x, y, lbl="": visuals.append((x, y, lbl)),
        ocr_engine=fake_ocr,
    )

    # Misread badge 14 (Amazon) when expecting SWIPE -> auto-corrects to badge 34 (SWIPE)!
    res_swipe = plugin.execute({"mark_id": 14, "expected_name": "SWIPE"})
    assert res_swipe.success is True
    assert res_swipe.data["auto_corrected"] is True
    assert res_swipe.data["name"] == "SWIPE"
    assert clicks[-1] == (420, 180)
    assert visuals[-1] == (420, 180, "SWIPE")

    # Misread badge 14 when expecting Create Invoice -> falls back cleanly to OCR!
    res_ocr = plugin.execute({"mark_id": 14, "expected_name": "Create Invoice"})
    assert res_ocr.success is True
    assert res_ocr.data["auto_corrected"] is True
    assert res_ocr.data["via"] == "ocr"
    assert len(clicks) == 2

    # Unmatched expected_name -> REFUSES to click Amazon!
    count_before = len(clicks)
    res_miss = plugin.execute({"mark_id": 14, "expected_name": "NonExistentButton"})
    assert res_miss.success is False
    assert "Amazon" in res_miss.spoken_response
    assert len(clicks) == count_before


def test_win32_click_restores_cursor_and_records_bot_grace() -> None:
    guard = UIAutomationGuard(enabled=True)
    batches: list[list] = []
    recorded: list[tuple[float, float]] = []
    orig_record = guard.record_bot_cursor

    def _spy_record(x: float, y: float) -> None:
        recorded.append((round(x, 1), round(y, 1)))
        orig_record(x, y)

    guard.record_bot_cursor = _spy_record  # type: ignore[method-assign]

    def _fake_cursor_pos(ptr):
        ptr._obj.x = 192
        ptr._obj.y = 540
        return 1

    def _fake_metrics(idx: int) -> int:
        return 1920 if idx == 0 else 1080

    with (
        patch("jarvis.commands.ui_control.sys.platform", "win32"),
        patch("jarvis.commands.ui_control.ctypes.windll.user32.GetCursorPos", side_effect=_fake_cursor_pos),
        patch("jarvis.commands.ui_control.ctypes.windll.user32.GetSystemMetrics", side_effect=_fake_metrics),
        patch("jarvis.commands.ui_control._send_inputs", side_effect=lambda b: batches.append(list(b))),
        patch("jarvis.commands.ui_control.time.sleep", return_value=None),
    ):
        win32_click(500.0, 500.0, "left", False, restore_cursor=True, guard=guard)

    # First batch moves to target, second batch clicks down/up, final batch restores cursor!
    assert len(batches) == 3
    assert recorded and recorded[-1] == (100.0, 500.0)


def test_hybrid_thinking_brain_uses_thinking_config_and_falls_back_to_local_qwen() -> None:
    guard = UIAutomationGuard(enabled=True)
    marks = MarkRegistry()
    reg = CommandRegistry()
    pool = GeminiKeyPool(["k1"], default_cooldown_seconds=60.0)
    captured_cfgs: list = []

    class _FakeGeminiClient:
        def __init__(self, api_key: str):
            self.models = self

        def generate_content(self, **kwargs):
            captured_cfgs.append(kwargs.get("config"))
            return SimpleNamespace(text='{"status":"done","action":"none","args":{},"summary":"Analyzed laptops."}')

    agent = VisionActionAgent(
        lambda: reg,
        guard,
        marks,
        key_pool=pool,
        thinking_budget=1024,
        capture_fn=lambda _lc: (b"jpg", [], "Amazon"),
    )
    with patch("google.genai.Client", _FakeGeminiClient):
        res_cloud = agent.run("Analyze best laptop", max_steps=2)

    assert res_cloud.success is True
    assert res_cloud.data["brain_used"] == "gemini_thinking"
    assert captured_cfgs[0].thinking_config.thinking_budget == 1024

    # When Gemini fails, seamlessly fall back to local Ollama thinking model and strip <think> tags!
    class _FailingGeminiClient:
        def __init__(self, api_key: str):
            self.models = self

        def generate_content(self, **_kwargs):
            raise RuntimeError("429 quota exceeded")

    local_prompts: list[str] = []

    def _fake_local(prompt: str) -> str:
        local_prompts.append(prompt)
        return '<think>Let me analyze the OCR text carefully.</think>{"status":"done","action":"none","args":{},"summary":"Lenovo LOQ is best offline."}'

    fallback_agent = VisionActionAgent(
        lambda: reg,
        guard,
        marks,
        key_pool=pool,
        local_thinking_fallback=True,
        local_model_call_fn=_fake_local,
        capture_fn=lambda _lc: (b"jpg", [], "Amazon"),
    )
    with patch("google.genai.Client", _FailingGeminiClient):
        res_local = fallback_agent.run("Find best laptop", max_steps=2)

    assert res_local.success is True
    assert res_local.data["brain_used"] == "local_thinking"
    assert "Lenovo LOQ" in res_local.spoken_response
    assert len(local_prompts) == 1


def test_idle_noise_gate_blocks_room_chatter_and_keeps_speech_tail() -> None:
    frame = np.full(160, 400, dtype=np.int16)

    # Idle faint room noise is zeroed out.
    gated = apply_idle_noise_gate(frame, rms=0.004, speech_active=False, floor=0.008)
    assert int(np.max(np.abs(gated))) == 0

    # Quiet word ending during active speech tail is preserved!
    tail = apply_idle_noise_gate(frame, rms=0.004, speech_active=True, floor=0.008)
    assert np.array_equal(tail, frame)

    # Real user voice passes immediately even when previously idle.
    voice = apply_idle_noise_gate(frame, rms=0.02, speech_active=False, floor=0.008)
    assert np.array_equal(voice, frame)

    # scroll_screen must NOT be SILENT so Jarvis always speaks analysis after scrolling.
    assert "scroll_screen" not in _SILENT_RAPID_TOOLS
    assert "press_key" in _SILENT_RAPID_TOOLS


def test_local_barge_in_detector_interrupts_after_two_voice_frames() -> None:
    det = LocalBargeInDetector(rms_threshold=0.032, required_frames=2)

    # Single spike followed by silence must NOT false-trigger.
    assert det.feed(0.05, playback_active=True) is False
    assert det.feed(0.01, playback_active=True) is False

    # Two consecutive voice frames interrupt playback immediately!
    assert det.feed(0.035, playback_active=True) is False
    assert det.feed(0.04, playback_active=True) is True

    # Reset cleanly when playback stops.
    assert det.feed(0.05, playback_active=True) is False
    assert det.feed(0.05, playback_active=False) is False
    assert det.feed(0.05, playback_active=True) is False


def test_cdp_click_returns_viewport_coords_and_triggers_ghost_cursor_label() -> None:
    def _fake_http_get(url: str, timeout: float = 0.5):
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status = lambda: None
        if url.endswith("/json/list"):
            resp.json.return_value = [
                {"id": "t1", "type": "page", "title": "Billing", "url": "https://demo-billing.example.com", "webSocketDebuggerUrl": "ws://127.0.0.1:9222/t1"}
            ]
        else:
            resp.json.return_value = {}
        return resp

    class _FakeWS:
        def __init__(self):
            self._last = ""

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def send(self, payload: str):
            self._last = payload

        def recv(self) -> str:
            req = json.loads(self._last)
            return json.dumps(
                {
                    "id": req["id"],
                    "result": {
                        "result": {
                            "value": {
                                "clicked": True,
                                "text": "Create Invoice",
                                "tag": "button",
                                "href": "",
                                "x": 640,
                                "y": 290,
                            }
                        }
                    },
                }
            )

    visuals: list[tuple[float, float, str]] = []
    cdp = CDPBrowserClient(
        port=9222,
        http_get=_fake_http_get,
        ws_connect=lambda _u, **_kw: _FakeWS(),
    )
    plugin = BrowserActionPlugin(
        cdp,
        guard=UIAutomationGuard(enabled=True),
        on_click_visual=lambda x, y, lbl="": visuals.append((x, y, lbl)),
    )
    res = plugin.execute({"action": "click_element", "query": "Create Invoice"})
    assert res.success is True
    assert res.data["x"] == 640 and res.data["y"] == 290
    assert visuals == [(640.0, 290.0, "Create Invoice")]


def test_ghost_cursor_overlay_widget_offscreen_smoke() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from jarvis.events import AssistantState, StateSnapshot
    from jarvis.ui.ghost_cursor import JarvisCursorOverlay

    _app = QApplication.instance() or QApplication([])
    overlay = JarvisCursorOverlay(persona="ultron", home_pos_provider=lambda: (320.0, 240.0))

    # Active state brings cursor on screen immediately in standby mode.
    overlay.set_snapshot(StateSnapshot(state=AssistantState.LISTENING, generation=1))
    assert overlay._active is True
    assert overlay.isVisible() is True
    assert overlay._phase == "standby"
    assert overlay._status_label == "Listening"

    # Clicking glides cursor while remaining active & visible.
    overlay.move_and_click_normalized(500, 400, "Create Invoice")
    assert overlay._label == "Create Invoice"
    assert overlay._tag == "ULTRON"
    assert overlay._active is True
    overlay.set_persona("jarvis")
    assert overlay._tag == "JARVIS"

    # Going back to IDLE smoothly fades the cursor out.
    overlay.set_snapshot(StateSnapshot(state=AssistantState.IDLE, generation=1))
    assert overlay._active is False
    assert overlay._phase == "fade"
    overlay.hide()
