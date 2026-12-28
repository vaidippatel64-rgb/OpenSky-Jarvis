"""Regression tests for the v5.1 log-hardening fixes (11:02-11:33 session)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from jarvis.commands.base import CommandPattern, CommandPlugin, CommandResult, CommandSpec, RiskLevel
from jarvis.commands.ocr_tool import ScreenOCRPlugin
from jarvis.commands.registry import CommandRegistry
from jarvis.commands.ui_control import ClickScreenPlugin, UIAutomationGuard
from jarvis.commands.web import OpenWebsitePlugin
from jarvis.config import JarvisConfig
from jarvis.controller import JarvisController
from jarvis.events import AssistantState
from jarvis.live.gemini_live import (
    LiveConfirmationTracker,
    _VOICE_CANCEL_TASK_RE,
    execute_live_tool_call,
)
from jarvis.live.quota import GeminiKeyPool
from jarvis.state_machine import AssistantStateMachine
from jarvis.vision.ocr import OCRResult, OCRWord
from jarvis.vision.som import MarkRegistry, ScreenMark
from jarvis.vision.vision_agent import VisionActionAgent


def test_vision_agent_aborts_immediately_and_controller_triggers_takeover() -> None:
    guard = UIAutomationGuard(enabled=True)
    clicks: list[tuple[float, float]] = []
    reg = CommandRegistry()
    reg.register(
        ClickScreenPlugin(
            guard,
            click_fn=lambda x, y, *_a: clicks.append((x, y)),
        )
    )
    marks = MarkRegistry()
    calls: list[int] = []

    def _model_fn(_jpeg: bytes, _prompt: str) -> str:
        calls.append(1)
        # Simulate session closing / user interrupting mid-inference.
        guard.trigger_takeover("session_stopped")
        return '{"status":"continue","action":"click_screen","args":{"x":500,"y":500},"summary":"click"}'

    agent = VisionActionAgent(
        lambda: reg,
        guard,
        marks,
        capture_fn=lambda _lc: (b"jpg", [], "Brave"),
        model_call_fn=_model_fn,
    )
    res = agent.run("Do something")
    assert res.success is False
    assert res.data["aborted"] is True
    assert res.data["abort_reason"] == "session_stopped"
    assert calls == [1]
    assert clicks == []

    # Controller interrupt sets takeover flag on ui_guard
    guard.clear_takeover()
    sm = AssistantStateMachine()
    sm.on_wake()
    sm.set_live_state(AssistantState.SPEAKING, generation=sm.generation)
    ctrl = JarvisController(
        config=JarvisConfig(),
        state_machine=sm,
        mic=SimpleNamespace(set_gated=lambda _g: None, clear_queue=lambda: None, stop=lambda: None),
        wakeword=None,
        recorder=None,
        transcriber=None,
        router=None,
        tts=SimpleNamespace(),
        chimes=SimpleNamespace(play_cancel=lambda: None, play_wake=lambda: None),
        stream_player=SimpleNamespace(clear=lambda: None, stop=lambda: None),
        ui_guard=guard,
    )
    ctrl.handle_orb_or_hotkey()
    assert guard.aborted is True
    assert guard.abort_reason == "user_interrupt"


def test_vision_agent_fails_over_on_503_before_local_ollama() -> None:
    reg = CommandRegistry()
    guard = UIAutomationGuard(enabled=True)
    marks = MarkRegistry()
    pool = GeminiKeyPool(["k1"], default_cooldown_seconds=60.0)
    tried_models: list[str] = []

    class _Fake503Client:
        def __init__(self, api_key: str, http_options=None):
            self.models = self

        def generate_content(self, **kwargs):
            model = kwargs["model"]
            tried_models.append(model)
            if model == "gemini-3.5-flash-lite":
                raise RuntimeError("503 UNAVAILABLE: This model is currently experiencing high demand.")
            return SimpleNamespace(text='{"status":"done","action":"none","args":{},"summary":"ok"}')

    agent = VisionActionAgent(lambda: reg, guard, marks, key_pool=pool)
    with patch("google.genai.Client", _Fake503Client), patch(
        "jarvis.vision.vision_agent.httpx.post"
    ) as mock_ollama:
        out = agent._default_model_call(b"jpg", "goal")
    assert '"summary":"ok"' in out
    assert tried_models == ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite"]
    mock_ollama.assert_not_called()


def test_mark_registry_find_best_by_name_precision_rules() -> None:
    reg = MarkRegistry()
    reg.update(
        [
            ScreenMark(
                3,
                "Online Shopping site in India: Shop Online for Mobiles - Amazon.in - Memory usage - 363 MB",
                "TabItem",
                241,
                23,
                100,
                5,
                380,
                40,
                "Brave",
            ),
            ScreenMark(43, "+ Payment", "Button", 896, 128, 860, 110, 930, 146, "Brave"),
            ScreenMark(44, "+ Invoice", "Button", 951, 128, 910, 110, 990, 146, "Brave"),
            ScreenMark(12, "Play Music", "Button", 200, 300, 160, 280, 240, 320, "Spotify"),
            ScreenMark(29, "Invoices", "Link", 196, 118, 160, 100, 232, 136, "Brave"),
        ]
    )

    assert reg.find_best_by_name("Keep shopping for laptops") is None
    assert reg.find_best_by_name("Pay") is None
    assert reg.find_best_by_name("Save Payment") is None

    # Exact match for Invoices (never '+ Invoice')
    inv = reg.find_best_by_name("Invoices")
    assert inv is not None and inv.id == 29

    # Word-boundary substring still matches 'Play' -> 'Play Music'
    play = reg.find_best_by_name("Play")
    assert play is not None and play.id == 12


def test_open_website_active_tab_and_redundant_query_fix() -> None:
    opened: list[str] = []
    ext = MagicMock()
    ext.is_connected.return_value = True
    ext.navigate.return_value = {"ok": True, "url": "https://www.amazon.in"}

    cdp = MagicMock()
    cdp.is_connected.return_value = True
    cdp.navigate.return_value = {"ok": True, "url": "https://www.amazon.in"}

    plugin = OpenWebsitePlugin(
        url_opener=opened.append,
        browser_extension=ext,
        browser_cdp=cdp,
    )

    # Redundant site='amazon', query='Amazon' navigates active tab to homepage (no ?k=Amazon)
    res1 = plugin.execute({"site": "amazon", "query": "Amazon"})
    assert res1.success is True
    assert res1.data["url"] == "https://www.amazon.in"
    assert res1.data["via"] == "extension"
    ext.navigate.assert_called_once_with("https://www.amazon.in")
    assert opened == []

    # new_tab=True forces webbrowser opener
    res2 = plugin.execute({"site": "github", "new_tab": True})
    assert res2.success is True
    assert res2.data["via"] == "new_tab"
    assert opened == ["https://github.com"]

    # Disconnected extension falls back to CDP active-tab navigate
    ext.is_connected.return_value = False
    res3 = plugin.execute({"site": "amazon", "query": "laptops"})
    assert res3.success is True
    assert res3.data["via"] == "cdp"
    assert "k=laptops" in res3.data["url"]


def test_live_confirmation_tracker_blocks_hallucinated_delete_and_allows_explicit_send() -> None:
    guard = UIAutomationGuard(enabled=True)
    ocr_clicks: list[tuple[float, float]] = []
    fake_ocr = MagicMock()
    fake_ocr.recognize_screen.return_value = OCRResult(
        text="Delete",
        lines=["Delete"],
        words=[OCRWord("Delete", 100, 100, 80, 90, 120, 110, line=0)],
    )
    wa_sent: list[dict] = []

    class _FakeWhatsApp(CommandPlugin):
        @property
        def spec(self):
            return CommandSpec(name="whatsapp_action", description="WA", risk=RiskLevel.SAFE)

        @property
        def patterns(self) -> list[CommandPattern]:
            return []

        def execute(self, args):
            wa_sent.append(dict(args))
            return CommandResult(success=True, spoken_response="Sent.")

    reg = CommandRegistry()
    reg.register(
        ScreenOCRPlugin(
            fake_ocr,
            guard=guard,
            click_fn=lambda x, y, *_a: ocr_clicks.append((x, y)),
        )
    )
    reg.register(_FakeWhatsApp())

    tracker = LiveConfirmationTracker()
    tracker.on_user_turn("close antigravity")

    # Turn 1: hallucinated confirmed=True on 'Delete' must be stripped -> needs_confirmation!
    out1 = asyncio.run(
        execute_live_tool_call(
            reg,
            "read_screen_text",
            {"action": "click_text", "query": "Delete", "confirmed": True},
            confirm_tracker=tracker,
        )
    )
    assert out1["ok"] is False
    assert out1["needs_confirmation"] is True
    assert ocr_clicks == []

    # Turn 2: after user responds on a subsequent turn, confirmed=True is permitted
    tracker.on_user_turn("yes delete it")
    out2 = asyncio.run(
        execute_live_tool_call(
            reg,
            "read_screen_text",
            {"action": "click_text", "query": "Delete", "confirmed": True},
            confirm_tracker=tracker,
        )
    )
    assert out2["ok"] is True
    assert ocr_clicks == [(100.0, 100.0)]

    # WhatsApp send_message with explicit "Send." works immediately
    tracker.on_user_turn("Send.")
    out3 = asyncio.run(
        execute_live_tool_call(
            reg,
            "whatsapp_action",
            {"action": "send_message", "confirmed": True, "message": "Hi"},
            confirm_tracker=tracker,
        )
    )
    assert out3["ok"] is True
    assert len(wa_sent) == 1


def test_voice_cancel_task_regex() -> None:
    assert _VOICE_CANCEL_TASK_RE.search("It's okay, I will do it")
    assert _VOICE_CANCEL_TASK_RE.search("leave it")
    assert _VOICE_CANCEL_TASK_RE.search("stop")
    assert _VOICE_CANCEL_TASK_RE.search("never mind")
    assert _VOICE_CANCEL_TASK_RE.search("scroll down") is None
