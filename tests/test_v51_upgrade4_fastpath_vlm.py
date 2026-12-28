"""Upgrade 4 tests: Instant local fast-path ('click 5' + compound split) & local VLM images."""

from __future__ import annotations

import base64
from unittest.mock import MagicMock, patch

from jarvis.brain.router import HybridCommandRouter
from jarvis.commands.base import CommandPattern, CommandPlugin, CommandResult, CommandSpec, RiskLevel
from jarvis.commands.registry import CommandRegistry
from jarvis.commands.ui_control import ClickMarkPlugin, ScrollScreenPlugin, UIAutomationGuard
from jarvis.config import JarvisConfig
from jarvis.vision.som import MarkRegistry, ScreenMark
from jarvis.vision.vision_agent import VisionActionAgent, _is_local_vision_model


def test_click_mark_direct_regex_and_compound_fast_path() -> None:
    guard = UIAutomationGuard(enabled=True)
    marks = MarkRegistry()
    marks.update(
        [
            ScreenMark(5, "Play", "Button", 200, 300, 180, 280, 220, 320, "Spotify"),
            ScreenMark(12, "Search", "Edit", 400, 120, 300, 100, 500, 140, "Brave"),
        ]
    )
    events: list[str] = []
    reg = CommandRegistry()
    reg.register(ClickMarkPlugin(guard, marks, click_fn=lambda x, y, *_a: events.append(f"click:{int(x)},{int(y)}")))
    reg.register(ScrollScreenPlugin(guard, scroll_fn=lambda d, a: events.append(f"scroll:{d}:{a}")))

    class _ConfirmClose(CommandPlugin):
        @property
        def spec(self):
            return CommandSpec(name="fake_close", description="Close", risk=RiskLevel.CONFIRM)

        @property
        def patterns(self):
            import re

            return [CommandPattern(re.compile(r"^close\s+test$"), lambda _m: {})]

        def execute(self, args):
            events.append("closed")
            return CommandResult(success=True, spoken_response="Closed.")

    class _RememberFake(CommandPlugin):
        @property
        def spec(self):
            return CommandSpec(name="remember_note", description="Note", risk=RiskLevel.SAFE)

        @property
        def patterns(self):
            import re

            return [CommandPattern(re.compile(r"^remember\s+(.+)$"), lambda m: {"content": m.group(1)})]

        def execute(self, args):
            events.append(f"note:{args['content']}")
            return CommandResult(success=True, spoken_response="Saved.")

    reg.register(_ConfirmClose())
    reg.register(_RememberFake())

    llm_calls: list[str] = []
    fake_ollama = MagicMock()
    fake_ollama.decide = lambda text, *_a: (llm_calls.append(text), MagicMock(action="reply", args={}, reply="llm"))[1]
    router = HybridCommandRouter(reg, fake_ollama, JarvisConfig())

    # Single direct 'click 5'
    out1 = router.route("click 5")
    assert out1.used_llm is False
    assert out1.executed_command == "click_mark"
    assert events[-1] == "click:200,300"

    # Compound direct 'click mark 12 and scroll down'
    events.clear()
    out2 = router.route("click mark 12 and scroll down")
    assert out2.used_llm is False
    assert out2.executed_command == "click_mark,scroll_screen"
    assert events == ["click:400,120", "scroll:down:3"]

    # Compound stops at CONFIRM segment
    events.clear()
    out3 = router.route("scroll down and then close test")
    assert out3.used_llm is False
    assert out3.request_confirmation is not None
    assert events == ["scroll:down:3"]

    # Non-split safety: 'remember that I like tea and coffee' stays one note!
    events.clear()
    out4 = router.route("remember that I like tea and coffee")
    assert out4.used_llm is False
    assert events == ["note:that i like tea and coffee"]
    assert llm_calls == []


def test_local_vlm_image_attachment_detection() -> None:
    assert _is_local_vision_model("qwen3-vl:8b") is True
    assert _is_local_vision_model("qwen2.5vl:7b") is True
    assert _is_local_vision_model("llava:13b") is True
    assert _is_local_vision_model("gemma3:12b") is True
    assert _is_local_vision_model("qwen2.5:3b") is False
    assert _is_local_vision_model("qwen3.5:9b") is False

    reg = CommandRegistry()
    guard = UIAutomationGuard(enabled=True)
    marks = MarkRegistry()
    seen_payloads: list[dict] = []

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"message": {"content": '{"status":"done","action":"none","args":{},"summary":"ok"}'}}

    def _fake_post(_url: str, json: dict, timeout: float):
        seen_payloads.append(json)
        return _FakeResp()

    jpeg = b"\xff\xd8fakejpeg"
    b64 = base64.b64encode(jpeg).decode("ascii")

    vl_agent = VisionActionAgent(
        lambda: reg,
        guard,
        marks,
        local_thinking_model="qwen3-vl:8b",
        local_fast_model="",
    )
    with patch("jarvis.vision.vision_agent.httpx.post", side_effect=_fake_post):
        vl_agent._call_local_thinking_model("Find play button", jpeg_bytes=jpeg)
    assert seen_payloads[-1]["messages"][0]["images"] == [b64]

    text_agent = VisionActionAgent(
        lambda: reg,
        guard,
        marks,
        local_thinking_model="qwen3.5:9b",
        local_fast_model="",
    )
    with patch("jarvis.vision.vision_agent.httpx.post", side_effect=_fake_post):
        text_agent._call_local_thinking_model("Find play button", jpeg_bytes=jpeg)
    assert "images" not in seen_payloads[-1]["messages"][0]
