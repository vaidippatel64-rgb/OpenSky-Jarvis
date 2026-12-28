"""Phase 1 tests: Multi-provider / OpenRouter Vision Action Brain."""

from __future__ import annotations

import base64
from pathlib import Path
from unittest.mock import patch

from jarvis.commands.registry import CommandRegistry
from jarvis.commands.ui_control import UIAutomationGuard
from jarvis.config import GeminiLiveConfig, load_config
from jarvis.live.quota import GeminiKeyPool
from jarvis.vision.som import MarkRegistry
from jarvis.vision.vision_agent import VisionActionAgent


def test_config_openrouter_defaults_and_yaml_roundtrip(tmp_path: Path) -> None:
    cfg = GeminiLiveConfig()
    assert cfg.vision_provider == "auto"
    assert cfg.openrouter_base_url == "https://openrouter.ai/api/v1"
    assert cfg.openrouter_model == "google/gemini-2.5-flash"
    assert cfg.openrouter_api_key_env == "OPENROUTER_API_KEY"

    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(
        "gemini_live:\n"
        "  vision_provider: openrouter\n"
        "  openrouter_base_url: https://custom.example/v1\n"
        "  openrouter_model: anthropic/claude-3.5-sonnet\n"
        "  openrouter_api_key_env: MY_ROUTER_KEY\n",
        encoding="utf-8",
    )
    loaded = load_config(yaml_path)
    assert loaded.gemini_live.vision_provider == "openrouter"
    assert loaded.gemini_live.openrouter_base_url == "https://custom.example/v1"
    assert loaded.gemini_live.openrouter_model == "anthropic/claude-3.5-sonnet"
    assert loaded.gemini_live.openrouter_api_key_env == "MY_ROUTER_KEY"


def test_auto_provider_fails_over_gemini_to_openrouter_to_local() -> None:
    reg = CommandRegistry()
    guard = UIAutomationGuard(enabled=True)
    marks = MarkRegistry()
    pool = GeminiKeyPool(["g1"], default_cooldown_seconds=60.0)

    class _FailGemini:
        def __init__(self, api_key: str, http_options=None):
            self.models = self

        def generate_content(self, **_kw):
            raise RuntimeError("404 NOT_FOUND: model unavailable")

    or_calls: list[str] = []
    agent = VisionActionAgent(
        lambda: reg,
        guard,
        marks,
        key_pool=pool,
        vision_provider="auto",
        openrouter_call_fn=lambda _b, _p: (
            or_calls.append("called")
            or '{"status":"done","action":"none","args":{},"summary":"via openrouter"}'
        ),
        local_model_call_fn=lambda _p: '{"status":"done","action":"none","args":{},"summary":"via local"}',
    )
    with patch("google.genai.Client", _FailGemini):
        out = agent._default_model_call(b"jpegbytes", "goal")
    assert '"via openrouter"' in out
    assert agent._last_brain_used == "openrouter_vision"
    assert len(or_calls) == 1

    # When OpenRouter also fails, fall back cleanly to local Ollama.
    def _boom(_b: bytes, _p: str) -> str:
        raise RuntimeError("openrouter 503")

    agent_fb = VisionActionAgent(
        lambda: reg,
        guard,
        marks,
        key_pool=pool,
        vision_provider="auto",
        openrouter_call_fn=_boom,
        local_model_call_fn=lambda _p: '{"status":"done","action":"none","args":{},"summary":"via local"}',
    )
    with patch("google.genai.Client", _FailGemini):
        out_local = agent_fb._default_model_call(b"jpegbytes", "goal")
    assert '"via local"' in out_local
    assert agent_fb._last_brain_used == "local_thinking"


def test_openrouter_primary_http_payload_and_response_format_retry() -> None:
    reg = CommandRegistry()
    guard = UIAutomationGuard(enabled=True)
    marks = MarkRegistry()
    seen: list[dict] = []

    class _FakeResp:
        def __init__(self, status_code: int, text: str = "", json_data: dict | None = None):
            self.status_code = status_code
            self.text = text
            self._json = json_data or {}

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> dict:
            return self._json

    def _fake_post(url: str, headers: dict, json: dict, timeout: float):
        seen.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        if len(seen) == 1:
            return _FakeResp(400, text="response_format is not supported for this model")
        return _FakeResp(
            200,
            json_data={
                "choices": [
                    {
                        "message": {
                            "content": [
                                {"type": "text", "text": '{"status":"done","action":"none","args":{},"summary":"or ok"}'}
                            ]
                        }
                    }
                ]
            },
        )

    agent = VisionActionAgent(
        lambda: reg,
        guard,
        marks,
        vision_provider="openrouter",
        openrouter_base_url="https://openrouter.ai/api/v1/",
        openrouter_model="openai/gpt-4o-mini",
        openrouter_api_key="test-key-xyz",
    )
    jpeg = b"\xff\xd8testjpeg"
    expected_url = f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode('ascii')}"
    with (
        patch("jarvis.vision.vision_agent.httpx.post", side_effect=_fake_post),
        patch("google.genai.Client", side_effect=AssertionError("Gemini must not be called when OpenRouter succeeds")),
    ):
        out = agent._default_model_call(jpeg, "Click Search")

    assert '"summary":"or ok"' in out
    assert agent._last_brain_used == "openrouter_vision"
    assert len(seen) == 2
    assert seen[0]["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert seen[0]["headers"]["Authorization"] == "Bearer test-key-xyz"
    assert "response_format" in seen[0]["json"]
    assert "response_format" not in seen[1]["json"]
    assert seen[0]["json"]["messages"][0]["content"][1]["image_url"]["url"] == expected_url


def test_local_provider_skips_cloud_calls() -> None:
    reg = CommandRegistry()
    guard = UIAutomationGuard(enabled=True)
    marks = MarkRegistry()
    agent = VisionActionAgent(
        lambda: reg,
        guard,
        marks,
        vision_provider="local",
        openrouter_call_fn=lambda *_a: (_ for _ in ()).throw(AssertionError("OpenRouter must not run")),
        local_model_call_fn=lambda _p: '{"status":"done","action":"none","args":{},"summary":"local only"}',
    )
    with patch("google.genai.Client", side_effect=AssertionError("Gemini must not run")):
        out = agent._default_model_call(b"jpg", "goal")
    assert '"local only"' in out
    assert agent._last_brain_used == "local_thinking"
