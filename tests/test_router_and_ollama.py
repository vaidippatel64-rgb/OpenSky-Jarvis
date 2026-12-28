"""Tests for HybridCommandRouter and resilient OllamaClient."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import httpx

from jarvis.brain.ollama_client import LLMDecision, OllamaClient
from jarvis.brain.persona import DISABLED_POWER_REPLY, OFFLINE_REPLY, parse_confirmation
from jarvis.brain.router import HybridCommandRouter
from jarvis.commands.base import CommandPattern, CommandPlugin, CommandResult, CommandSpec, RiskLevel
from jarvis.commands.registry import CommandRegistry
from jarvis.config import JarvisConfig, OllamaConfig
from jarvis.events import PendingConfirmation

import re


class _FakePlugin(CommandPlugin):
    def __init__(self, name: str, risk: RiskLevel, pattern: str | None = None) -> None:
        self._spec = CommandSpec(name=name, description=f"Fake {name}", risk=risk)
        self._patterns = (
            [CommandPattern(re.compile(pattern), lambda m: {"app": m.group(1)})]
            if pattern
            else []
        )
        self.calls: list[dict] = []

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return self._patterns

    def confirm_prompt(self, args: dict) -> str:
        return f"Shall I {self._spec.name} {args.get('app', '')}, sir?"

    def execute(self, args: dict) -> CommandResult:
        self.calls.append(dict(args))
        return CommandResult(success=True, spoken_response=f"Done {self._spec.name}, sir.")


def _make_router() -> tuple[HybridCommandRouter, dict[str, _FakePlugin], MagicMock]:
    cfg = JarvisConfig()
    reg = CommandRegistry()
    open_app = _FakePlugin("open_app", RiskLevel.SAFE, r"^open\s+(.+)$")
    close_app = _FakePlugin("close_app", RiskLevel.CONFIRM, r"^close\s+(.+)$")
    power = _FakePlugin("power_control", RiskLevel.DISABLED, r"^(shut down)$")
    for p in (open_app, close_app, power):
        reg.register(p)
    ollama = MagicMock(spec=OllamaClient)
    router = HybridCommandRouter(reg, ollama, cfg, clock=lambda: 100.0)
    return router, {"open_app": open_app, "close_app": close_app, "power_control": power}, ollama


def test_parse_confirmation_variants() -> None:
    assert parse_confirmation("yes please") == "yes"
    assert parse_confirmation("Go ahead, confirm") == "yes"
    assert parse_confirmation("no cancel") == "no"
    assert parse_confirmation("yes wait no stop") == "no"
    assert parse_confirmation("what time is it") == "unknown"


def test_direct_command_bypasses_ollama() -> None:
    router, plugins, ollama = _make_router()
    outcome = router.route("Hey Jarvis, open Notepad.")
    assert outcome.executed_command == "open_app"
    assert outcome.used_llm is False
    assert plugins["open_app"].calls == [{"app": "notepad"}]
    ollama.decide.assert_not_called()


def test_casual_phrasing_routes_via_ollama_to_safe_tool() -> None:
    router, plugins, ollama = _make_router()
    ollama.decide.return_value = LLMDecision(
        action="open_app", args={"app": "notepad"}, reply="Opening Notepad, sir."
    )
    outcome = router.route("I need somewhere to jot down a quick note")
    assert outcome.used_llm is True
    assert outcome.executed_command == "open_app"
    assert plugins["open_app"].calls == [{"app": "notepad"}]


def test_ollama_cannot_bypass_disabled_or_confirm_guardrails() -> None:
    router, plugins, ollama = _make_router()

    # Attempted DISABLED tool call must be hard-blocked.
    ollama.decide.return_value = LLMDecision(
        action="power_control", args={"action": "shutdown"}, reply="Shutting down!"
    )
    blocked = router.route("power everything down right now")
    assert blocked.executed_command is None
    assert blocked.spoken_response == DISABLED_POWER_REPLY
    assert plugins["power_control"].calls == []

    # Attempted CONFIRM tool call must ask for confirmation instead of executing.
    ollama.decide.return_value = LLMDecision(
        action="close_app", args={"app": "chrome"}, reply="Closing Chrome now!"
    )
    confirm_out = router.route("get rid of my browser window")
    assert confirm_out.executed_command is None
    assert confirm_out.request_confirmation is not None
    assert confirm_out.request_confirmation.command_name == "close_app"
    assert plugins["close_app"].calls == []


def test_confirmation_yes_no_and_unrelated_override() -> None:
    router, plugins, _ollama = _make_router()
    pending = PendingConfirmation(
        command_name="close_app",
        args={"app": "notepad"},
        prompt="Shall I close notepad, sir?",
        expires_at=107.0,
    )

    yes_out = router.route("yes, go ahead", pending_confirmation=pending)
    assert yes_out.confirmation_resolved is True
    assert yes_out.executed_command == "close_app"
    assert plugins["close_app"].calls == [{"app": "notepad"}]

    no_out = router.route("nope, cancel", pending_confirmation=pending)
    assert no_out.confirmation_resolved is True
    assert no_out.executed_command is None
    assert "cancelled" in no_out.spoken_response.lower()

    override_out = router.route("open calculator", pending_confirmation=pending)
    assert override_out.confirmation_resolved is True
    assert override_out.executed_command == "open_app"
    assert plugins["open_app"].calls == [{"app": "calculator"}]


def test_ollama_client_handles_offline_timeout_404_and_bad_json() -> None:
    cfg = OllamaConfig(model="qwen2.5:3b", timeout_seconds=5.0)

    def _handler(mode: str):
        def handler(request: httpx.Request) -> httpx.Response:
            if mode == "connect":
                raise httpx.ConnectError("refused", request=request)
            if mode == "timeout":
                raise httpx.ReadTimeout("slow", request=request)
            if mode == "404":
                return httpx.Response(404, json={"error": "model not found"})
            if mode == "bad_json":
                return httpx.Response(200, json={"message": {"content": "not json at all"}})
            payload = {"action": "reply", "args": {}, "reply": "Quite right, sir."}
            return httpx.Response(200, json={"message": {"content": json.dumps(payload)}})

        return httpx.Client(transport=httpx.MockTransport(handler))

    d_conn = OllamaClient(cfg, http_client=_handler("connect")).decide("hello", [])
    assert d_conn.offline is True
    assert d_conn.reply == OFFLINE_REPLY

    d_timeout = OllamaClient(cfg, http_client=_handler("timeout")).decide("hello", [])
    assert d_timeout.offline is True

    d_404 = OllamaClient(cfg, http_client=_handler("404")).decide("hello", [])
    assert d_404.offline is True
    assert "qwen2.5:3b" in d_404.reply

    d_bad = OllamaClient(cfg, http_client=_handler("bad_json")).decide("hello", [])
    assert d_bad.action == "reply"
    assert d_bad.offline is False

    d_ok = OllamaClient(cfg, http_client=_handler("ok")).decide("hello", [])
    assert d_ok.action == "reply"
    assert d_ok.reply == "Quite right, sir."


def test_polite_prefix_direct_route_and_ollama_keep_alive() -> None:
    router, plugins, ollama = _make_router()
    out = router.route("Can you open Settings?")
    assert out.executed_command == "open_app"
    assert out.used_llm is False
    assert plugins["open_app"].calls == [{"app": "settings"}]
    ollama.decide.assert_not_called()

    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps({"action": "reply", "args": {}, "reply": "Ready."})}},
        )

    cfg = OllamaConfig(model="qwen2.5:3b", keep_alive="15m")
    client = OllamaClient(cfg, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert client.warmup() is True
    assert captured_payloads[-1]["keep_alive"] == "15m"
    assert captured_payloads[-1]["messages"] == []

    client.decide("hi", [])
    assert captured_payloads[-1]["keep_alive"] == "15m"

    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    offline_client = OllamaClient(
        cfg, http_client=httpx.Client(transport=httpx.MockTransport(offline_handler))
    )
    assert offline_client.warmup() is False
