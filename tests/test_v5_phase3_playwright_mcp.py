"""Phase 3 tests: Playwright structured browser engine + HTTP/SSE MCP Hub & presets."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from jarvis.commands.browser_tool import BrowserActionPlugin
from jarvis.commands.mcp_tool import MCPBridgePlugin
from jarvis.commands.registry import create_default_registry
from jarvis.commands.ui_control import UIAutomationGuard
from jarvis.config import GeminiLiveConfig, JarvisConfig
from jarvis.integrations.browser_cdp import CDPBrowserClient
from jarvis.integrations.browser_playwright import PlaywrightBrowserClient
from jarvis.integrations.mcp_bridge import (
    MCPBridgeManager,
    MCPHttpClient,
    MCPServerConfig,
)
from jarvis.live.gemini_live import build_live_config


class _FakeLocator:
    def __init__(self, text: str = "Result", count_val: int = 1, events: list | None = None):
        self._text = text
        self._count = count_val
        self._events = events if events is not None else []
        self.first = self

    def count(self) -> int:
        return self._count

    def inner_text(self, timeout: int = 0) -> str:
        return self._text

    def get_attribute(self, _name: str, timeout: int = 0) -> str:
        return ""

    def click(self, timeout: int = 0) -> None:
        self._events.append(("click", self._text))

    def fill(self, text: str, timeout: int = 0) -> None:
        self._events.append(("fill", text))

    def press(self, key: str, timeout: int = 0) -> None:
        self._events.append(("press", key))


class _FakePage:
    def __init__(self, title: str, url: str, events: list):
        self._title = title
        self.url = url
        self._events = events
        self.mouse = SimpleNamespace(wheel=lambda dx, dy: self._events.append(("wheel", dx, dy)))

    def goto(self, url: str, **_kw) -> None:
        self.url = url
        self._events.append(("goto", url))

    def title(self) -> str:
        return self._title

    def get_by_role(self, role: str, name: str = ""):
        if name.lower() == "missing":
            return _FakeLocator(name, count_val=0, events=self._events)
        if role in ("searchbox", "textbox"):
            return _FakeLocator("search", count_val=1, events=self._events)
        return _FakeLocator(name or role, count_val=1, events=self._events)

    def get_by_text(self, text: str, exact: bool = False):
        if text.lower() == "missing":
            return _FakeLocator(text, count_val=0, events=self._events)
        return _FakeLocator(text, count_val=1, events=self._events)

    def get_by_placeholder(self, text: str):
        return _FakeLocator(text, count_val=1 if text else 0, events=self._events)

    def get_by_label(self, text: str):
        return _FakeLocator(text, count_val=1 if text else 0, events=self._events)

    def locator(self, _sel: str):
        return _FakeLocator("Hello Playwright page\nItem 2", count_val=1, events=self._events)

    def bring_to_front(self) -> None:
        self._events.append(("front", self._title))

    def close(self) -> None:
        self._events.append(("close", self._title))


def _make_fake_playwright(events: list):
    page1 = _FakePage("Amazon.in", "https://www.amazon.in", events)
    page2 = _FakePage("YouTube", "https://www.youtube.com", events)
    ctx = SimpleNamespace(pages=[page1, page2], new_page=lambda: page1, close=lambda: events.append(("ctx_close",)))
    chromium = SimpleNamespace(
        launch_persistent_context=lambda *_a, **_kw: ctx,
        connect_over_cdp=lambda *_a, **_kw: SimpleNamespace(contexts=[ctx], new_context=lambda: ctx, close=lambda: None),
    )
    return SimpleNamespace(chromium=chromium, stop=lambda: events.append(("pw_stop",)))


def test_playwright_client_and_browser_action_auto_routing(tmp_path: Path) -> None:
    events: list = []
    pw = PlaywrightBrowserClient(
        profile_dir=tmp_path / "pw",
        playwright_factory=lambda: _make_fake_playwright(events),
    )
    assert pw.is_available() is True

    offline_cdp = CDPBrowserClient(port=9222, http_get=lambda *_a, **_kw: (_ for _ in ()).throw(ConnectionError("off")))
    guard = UIAutomationGuard(enabled=True)
    plugin = BrowserActionPlugin(offline_cdp, guard=guard, playwright_client=pw)

    # Auto mode routes cleanly to Playwright when CDP is disconnected.
    r_nav = plugin.execute({"action": "navigate", "url": "example.com"})
    assert r_nav.success is True and r_nav.data["engine"] == "playwright"
    assert r_nav.data["url"] == "https://example.com"

    # Sensitive target confirmation guard enforced on Playwright too.
    r_buy = plugin.execute({"action": "click_element", "query": "Buy Now"})
    assert r_buy.success is False and r_buy.data["needs_confirmation"] is True

    # Normal click, fill, read, scroll, tab ops.
    assert plugin.execute({"action": "click_element", "query": "iQOO 15R"}).success is True
    assert plugin.execute({"action": "fill_input", "query": "Search", "text": "laptop", "press_enter": True}).success is True
    r_read = plugin.execute({"action": "read_page", "query": "Item 2"})
    assert r_read.success is True and "Item 2" in r_read.data["text"]
    assert plugin.execute({"action": "scroll", "direction": "down", "amount": 3}).success is True
    assert plugin.execute({"action": "list_tabs"}).data["count"] == 2
    assert plugin.execute({"action": "switch_tab", "query": "youtube"}).success is True
    assert plugin.execute({"action": "close_tab", "query": "youtube"}).success is True

    # Dry-run blocks mutating Playwright actions.
    guard.set_dry_run(True)
    events_before = len(events)
    r_dry = plugin.execute({"action": "click_element", "query": "iQOO 15R"})
    assert r_dry.success is True and r_dry.data["dry_run"] is True
    assert len(events) == events_before

    pw.close()
    assert ("pw_stop",) in events


def test_mcp_http_client_json_sse_and_env_expansion() -> None:
    seen_headers: list[dict] = []

    class _FakeResp:
        def __init__(self, ctype: str, text: str, json_data: dict | None = None):
            self.headers = {"content-type": ctype}
            self.text = text
            self._json = json_data or {}

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._json

    def _fake_post(url: str, headers: dict, json: dict, timeout: float):
        seen_headers.append({"url": url, "headers": headers, "method": json.get("method")})
        method = json.get("method")
        if method == "initialize":
            return _FakeResp("application/json", '{"result":{}}', {"jsonrpc": "2.0", "id": 1, "result": {}})
        if method == "tools/list":
            sse = 'event: message\ndata: {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"slack_send"}]}}\n\n'
            return _FakeResp("text/event-stream", sse)
        return _FakeResp("application/json", '{"result":{"ok":true}}', {"jsonrpc": "2.0", "id": 3, "result": {"ok": True}})

    cfg = MCPServerConfig(
        name="composio",
        transport="http",
        url="${TEST_MCP_URL}",
        headers={"Authorization": "Bearer ${TEST_MCP_KEY}"},
    )
    client = MCPHttpClient(cfg, http_post=_fake_post)
    with patch.dict(os.environ, {"TEST_MCP_URL": "https://mcp.example/rpc", "TEST_MCP_KEY": "secret-tok"}):
        tools = client.list_tools()
        res = client.call_tool("slack_send", {"text": "hi"})
    assert tools == [{"name": "slack_send"}]
    assert res == {"ok": True}
    assert seen_headers[0]["url"] == "https://mcp.example/rpc"
    assert seen_headers[0]["headers"]["Authorization"] == "Bearer secret-tok"


def test_mcp_presets_and_slim_promotion(tmp_path: Path) -> None:
    cfg_path = tmp_path / "mcp_servers.json"
    mgr = MCPBridgeManager(cfg_path)
    plugin = MCPBridgePlugin(mgr)

    r_presets = plugin.execute({"action": "list_presets"})
    assert r_presets.success is True
    preset_names = [p["preset"] for p in r_presets.data["presets"]]
    assert "composio" in preset_names and "zapier" in preset_names and "github" in preset_names

    r_add = plugin.execute({"action": "add_preset", "preset": "composio", "url": "https://composio.example/mcp"})
    assert r_add.success is True
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert saved["servers"]["composio"]["transport"] == "http"
    assert saved["servers"]["composio"]["headers"]["Authorization"] == "Bearer ${COMPOSIO_API_KEY}"
    assert mgr.list_servers()[0]["name"] == "composio"

    # Confirm mcp_bridge is promoted in Slim Mode.
    reg = create_default_registry(JarvisConfig())
    live_cfg = build_live_config(GeminiLiveConfig(slim_toolset=True), reg)
    slim_names = [d.name for d in live_cfg.tools[0].function_declarations]
    assert "mcp_bridge" in slim_names
