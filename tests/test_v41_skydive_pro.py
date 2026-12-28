"""Comprehensive offline tests for Jarvis v4.1 ('Skydive Pro') architecture upgrades."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from jarvis.commands.base import CommandPlugin, CommandResult, CommandSpec, RiskLevel
from jarvis.commands.browser_tool import BrowserActionPlugin
from jarvis.commands.registry import CommandRegistry, create_default_registry
from jarvis.commands.screen_task import DoScreenTaskPlugin
from jarvis.commands.spotify import SpotifyActionPlugin
from jarvis.commands.ui_control import ClickMarkPlugin, ClickScreenPlugin, TypeTextPlugin, UIAutomationGuard
from jarvis.config import GeminiLiveConfig, JarvisConfig
from jarvis.integrations.browser_cdp import CDPBrowserClient
from jarvis.live.gemini_live import build_live_config, execute_live_tool_call
from jarvis.live.quota import GeminiKeyPool
from jarvis.vision.ocr import OCRResult, OCRWord
from jarvis.vision.som import (
    MarkRegistry,
    ScreenMark,
    count_content_pane_marks,
    is_hybrid_ocr_window,
    merge_ocr_marks,
)
from jarvis.vision.vision_agent import VisionActionAgent


def test_slim_toolset_reduces_live_tools_and_extended_dispatcher_enforces_risk() -> None:
    cfg = JarvisConfig()
    assert cfg.gemini_live.slim_toolset is True
    reg = create_default_registry(cfg)

    slim_live = build_live_config(cfg.gemini_live, reg)
    slim_names = [d.name for d in slim_live.tools[0].function_declarations]
    assert len(slim_names) <= 33
    assert len(slim_names) == 33
    for core in ("do_screen_task", "browser_action", "spotify_action", "stark_lab", "mcp_bridge", "visual_explainer", "run_extended_tool", "end_session"):
        assert core in slim_names
    for hidden in ("click_screen", "phone_remote", "screen_memory"):
        assert hidden not in slim_names

    full_cfg = GeminiLiveConfig(slim_toolset=False)
    full_live = build_live_config(full_cfg, reg)
    full_names = [d.name for d in full_live.tools[0].function_declarations]
    assert len(full_names) >= 61

    # Verify run_extended_tool routes SAFE, blocks DISABLED, and gates CONFIRM.
    class FakeBattery(CommandPlugin):
        @property
        def spec(self):
            return CommandSpec(name="battery_status", description="Battery", risk=RiskLevel.SAFE)

        @property
        def patterns(self):
            return []

        def execute(self, args):
            return CommandResult(True, "Battery at 88 percent.", {"pct": 88})

    class FakeClose(CommandPlugin):
        def __init__(self):
            self.calls = 0

        @property
        def spec(self):
            return CommandSpec(name="close_app", description="Close app", risk=RiskLevel.CONFIRM)

        @property
        def patterns(self):
            return []

        def execute(self, args):
            self.calls += 1
            return CommandResult(True, f"Closed {args.get('app')}.")

    class FakePower(CommandPlugin):
        @property
        def spec(self):
            return CommandSpec(name="power_control", description="Power", risk=RiskLevel.DISABLED)

        @property
        def patterns(self):
            return []

        def execute(self, args):
            raise AssertionError("DISABLED tool must never execute")

    test_reg = CommandRegistry()
    test_reg.register(FakeBattery())
    closer = FakeClose()
    test_reg.register(closer)
    test_reg.register(FakePower())

    ok = asyncio.run(
        execute_live_tool_call(
            test_reg,
            "run_extended_tool",
            {"tool_name": "battery_status", "args_json": "{}"},
        )
    )
    assert ok["ok"] is True and ok["data"]["pct"] == 88

    blocked = asyncio.run(
        execute_live_tool_call(
            test_reg,
            "run_extended_tool",
            {"tool_name": "power_control", "args_json": '{"action":"shutdown"}'},
        )
    )
    assert blocked["ok"] is False

    ask = asyncio.run(
        execute_live_tool_call(
            test_reg,
            "run_extended_tool",
            {"tool_name": "close_app", "args_json": '{"app":"brave"}'},
        )
    )
    assert ask["ok"] is False and ask["needs_confirmation"] is True
    assert closer.calls == 0

    done = asyncio.run(
        execute_live_tool_call(
            test_reg,
            "run_extended_tool",
            {"tool_name": "close_app", "args_json": '{"app":"brave"}', "confirmed": True},
        )
    )
    assert done["ok"] is True and closer.calls == 1

    bad_json = asyncio.run(
        execute_live_tool_call(
            test_reg,
            "run_extended_tool",
            {"tool_name": "battery_status", "args_json": "{broken"},
        )
    )
    assert bad_json["ok"] is False


def test_always_hybrid_som_phrase_grouping_for_electron_apps() -> None:
    assert is_hybrid_ocr_window("Spotify Free") is True
    assert is_hybrid_ocr_window("Amazon.in - Brave") is True
    assert is_hybrid_ocr_window("Untitled - Notepad") is False

    marks = [
        ScreenMark(1, "Home", "Button", 40, 50, 20, 30, 60, 70, "Spotify"),
        ScreenMark(2, "Back", "Button", 180, 60, 160, 40, 200, 80, "Spotify"),
        ScreenMark(3, "Play", "Button", 420, 500, 400, 480, 440, 520, "Spotify"),
    ]
    assert count_content_pane_marks(marks) == 1

    words = [
        OCRWord("ToolbarText", 300, 60, 260, 45, 340, 75, line=0),
        OCRWord("Moral", 320, 340, 290, 328, 350, 352, line=1),
        OCRWord("of", 365, 340, 355, 328, 375, 352, line=1),
        OCRWord("the", 395, 340, 380, 328, 410, 352, line=1),
        OCRWord("Story", 440, 340, 415, 328, 465, 352, line=1),
    ]
    merged = merge_ocr_marks(
        marks,
        words,
        group_phrases=True,
        content_pane_only=True,
    )
    names = [m.name for m in merged]
    assert "ToolbarText" not in names
    assert "Moral of the Story" in names
    assert "Home" in names and "Play" in names


def test_spotify_action_plugin_all_paths_and_direct_regexes() -> None:
    guard = UIAutomationGuard(enabled=True)
    uris: list[str] = []
    clicks: list[tuple[float, float, str, bool]] = []
    keys: list[str] = []
    typed: list[tuple[str, bool]] = []
    media: list[str] = []

    fake_ocr = SimpleNamespace(
        recognize_screen=lambda: OCRResult(
            text="English Only\nMoral of the Story",
            words=[
                OCRWord("English", 140, 300, 100, 285, 180, 315, line=0),
                OCRWord("Only", 215, 300, 186, 285, 245, 315, line=0),
                OCRWord("Moral", 340, 420, 310, 408, 370, 432, line=1),
                OCRWord("of", 385, 420, 374, 408, 396, 432, line=1),
                OCRWord("the", 412, 420, 400, 408, 424, 432, line=1),
                OCRWord("Story", 455, 420, 428, 408, 482, 432, line=1),
            ],
            lines=["English Only", "Moral of the Story"],
        )
    )
    plugin = SpotifyActionPlugin(
        guard,
        ocr_engine=fake_ocr,
        focus_fn=lambda: True,
        open_uri_fn=uris.append,
        click_fn=lambda x, y, b, dbl: clicks.append((x, y, b, dbl)),
        type_fn=lambda t, enter: typed.append((t, enter)),
        press_fn=keys.append,
        media_key_fn=media.append,
        sleep_fn=lambda _s: None,
    )

    # Media keys
    assert plugin.execute({"action": "play_pause"}).success is True
    assert plugin.execute({"action": "next"}).success is True
    assert plugin.execute({"action": "previous"}).success is True
    assert media == ["play_pause", "next", "previous"]

    # Liked songs + double-click target song via OCR
    r_liked = plugin.execute({"action": "liked_songs", "song": "Moral of the Story"})
    assert r_liked.success is True
    assert uris[-1] == "spotify:collection:tracks"
    assert clicks[-1][3] is True

    # Open playlist from sidebar OCR + play song inside
    r_pl = plugin.execute({"action": "open_playlist", "query": "English Only", "song": "Moral of the Story"})
    assert r_pl.success is True
    assert clicks[-2][3] is False and clicks[-1][3] is True

    # Play song fast path (already visible)
    r_song = plugin.execute({"action": "play_song", "query": "Moral of the Story"})
    assert r_song.success is True and r_song.data["fast_path"] is True

    # Dry-run skips real actions
    guard.set_dry_run(True)
    click_count_before = len(clicks)
    r_dry = plugin.execute({"action": "play_song", "query": "Moral of the Story"})
    assert r_dry.success is True and r_dry.data["dry_run"] is True
    assert len(clicks) == click_count_before
    guard.set_dry_run(False)

    # Direct regex matching inside full registry
    reg = create_default_registry(JarvisConfig())
    m1 = reg.match_direct("play moral of the story on spotify")
    assert m1 is not None and m1[0].spec.name == "spotify_action"
    m2 = reg.match_direct("open english only playlist on spotify")
    assert m2 is not None and m2[0].spec.name == "spotify_action"
    m3 = reg.match_direct("go to liked songs")
    assert m3 is not None and m3[0].spec.name == "spotify_action"


def test_cdp_browser_client_and_plugin_with_fallback() -> None:
    tabs_payload = [
        {"id": "tab1", "type": "page", "title": "Amazon.in", "url": "https://www.amazon.in", "webSocketDebuggerUrl": "ws://127.0.0.1:9222/t1"},
        {"id": "tab2", "type": "page", "title": "YouTube", "url": "https://www.youtube.com", "webSocketDebuggerUrl": "ws://127.0.0.1:9222/t2"},
    ]
    http_calls: list[str] = []

    def _fake_http_get(url: str, timeout: float = 0.5):
        http_calls.append(url)
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status = lambda: None
        if url.endswith("/json/list"):
            resp.json.return_value = tabs_payload
        elif url.endswith("/json/version"):
            resp.json.return_value = {"Browser": "Brave"}
        elif "/json/new?" in url:
            resp.json.return_value = {"id": "tab3"}
        else:
            resp.json.return_value = {}
        return resp

    class _FakeWS:
        def __init__(self):
            self._last_msg = ""

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def send(self, payload: str):
            self._last_msg = payload

        def recv(self) -> str:
            req = json.loads(self._last_msg)
            method = req.get("method")
            if method == "Page.navigate":
                return json.dumps({"id": req["id"], "result": {}})
            expr = (req.get("params") or {}).get("expression", "")
            if "interactive" in expr:
                val = {"title": "Amazon.in", "url": "https://www.amazon.in", "text": "Phones", "interactive": [{"tag": "a", "text": "iQOO 15R", "href": "/dp/123"}]}
            elif "allowCart" in expr:
                val = {"clicked": True, "text": "iQOO 15R", "tag": "a", "href": "/dp/123"}
            elif "dispatchEvent" in expr:
                val = {"filled": True, "tag": "input", "submitted": True}
            else:
                val = True
            return json.dumps({"id": req["id"], "result": {"result": {"value": val}}})

    cdp = CDPBrowserClient(
        port=9222,
        http_get=_fake_http_get,
        ws_connect=lambda _url, **_kw: _FakeWS(),
    )
    guard = UIAutomationGuard(enabled=True)
    plugin = BrowserActionPlugin(cdp, guard=guard)

    assert plugin.execute({"action": "list_tabs"}).data["count"] == 2
    assert plugin.execute({"action": "switch_tab", "query": "youtube"}).success is True
    assert plugin.execute({"action": "navigate", "url": "example.com"}).success is True
    assert plugin.execute({"action": "read_page"}).data["title"] == "Amazon.in"

    # Sensitive target confirmation guard
    buy_res = plugin.execute({"action": "click_element", "query": "Buy Now"})
    assert buy_res.success is False and buy_res.data["needs_confirmation"] is True
    cart_res = plugin.execute({"action": "click_element", "query": "Add to Cart"})
    assert cart_res.success is False and cart_res.data["needs_confirmation"] is True

    # Normal click, fill, scroll, close
    click_ok = plugin.execute({"action": "click_element", "query": "iQOO 15R"})
    assert click_ok.success is True and click_ok.data["cdp_connected"] is True
    fill_ok = plugin.execute({"action": "fill_input", "query": "search", "text": "phone", "press_enter": True})
    assert fill_ok.success is True
    assert plugin.execute({"action": "scroll", "direction": "down", "amount": 4}).success is True
    assert plugin.execute({"action": "close_tab", "query": "youtube"}).success is True

    # Dry-run blocks clicks
    guard.set_dry_run(True)
    assert plugin.execute({"action": "click_element", "query": "iQOO 15R"}).data["dry_run"] is True
    guard.set_dry_run(False)

    # Disconnected fallback (navigate -> webbrowser.open, click_element -> OCR click)
    def _offline_get(*_a, **_kw):
        raise ConnectionError("refused")

    opened_urls: list[str] = []
    ocr_clicks: list[tuple[float, float]] = []
    offline_cdp = CDPBrowserClient(port=9222, http_get=_offline_get)
    fake_ocr = SimpleNamespace(
        recognize_screen=lambda: OCRResult(
            text="iQOO 15R",
            words=[
                OCRWord("iQOO", 300, 400, 270, 385, 330, 415, line=0),
                OCRWord("15R", 355, 400, 334, 385, 376, 415, line=0),
            ],
            lines=["iQOO 15R"],
        )
    )
    fallback_plugin = BrowserActionPlugin(
        offline_cdp,
        guard=guard,
        ocr_engine=fake_ocr,
        url_opener=opened_urls.append,
        click_fn=lambda x, y, *_a: ocr_clicks.append((x, y)),
    )
    nav_fb = fallback_plugin.execute({"action": "navigate", "url": "https://www.amazon.in"})
    assert nav_fb.success is True and nav_fb.data["cdp_connected"] is False
    assert opened_urls == ["https://www.amazon.in"]
    click_fb = fallback_plugin.execute({"action": "click_element", "query": "iQOO 15R"})
    assert click_fb.success is True and click_fb.data["fallback"] == "ocr"
    assert len(ocr_clicks) == 1


def test_vision_action_agent_loop_confirmation_takeover_dryrun_and_key_rotation() -> None:
    guard = UIAutomationGuard(enabled=True)
    marks = MarkRegistry()
    marks.update(
        [ScreenMark(1, "Note Area", "Edit", 400, 400, 100, 200, 700, 600, "Notepad")]
    )
    reg = CommandRegistry()
    clicked: list[int] = []
    typed: list[str] = []
    reg.register(ClickMarkPlugin(guard, marks, click_fn=lambda x, y, *_a: clicked.append(int(x))))
    reg.register(ClickScreenPlugin(guard, click_fn=lambda *_a: None))
    reg.register(TypeTextPlugin(guard, type_fn=lambda t, _e: typed.append(t)))

    replies = iter(
        [
            json.dumps({"status": "continue", "action": "click_mark", "args": {"mark_id": 1}, "summary": "Focus editor"}),
            json.dumps({"status": "continue", "action": "type_text", "args": {"text": "Comparison notes"}, "summary": "Type comparison"}),
            json.dumps({"status": "done", "action": "none", "args": {}, "summary": "Typed comparison notes into Notepad."}),
        ]
    )
    agent = VisionActionAgent(
        lambda: reg,
        guard,
        marks,
        capture_fn=lambda _lc: (b"jpeg", marks.compact_legend(), "Notepad"),
        model_call_fn=lambda _b, _p: next(replies),
        sleep_fn=lambda _s: None,
    )
    plugin = DoScreenTaskPlugin(agent)
    res = plugin.execute({"goal": "Write comparison notes in Notepad", "max_steps": 5})
    assert res.success is True
    assert clicked == [400] and typed == ["Comparison notes"]
    assert res.data["count"] == 2

    # Confirmation pause on sensitive click target
    conf_agent = VisionActionAgent(
        lambda: reg,
        guard,
        marks,
        capture_fn=lambda _lc: (b"jpeg", [], "Amazon"),
        model_call_fn=lambda _b, _p: json.dumps(
            {
                "status": "continue",
                "action": "click_screen",
                "args": {"x": 500, "y": 500, "target_description": "Buy Now"},
                "summary": "Click Buy Now",
            }
        ),
        sleep_fn=lambda _s: None,
    )
    conf_res = conf_agent.run("Buy phone")
    assert conf_res.success is False and conf_res.data["needs_confirmation"] is True

    # Human takeover abort before first action
    def _abort_on_capture(_lc):
        guard.trigger_takeover("double-Esc")
        return (b"jpeg", [], "Notepad")

    abort_agent = VisionActionAgent(
        lambda: reg,
        guard,
        marks,
        capture_fn=_abort_on_capture,
        model_call_fn=lambda _b, _p: json.dumps({"status": "continue", "action": "wait_ms", "args": {"ms": 100}, "summary": "wait"}),
        sleep_fn=lambda _s: None,
    )
    # Pre-triggered abort is cleared at run() start, so trigger inside sleep/model call:
    def _abort_on_model(_b, _p):
        guard.trigger_takeover("mouse move")
        return json.dumps({"status": "continue", "action": "wait_ms", "args": {"ms": 100}, "summary": "wait"})

    abort_agent2 = VisionActionAgent(
        lambda: reg,
        guard,
        marks,
        capture_fn=lambda _lc: (b"jpeg", [], "Notepad"),
        model_call_fn=_abort_on_model,
        sleep_fn=lambda _s: None,
    )
    ab_res = abort_agent2.run("Do stuff")
    assert ab_res.success is False and ab_res.data["aborted"] is True

    # Dry-run stops after 1 previewed step
    guard.clear_takeover()
    guard.set_dry_run(True)
    dry_calls = [0]

    def _dry_model(_b, _p):
        dry_calls[0] += 1
        return json.dumps({"status": "continue", "action": "click_mark", "args": {"mark_id": 1}, "summary": "Preview click"})

    dry_agent = VisionActionAgent(
        lambda: reg,
        guard,
        marks,
        capture_fn=lambda _lc: (b"jpeg", [], "Notepad"),
        model_call_fn=_dry_model,
        sleep_fn=lambda _s: None,
    )
    dry_res = dry_agent.run("Preview task")
    assert dry_res.success is True and dry_res.data["dry_run"] is True
    assert dry_calls[0] == 1
    guard.set_dry_run(False)

    # Key pool rotation on 429 inside _default_model_call
    pool = GeminiKeyPool(["key1", "key2"], default_cooldown_seconds=60.0)
    used_keys: list[str] = []

    class _FakeGenAIClient:
        def __init__(self, api_key: str):
            self._key = api_key
            self.models = self

        def generate_content(self, **_kw):
            used_keys.append(self._key)
            if self._key == "key1":
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return SimpleNamespace(text='{"status":"done","action":"none","args":{},"summary":"ok"}')

    rot_agent = VisionActionAgent(lambda: reg, guard, marks, key_pool=pool)
    with patch("google.genai.Client", _FakeGenAIClient):
        out_txt = rot_agent._default_model_call(b"jpg", "test")
    assert used_keys == ["key1", "key2"]
    assert '"status":"done"' in out_txt


def test_tray_has_v41_slim_toolset_and_cdp_controls() -> None:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from jarvis.ui.tray import JarvisTray

    _app = QApplication.instance() or QApplication([])
    tray = JarvisTray(has_gemini_key=True, slim_toolset_enabled=True)
    assert tray._slim_toolset_action.isChecked() is True
    assert "CDP" in tray._cdp_browser_action.text()
