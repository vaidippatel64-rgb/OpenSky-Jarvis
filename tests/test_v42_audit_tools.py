"""Regression tests for v4.2 tools, Spotify, WhatsApp, OCR, window manager, and CDP audit fixes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from jarvis.commands.browser_tool import BrowserActionPlugin
from jarvis.commands.ocr_tool import ScreenOCRPlugin
from jarvis.commands.registry import create_default_registry
from jarvis.commands.spotify import SpotifyActionPlugin
from jarvis.commands.ui_control import (
    ClickMarkPlugin,
    ClickScreenPlugin,
    ClickUIElementPlugin,
    UIAutomationGuard,
    win32_click,
)
from jarvis.commands.web import OpenWebsitePlugin
from jarvis.commands.whatsapp import WhatsAppActionPlugin
from jarvis.commands.windows_mgr import minimize_other_windows
from jarvis.config import JarvisConfig
from jarvis.integrations.browser_cdp import CDPBrowserClient
from jarvis.vision.ocr import OCRResult, OCRWord
from jarvis.vision.som import MarkRegistry, ScreenMark
from jarvis.vision.ui_tree import UIElementMatch


def test_click_mark_cdp_miss_falls_through_to_ocr_and_cdp_confirm() -> None:
    guard = UIAutomationGuard(enabled=True)
    marks = MarkRegistry()
    marks.update(
        [ScreenMark(1, "Home", "Button", 100, 100, 80, 80, 120, 120, "Brave")]
    )
    clicks: list[tuple[float, float]] = []
    visuals: list[tuple[float, float, str]] = []

    fake_cdp_miss = SimpleNamespace(
        is_connected=lambda: True,
        click_element=lambda _q, **_kw: {"ok": False, "clicked": False, "candidates": []},
    )
    fake_ocr = SimpleNamespace(
        recognize_screen=lambda: OCRResult(
            text="Downloads",
            words=[OCRWord("Downloads", 500, 400, 460, 385, 540, 415, line=0)],
            lines=["Downloads"],
        )
    )
    plugin = ClickMarkPlugin(
        guard,
        marks,
        click_fn=lambda x, y, *_a: clicks.append((x, y)),
        on_click_visual=lambda x, y, lbl="": visuals.append((x, y, lbl)),
        ocr_engine=fake_ocr,
        browser_cdp=fake_cdp_miss,
    )
    res = plugin.execute({"mark_id": 1, "expected_name": "Downloads"})
    assert res.success is True
    assert res.data["via"] == "ocr"
    assert clicks == [(500, 400)]
    assert visuals == [(500, 400, "Downloads")]

    # When CDP matches a sensitive element for a non-sensitive query, pause for confirmation.
    fake_cdp_sensitive = SimpleNamespace(
        is_connected=lambda: True,
        click_element=lambda _q, **_kw: {
            "ok": False,
            "clicked": False,
            "needs_confirmation": True,
            "text": "Proceed to Buy",
        },
    )
    plugin_sens = ClickMarkPlugin(
        guard,
        marks,
        click_fn=lambda x, y, *_a: clicks.append((x, y)),
        ocr_engine=fake_ocr,
        browser_cdp=fake_cdp_sensitive,
    )
    r_sens = plugin_sens.execute({"mark_id": 1, "expected_name": "Proceed"})
    assert r_sens.success is False
    assert r_sens.data["needs_confirmation"] is True
    assert "Proceed to Buy" in r_sens.spoken_response

    # Truncated mark name with sensitive expected_name still requires confirmation.
    marks_trunc = MarkRegistry()
    marks_trunc.update(
        [ScreenMark(2, "Add to", "Button", 300, 300, 260, 285, 340, 315, "Brave")]
    )
    plugin_trunc = ClickMarkPlugin(guard, marks_trunc, click_fn=lambda x, y, *_a: clicks.append((x, y)))
    r_trunc = plugin_trunc.execute({"mark_id": 2, "expected_name": "Add to Cart"})
    assert r_trunc.success is False
    assert r_trunc.data["needs_confirmation"] is True


def test_win32_click_records_before_move_and_restores_secondary_monitor() -> None:
    guard = UIAutomationGuard(enabled=True)
    recorded: list[tuple[float, float]] = []
    orig_record = guard.record_bot_cursor

    def _spy(x: float, y: float) -> None:
        recorded.append((round(x, 1), round(y, 1)))
        orig_record(x, y)

    guard.record_bot_cursor = _spy  # type: ignore[method-assign]
    batches: list[list] = []
    set_cursor_calls: list[tuple[int, int]] = []

    def _fake_cursor_pos(ptr):
        ptr._obj.x = -500  # Secondary monitor left of primary
        ptr._obj.y = 300
        return 1

    with (
        patch("jarvis.commands.ui_control.sys.platform", "win32"),
        patch("jarvis.commands.ui_control.ctypes.windll.user32.GetCursorPos", side_effect=_fake_cursor_pos),
        patch("jarvis.commands.ui_control.ctypes.windll.user32.GetSystemMetrics", side_effect=lambda i: 1920 if i == 0 else 1080),
        patch("jarvis.commands.ui_control.ctypes.windll.user32.SetCursorPos", side_effect=lambda x, y: set_cursor_calls.append((x, y))),
        patch("jarvis.commands.ui_control._send_inputs", side_effect=lambda b: batches.append(list(b))),
        patch("jarvis.commands.ui_control.time.sleep", return_value=None),
    ):
        win32_click(500.0, 400.0, "left", False, restore_cursor=True, guard=guard)

    # Recorded target before move AND restored via SetCursorPos on secondary monitor.
    assert recorded[0] == (500.0, 400.0)
    assert set_cursor_calls == [(-500, 300)]
    assert len(batches) == 2


def test_dry_run_emits_labels_and_ocr_skips_capture_when_invalid_or_disabled() -> None:
    guard = UIAutomationGuard(enabled=True, dry_run=True)
    visuals: list[tuple[float, float, str]] = []
    cb = lambda x, y, lbl="": visuals.append((x, y, lbl))

    click_scr = ClickScreenPlugin(guard, on_click_visual=cb)
    click_scr.execute({"x": 200, "y": 300, "target_description": "Search bar"})
    assert visuals[-1] == (200.0, 300.0, "Search bar")

    fake_locator = SimpleNamespace(
        find_elements=lambda **_kw: [UIElementMatch("Save", "Button", 400, 500, 80, 30, "App")]
    )
    click_uia = ClickUIElementPlugin(guard, fake_locator, on_click_visual=cb)
    click_uia.execute({"name": "Save"})
    assert visuals[-1] == (400, 500, "Save")

    ocr_calls = [0]

    def _rec():
        ocr_calls[0] += 1
        return OCRResult(
            text="Submit",
            words=[OCRWord("Submit", 600, 700, 570, 685, 630, 715, line=0)],
            lines=["Submit"],
        )

    ocr_plugin = ScreenOCRPlugin(SimpleNamespace(recognize_screen=_rec), guard=guard, on_click_visual=cb)
    ocr_plugin.execute({"action": "click_text", "query": "Submit"})
    assert visuals[-1] == (600, 700, "Submit")
    assert ocr_calls[0] == 1

    # Invalid action and disabled click_text skip recognize_screen().
    assert ocr_plugin.execute({"action": "invalid"}).success is False
    guard.set_enabled(False)
    assert ocr_plugin.execute({"action": "click_text", "query": "Submit"}).success is False
    assert ocr_calls[0] == 1


def test_spotify_labels_percent_encoding_ctrl_k_skip_input_and_regexes() -> None:
    guard = UIAutomationGuard(enabled=True)
    uris: list[str] = []
    visuals: list[tuple[float, float, str]] = []
    clicks: list[tuple[float, float, bool]] = []

    ctrl_k_ocr = OCRResult(
        text="English Only\nEnglish Only",
        words=[
            # Top input box echo inside modal (y=90)
            OCRWord("English", 350, 90, 320, 78, 380, 102, line=0),
            OCRWord("Only", 405, 90, 385, 78, 425, 102, line=0),
            # Actual playlist result row below input box (y=240)
            OCRWord("English", 420, 240, 390, 228, 450, 252, line=1),
            OCRWord("Only", 475, 240, 455, 228, 495, 252, line=1),
        ],
        lines=["English Only", "English Only"],
    )
    ocr_seq = iter([OCRResult(), ctrl_k_ocr])  # 1st miss sidebar, 2nd hit Ctrl+K modal

    fake_locator = SimpleNamespace(
        find_elements=lambda **_kw: [UIElementMatch("Play", "Button", 450, 380, 40, 40, "Spotify")]
    )
    plugin = SpotifyActionPlugin(
        guard,
        ocr_engine=SimpleNamespace(recognize_screen=lambda: next(ocr_seq, ctrl_k_ocr)),
        locator=fake_locator,
        focus_fn=lambda: True,
        open_uri_fn=uris.append,
        click_fn=lambda x, y, _b, dbl: clicks.append((x, y, dbl)),
        type_fn=lambda *_a: None,
        press_fn=lambda *_a: None,
        on_click_visual=lambda x, y, lbl="": visuals.append((x, y, lbl)),
        sleep_fn=lambda _s: None,
    )

    # Search URI uses %20 instead of '+'.
    r_search = plugin.execute({"action": "search", "query": "Moral of the Story"})
    assert r_search.success is True
    assert uris[-1] == "spotify:search:Moral%20of%20the%20Story"

    # Ctrl+K dropdown skips top input box (y=90), clicks result row (y=240), and labels Play button.
    r_pl = plugin.execute({"action": "open_playlist", "query": "English Only", "autoplay": True})
    assert r_pl.success is True
    assert visuals[0][1] == 240
    assert visuals[0][2] == "English Only"
    assert visuals[1][2] == "Play"

    # Liked songs, play_song fast path, and play_song search result all emit labels.
    ocr_song = OCRResult(
        text="Yellow",
        words=[OCRWord("Yellow", 350, 400, 320, 388, 380, 412, line=0)],
        lines=["Yellow"],
    )
    plugin2 = SpotifyActionPlugin(
        guard,
        ocr_engine=SimpleNamespace(recognize_screen=lambda: ocr_song),
        focus_fn=lambda: True,
        open_uri_fn=uris.append,
        click_fn=lambda x, y, _b, dbl: clicks.append((x, y, dbl)),
        on_click_visual=lambda x, y, lbl="": visuals.append((x, y, lbl)),
        sleep_fn=lambda _s: None,
    )
    visuals.clear()
    plugin2.execute({"action": "liked_songs", "song": "Yellow"})
    plugin2.execute({"action": "play_song", "query": "Yellow"})
    assert [v[2] for v in visuals] == ["Yellow", "Yellow"]

    # Regexes handle optional 'for' and 'in'.
    reg = create_default_registry(JarvisConfig())
    m_search = reg.match_direct("search for coldplay on spotify")
    assert m_search is not None and m_search[0].spec.name == "spotify_action"
    assert m_search[1] == {"action": "search", "query": "coldplay"}
    m_play = reg.match_direct("play yellow in spotify")
    assert m_play is not None and m_play[0].spec.name == "spotify_action"
    assert m_play[1] == {"action": "play_song", "query": "yellow"}


def test_whatsapp_emits_ghost_cursor_labels() -> None:
    guard = UIAutomationGuard(enabled=True)
    visuals: list[tuple[float, float, str]] = []

    def _find(query="", **_kw):
        if query == "Alex":
            return [UIElementMatch("Alex, online", "ListItem", 220, 300, 200, 50, "WhatsApp")]
        if query == "Type a message":
            return [UIElementMatch("Type a message", "Edit", 620, 900, 300, 40, "WhatsApp")]
        return []

    plugin = WhatsAppActionPlugin(
        guard,
        SimpleNamespace(find_elements=_find),
        window_focus_fn=lambda: True,
        click_fn=lambda *_a: None,
        type_fn=lambda *_a: None,
        press_fn=lambda *_a: None,
        on_click_visual=lambda x, y, lbl="": visuals.append((x, y, lbl)),
        sleep_fn=lambda _s: None,
    )
    res = plugin.execute({"action": "draft_message", "contact": "Alex", "message": "Hi"})
    assert res.success is True
    assert [v[2] for v in visuals] == ["Alex", "Message box"]


def test_cdp_audit_fixes_put_timeout_eval_error_empty_query_and_js_guards(tmp_path: Path) -> None:
    put_calls: list[str] = []
    recv_timeouts: list[float] = []

    def _fake_get(url: str, timeout: float = 0.5):
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status = lambda: None
        if url.endswith("/json/list"):
            resp.json.return_value = [
                {"id": "t1", "type": "page", "title": "Shop", "url": "https://shop.example", "webSocketDebuggerUrl": "ws://127.0.0.1:9222/t1"}
            ]
        elif url.endswith("/json/version"):
            resp.json.return_value = {"Browser": "Brave"}
        else:
            resp.json.return_value = {}
        return resp

    def _fake_put(url: str, timeout: float = 1.5):
        put_calls.append(url)
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status = lambda: None
        resp.json.return_value = {"id": "t2"}
        return resp

    captured_exprs: list[str] = []
    ws_mode = {"error": False, "sensitive": False}

    class _FakeWS:
        def __init__(self):
            self._last = ""

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def send(self, payload: str):
            self._last = payload

        def recv(self, timeout: float | None = None) -> str:
            if timeout is not None:
                recv_timeouts.append(timeout)
            req = json.loads(self._last)
            expr = (req.get("params") or {}).get("expression", "")
            captured_exprs.append(expr)
            if ws_mode["error"]:
                return json.dumps({"id": req["id"], "error": {"message": "tab crashed"}})
            if ws_mode["sensitive"]:
                return json.dumps({
                    "id": req["id"],
                    "result": {"result": {"value": {"clicked": False, "needs_confirmation": True, "text": "Buy Now"}}},
                })
            return json.dumps({"id": req["id"], "result": {"result": {"value": {"filled": True}}}})

    cdp = CDPBrowserClient(
        port=9222,
        profile_dir=tmp_path / "prof",
        http_get=_fake_get,
        http_put=_fake_put,
        ws_connect=lambda _u, **_kw: _FakeWS(),
        sleep_fn=lambda _s: None,
    )

    # navigate(new_tab=True) uses PUT.
    nav = cdp.navigate("example.com", new_tab=True)
    assert nav["ok"] is True and nav["new_tab"] is True
    assert put_calls and "/json/new?" in put_calls[0]

    # click_element rejects empty query without calling WS.
    empty = cdp.click_element("   ")
    assert empty["ok"] is False and empty["clicked"] is False

    # _cdp_command passes timeout to ws.recv(), and _cdp_eval surfaces errors.
    ws_mode["error"] = True
    err_res = cdp.read_page()
    assert err_res["ok"] is False and "tab crashed" in err_res["error"]
    assert recv_timeouts and all(t > 0 for t in recv_timeouts)

    # click_element JS checks sensitive patterns & screen-relative coords; BrowserActionPlugin enforces confirmation.
    ws_mode["error"] = False
    ws_mode["sensitive"] = True
    plugin = BrowserActionPlugin(cdp, guard=UIAutomationGuard(enabled=True))
    sens_res = plugin.execute({"action": "click_element", "query": "Proceed"})
    assert sens_res.success is False
    assert sens_res.data["needs_confirmation"] is True
    assert "Buy Now" in sens_res.spoken_response
    assert "isSensitive(best.fullText)" in captured_exprs[-1]
    assert "fullText: raw" in captured_exprs[-1]
    assert "window.screenY" in captured_exprs[-1]

    # fill_input JS checks disabled/readOnly, contentEditable execCommand, keyup, and defaultPrevented.
    ws_mode["sensitive"] = False
    cdp.fill_input("search", "laptop", press_enter=True)
    fill_js = captured_exprs[-1]
    assert "el.disabled || el.readOnly" in fill_js
    assert "execCommand" in fill_js
    assert "defaultPrevented" in fill_js
    assert "'keyup'" in fill_js

    # launch_debug_browser uses absolute profile path and never closes existing browsers.
    launched_cmds: list[list[str]] = []
    offline_cdp = CDPBrowserClient(
        port=9222,
        profile_dir=Path("memory/browser_profile"),
        http_get=lambda *_a, **_kw: (_ for _ in ()).throw(ConnectionError("offline")),
        launch_fn=launched_cmds.append,
        sleep_fn=lambda _s: None,
    )
    offline_cdp.launch_debug_browser(browser_exe="brave.exe")
    assert launched_cmds
    udd_arg = next(a for a in launched_cmds[0] if a.startswith("--user-data-dir="))
    assert Path(udd_arg.split("=", 1)[1]).is_absolute()


def test_minimize_other_windows_no_match_and_web_preserves_url_case() -> None:
    with (
        patch("jarvis.commands.windows_mgr.sys.platform", "win32"),
        patch("jarvis.commands.windows_mgr.list_visible_windows", return_value=[(1, "Brave"), (2, "Spotify")]),
        patch("jarvis.commands.windows_mgr._match_window", return_value=None),
        patch("jarvis.commands.windows_mgr.ctypes.windll.user32.ShowWindow") as show_mock,
    ):
        assert minimize_other_windows("NonExistentApp") == 0
        show_mock.assert_not_called()

    opened: list[str] = []
    site = OpenWebsitePlugin(url_opener=opened.append)
    res = site.execute({"site": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"})
    assert res.success is True
    assert opened == ["https://www.youtube.com/watch?v=dQw4w9WgXcQ"]
