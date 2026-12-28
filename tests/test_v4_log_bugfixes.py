"""Regression tests for real-world bugs captured in logs/jarvis.log (lines 1250-1639)."""

from __future__ import annotations

import json
import sys
from unittest.mock import patch

import numpy as np

from jarvis.commands.registry import CommandRegistry, create_default_registry
from jarvis.commands.ui_control import (
    ClickScreenPlugin,
    PressKeyPlugin,
    RunUIStepsPlugin,
    TypeTextPlugin,
    UIAutomationGuard,
    win32_type_text,
)
from jarvis.commands.web import OpenWebsitePlugin, YouTubePlayPlugin
from jarvis.config import GeminiLiveConfig, JarvisConfig
from jarvis.live.gemini_live import (
    _POST_ACTION_SCREEN_TOOLS,
    _UI_SERIALIZED_TOOLS,
    apply_playback_echo_gate,
    build_live_config,
)
from jarvis.services.clipboard_history import (
    ClipboardHistoryService,
    is_clipboard_history_suppressed,
    suppress_clipboard_history,
)


def test_clipboard_suppression_and_multiline_paste_path(tmp_path) -> None:
    recorded: list[str] = []
    hist = ClipboardHistoryService(
        tmp_path / "clip.json",
        seq_fn=lambda: 99,
        read_fn=lambda: "temporary paste payload",
        write_fn=recorded.append,
    )
    suppress_clipboard_history(0.5)
    assert is_clipboard_history_suppressed() is True
    assert hist.poll_once() is False
    assert hist.list_recent() == []

    pasted: list[tuple[str, bool]] = []
    with patch("jarvis.commands.ui_control._paste_text_preserving_clipboard", side_effect=lambda t, press_enter=False: (pasted.append((t, press_enter)), True)[1]):
        if sys.platform == "win32":
            win32_type_text("Line 1\r\nLine 2\nLine 3", press_enter=True)
            assert pasted == [("Line 1\nLine 2\nLine 3", True)]


def test_short_single_line_win32_type_text_pacing_and_newline_vk() -> None:
    sent_batches: list[list] = []
    sleeps: list[float] = []
    with (
        patch("jarvis.commands.ui_control._send_inputs", side_effect=lambda batch: sent_batches.append(list(batch))),
        patch("jarvis.commands.ui_control.time.sleep", side_effect=sleeps.append),
        patch("jarvis.commands.ui_control._paste_text_preserving_clipboard", return_value=False),
    ):
        win32_type_text("a\nb", press_enter=True)

    # 3 chars sent one-by-one + 1 trailing enter batch
    assert len(sent_batches) == 4
    # Second char '\n' uses real VK_RETURN (0x0D) instead of unicode code 10.
    assert sent_batches[1][0].ki.wVk == 0x0D
    assert sent_batches[1][0].ki.wScan == 0
    assert sent_batches[3][0].ki.wVk == 0x0D
    assert len(sleeps) == 3


def test_type_text_clear_first_and_run_ui_steps_settle_delay() -> None:
    guard = UIAutomationGuard(enabled=True)
    events: list[str] = []
    sleeps: list[float] = []

    type_p = TypeTextPlugin(
        guard,
        type_fn=lambda text, enter: events.append(f"type:{text}:{enter}"),
        press_fn=lambda keys: events.append(f"key:{keys}"),
        sleep_fn=sleeps.append,
    )
    res = type_p.execute({"text": "Vadodara", "press_enter": True, "clear_first": True})
    assert res.success is True
    assert events == ["key:ctrl+a", "key:backspace", "type:Vadodara:True"]
    assert sleeps == [0.035, 0.035]

    reg = CommandRegistry()
    reg.register(ClickScreenPlugin(guard, click_fn=lambda *_a: events.append("click")))
    reg.register(PressKeyPlugin(guard, press_fn=lambda k: events.append(f"press:{k}")))
    reg.register(type_p)

    batch_sleeps: list[float] = []
    runner = RunUIStepsPlugin(guard, lambda: reg, sleep_fn=batch_sleeps.append)
    steps = [
        {"tool": "click_screen", "args": {"x": 200, "y": 200}},
        {"tool": "press_key", "args": {"keys": "ctrl+n"}},
        {"tool": "type_text", "args": {"text": "Top 5", "press_enter": False}},
    ]
    out = runner.execute({"steps_json": json.dumps(steps)})
    assert out.success is True
    # Automatic 45ms settle pause after click and after press_key (chunked <= 25ms).
    assert round(sum(batch_sleeps), 3) >= 0.09


def test_open_website_subdomains_known_sites_and_youtube_home() -> None:
    opened: list[str] = []
    site_plugin = OpenWebsitePlugin(url_opener=opened.append)
    assert site_plugin.can_handle_direct({"site": "maps.google.com"}) is True
    assert site_plugin.can_handle_direct({"site": "www.amazon.in/s?k=phones"}) is True
    assert site_plugin.can_handle_direct({"site": "google maps"}) is True
    assert site_plugin.can_handle_direct({"site": "amazon"}) is True
    assert site_plugin.can_handle_direct({"site": "notepad"}) is False

    site_plugin.execute({"site": "google maps"})
    site_plugin.execute({"site": "amazon"})
    site_plugin.execute({"site": "maps.google.com"})
    assert opened == [
        "https://www.google.com/maps",
        "https://www.amazon.in",
        "https://maps.google.com",
    ]

    reg = create_default_registry(JarvisConfig())
    direct_app = reg.match_direct("open notepad")
    assert direct_app is not None and direct_app[0].spec.name == "open_app"
    direct_maps = reg.match_direct("open google maps")
    assert direct_maps is not None and direct_maps[0].spec.name == "open_website"

    yt_opened: list[str] = []

    def _fail_http(*_a, **_kw):
        raise AssertionError("HTTP search must NOT run when query is just 'YouTube'")

    yt = YouTubePlayPlugin(url_opener=yt_opened.append, http_get=_fail_http)
    yt_res = yt.execute({"query": "YouTube", "mode": "play"})
    assert yt_res.success is True and yt_res.data["mode"] == "home"
    assert yt_opened == ["https://www.youtube.com"]


def test_echo_gate_vad_sensitivity_and_post_action_open_tools() -> None:
    soft = np.full(160, 500, dtype=np.int16)
    loud = np.full(160, 4000, dtype=np.int16)

    gated_soft = apply_playback_echo_gate(soft, rms=0.015, playback_active=True, threshold=0.045)
    assert int(np.max(np.abs(gated_soft))) == 0

    passed_loud = apply_playback_echo_gate(loud, rms=0.12, playback_active=True, threshold=0.045)
    assert np.array_equal(passed_loud, loud)

    passed_idle = apply_playback_echo_gate(soft, rms=0.015, playback_active=False, threshold=0.045)
    assert np.array_equal(passed_idle, soft)

    assert "open_app" in _POST_ACTION_SCREEN_TOOLS
    assert "open_website" in _POST_ACTION_SCREEN_TOOLS
    assert "open_website" in _UI_SERIALIZED_TOOLS

    reg = create_default_registry(JarvisConfig())
    cfg = build_live_config(GeminiLiveConfig(rapid_mode=True), reg)
    aad = cfg.realtime_input_config.automatic_activity_detection
    assert str(aad.start_of_speech_sensitivity).endswith("START_SENSITIVITY_UNSPECIFIED")


def test_one_step_site_search_and_regexes() -> None:
    opened: list[str] = []
    plugin = OpenWebsitePlugin(url_opener=opened.append)
    res = plugin.execute({"site": "amazon", "query": "vacuum cleaners"})
    assert res.success is True
    assert opened[-1] == "https://www.amazon.in/s?k=vacuum+cleaners"

    reg = create_default_registry(JarvisConfig())
    m1 = reg.match_direct("search vacuum cleaners on amazon")
    assert m1 is not None and m1[0].spec.name == "open_website"
    assert m1[1] == {"site": "amazon", "query": "vacuum cleaners"}

    m2 = reg.match_direct("on flipkart search laptops")
    assert m2 is not None and m2[0].spec.name == "open_website"
    assert m2[1] == {"site": "flipkart", "query": "laptops"}

    m3 = reg.match_direct("search ld college on google maps")
    assert m3 is not None and m3[0].spec.name == "open_website"
    assert m3[1] == {"site": "google maps", "query": "ld college"}


def test_sensitive_target_product_titles_vs_cart_and_buttons() -> None:
    from jarvis.commands.ui_control import is_sensitive_target

    # Long product title containing "Order" must NOT trigger false confirmation.
    long_title = "AGARO Ace Wet & Dry Vacuum Cleaner for Home 1600W | Order within 4 hrs for tomorrow delivery"
    assert is_sensitive_target(long_title) is False

    # Short dangerous buttons and Add to Cart MUST still confirm!
    assert is_sensitive_target("Add to Cart") is True
    assert is_sensitive_target("Buy Now") is True
    assert is_sensitive_target("Delete file") is True
    assert is_sensitive_target("Checkout") is True
    assert is_sensitive_target("Order") is True
    assert is_sensitive_target("Pay") is True


def test_open_app_focuses_existing_window_and_new_window_flag() -> None:
    from jarvis.commands.apps import OpenAppPlugin

    launched: list[str] = []
    focused_queries: list[str] = []

    def _fake_focus(query: str) -> str | None:
        focused_queries.append(query)
        return "Amazon - Brave" if query == "Brave" else None

    plugin = OpenAppPlugin(
        apps={"brave": "brave.exe"},
        launcher=launched.append,
        discovered_apps={"brave": "C:/Program Files/Brave/brave.exe"},
        discover_start_menu=False,
        verifier=lambda _t: True,
        focus_window_fn=_fake_focus,
    )

    r1 = plugin.execute({"app": "brave"})
    assert r1.success is True and r1.data["focused_existing"] is True
    assert launched == [] and focused_queries == ["Brave"]

    r2 = plugin.execute({"app": "brave", "new_window": True})
    assert r2.success is True
    assert launched == ["brave.exe"]


def test_rank_ui_elements_prefers_hyperlink_over_add_to_cart_and_text() -> None:
    from jarvis.vision.ui_tree import UIElementMatch, rank_ui_elements

    items = [
        UIElementMatch("iQOO 15R Add to Cart", "Button", 400, 500, 120, 35, "Brave"),
        UIElementMatch("iQOO 15R", "Text", 400, 420, 120, 20, "Brave"),
        UIElementMatch("iQOO 15R", "Hyperlink", 400, 360, 120, 24, "Brave"),
    ]
    ranked = rank_ui_elements(items, query="iQOO 15R")
    assert ranked[0].control_type == "Hyperlink"
    assert ranked[-1].name == "iQOO 15R Add to Cart"


def test_voice_id_default_threshold_updated() -> None:
    from jarvis.config import VoiceIDConfig

    assert VoiceIDConfig().threshold == 0.38


def test_run_ui_steps_accepts_look_at_screen_without_failing() -> None:
    from jarvis.commands.ui_control import ScrollScreenPlugin

    guard = UIAutomationGuard(enabled=True)
    scrolled: list[tuple[str, int]] = []
    reg = CommandRegistry()
    reg.register(ScrollScreenPlugin(guard, scroll_fn=lambda d, a: scrolled.append((d, a))))

    runner = RunUIStepsPlugin(guard, lambda: reg, sleep_fn=lambda _s: None)
    steps = [
        {"tool": "scroll_screen", "args": {"direction": "down", "amount": 5}},
        {"tool": "look_at_screen", "args": {}},
    ]
    res = runner.execute({"steps_json": json.dumps(steps)})
    assert res.success is True
    assert scrolled == [("down", 5)]
    assert res.data["count"] == 2
    assert res.data["completed_steps"][1]["tool"] == "look_at_screen"
    assert res.data["completed_steps"][1]["deferred_to_post_action"] is True


def test_open_website_google_query_redirects_known_site() -> None:
    opened: list[str] = []
    plugin = OpenWebsitePlugin(url_opener=opened.append)

    r_gem = plugin.execute({"site": "google", "query": "Gemini"})
    assert r_gem.success is True
    assert r_gem.data["url"] == "https://gemini.google.com"
    assert r_gem.data["redirected_from_google"] is True

    r_search = plugin.execute({"site": "google", "query": "weather today"})
    assert r_search.success is True
    assert r_search.data["url"] == "https://www.google.com/search?q=weather+today"
    assert "redirected_from_google" not in r_search.data
    assert opened == [
        "https://gemini.google.com",
        "https://www.google.com/search?q=weather+today",
    ]


def test_window_control_matches_process_name_and_foreground_alias() -> None:
    from jarvis.commands.windows_mgr import _match_window

    pool = [(10, "General Greeting - jarvis..."), (20, "Spotify Free")]
    hit = _match_window(
        "Antigravity",
        windows=pool,
        proc_name_fn=lambda h: "Antigravity.exe" if h == 10 else "Spotify.exe",
    )
    assert hit == (10, "General Greeting - jarvis...")

    miss = _match_window(
        "NonExistentApp",
        windows=pool,
        proc_name_fn=lambda h: "Antigravity.exe" if h == 10 else "Spotify.exe",
    )
    assert miss is None

    with patch("jarvis.commands.windows_mgr._get_foreground_window", return_value=(20, "Spotify Free")):
        alias_hit = _match_window("this window", windows=pool)
    assert alias_hit == (20, "Spotify Free")


def test_system_controls_health_reports_gpu_when_available() -> None:
    from jarvis.commands.laptop_controls import SystemControlsPlugin, _default_health_snapshot

    base_kwargs = dict(
        get_brightness_fn=lambda: 50,
        set_brightness_fn=lambda _v: True,
        set_theme_fn=lambda _d: True,
        open_uri_fn=lambda _u: None,
        list_outputs_fn=lambda: [],
        switch_output_fn=lambda _id: True,
    )
    with_gpu = SystemControlsPlugin(
        health_fn=lambda: {
            "cpu_pct": 21.0,
            "gpu_pct": 12.5,
            "ram_pct": 55.0,
            "ram_used_gb": 8.8,
            "ram_total_gb": 16.0,
            "battery_pct": 80,
            "top_processes": [{"name": "brave.exe", "ram_pct": 11.0}],
        },
        **base_kwargs,
    )
    r1 = with_gpu.execute({"action": "health"})
    assert r1.success is True
    assert "GPU is at 12.5 percent" in r1.spoken_response

    without_gpu = SystemControlsPlugin(
        health_fn=lambda: {
            "cpu_pct": 21.0,
            "gpu_pct": None,
            "ram_pct": 55.0,
            "ram_used_gb": 8.8,
            "ram_total_gb": 16.0,
            "battery_pct": 80,
            "top_processes": [],
        },
        **base_kwargs,
    )
    r2 = without_gpu.execute({"action": "health"})
    assert r2.success is True
    assert "GPU" not in r2.spoken_response

    snap = _default_health_snapshot(gpu_fn=lambda: 8.4)
    assert snap["gpu_pct"] == 8.4


def test_passive_screen_share_does_not_overwrite_mark_registry_and_stronger_echo_gate() -> None:
    import asyncio
    from types import SimpleNamespace

    from PIL import Image

    from jarvis.commands.ocr_tool import ScreenOCRPlugin
    from jarvis.live.gemini_live import GeminiLiveSessionRunner, execute_live_tool_call
    from jarvis.vision.ocr import OCRResult, OCRWord
    from jarvis.vision.som import MarkRegistry, ScreenMark

    marks = MarkRegistry()
    marks.update(
        [ScreenMark(id=1, name="Liked Songs", control_type="ListItem", x=200, y=300, left=100, top=280, right=300, bottom=320, window_title="Spotify")]
    )
    collected = [
        ScreenMark(id=1, name="Edit details", control_type="Button", x=400, y=500, left=350, top=480, right=450, bottom=520, window_title="Spotify")
    ]
    runner = GeminiLiveSessionRunner(
        config=GeminiLiveConfig(),
        registry=CommandRegistry(),
        api_key="dummy",
        mark_registry=marks,
        marks_collector_fn=lambda: collected,
        cursor_info_fn=lambda: {"x": 100, "y": 100},
        screen_grab_fn=lambda: Image.new("RGB", (64, 64), (20, 20, 20)),
    )

    jpeg_passive = runner._capture_jpeg(update_marks=False)
    assert jpeg_passive
    assert marks.get(1) is not None and marks.get(1).name == "Liked Songs"

    jpeg_refresh = runner._capture_jpeg(update_marks=True)
    assert jpeg_refresh
    assert marks.get(1) is not None and marks.get(1).name == "Edit details"

    # Default echo gate threshold is now 0.024 for effortless mid-speech barge-in.
    frame = np.full(160, 1000, dtype=np.int16)
    assert int(np.max(np.abs(apply_playback_echo_gate(frame, rms=0.015, playback_active=True)))) == 0
    assert np.array_equal(apply_playback_echo_gate(frame, rms=0.04, playback_active=True), frame)

    # read_screen_text(action='click_text') attaches post-action screen with click marker; read_all does not.
    fake_ocr = SimpleNamespace(
        recognize_screen=lambda: OCRResult(
            text="Liked Songs",
            words=[
                OCRWord(text="Liked", x=180, y=300, left=140, top=285, right=220, bottom=315, line=0),
                OCRWord(text="Songs", x=255, y=300, left=225, top=285, right=285, bottom=315, line=0),
            ],
            lines=["Liked Songs"],
        )
    )
    reg = CommandRegistry()
    reg.register(
        ScreenOCRPlugin(
            ocr_engine=fake_ocr,
            guard=UIAutomationGuard(enabled=True),
            click_fn=lambda *_a: None,
        )
    )
    screen_calls: list[tuple[float, float] | None] = []

    async def _fake_send_screen(last_click=None) -> bool:
        screen_calls.append(last_click)
        return True

    r_click = asyncio.run(
        execute_live_tool_call(
            reg,
            "read_screen_text",
            {"action": "click_text", "query": "Liked Songs"},
            send_screen_fn=_fake_send_screen,
            post_action_delay=0.0,
        )
    )
    assert r_click["ok"] is True
    assert r_click.get("updated_screen_attached") is True
    assert len(screen_calls) == 1 and screen_calls[0] is not None

    screen_calls.clear()
    r_read = asyncio.run(
        execute_live_tool_call(
            reg,
            "read_screen_text",
            {"action": "read_all"},
            send_screen_fn=_fake_send_screen,
            post_action_delay=0.0,
        )
    )
    assert r_read["ok"] is True
    assert "updated_screen_attached" not in r_read
    assert screen_calls == []
