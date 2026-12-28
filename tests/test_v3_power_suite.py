"""Tests for Jarvis/Ultron v3.0 power suite and fast UIA chat locating."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx

from jarvis.commands.apps import CloseAppPlugin, OpenAppPlugin
from jarvis.commands.base import RiskLevel
from jarvis.commands.briefing import MorningBriefingPlugin
from jarvis.commands.clipboard_files import ClipboardAndFilesPlugin
from jarvis.commands.laptop_controls import SystemControlsPlugin
from jarvis.commands.learning import WatchDemoPlugin
from jarvis.commands.registry import CommandRegistry, create_default_registry
from jarvis.commands.reminders import ReminderControlPlugin
from jarvis.commands.routines import RoutineControlPlugin
from jarvis.commands.ui_control import ClickScreenPlugin, UIAutomationGuard
from jarvis.commands.web_intel import LiveWebSearchPlugin, SummarizeActivePagePlugin
from jarvis.commands.whatsapp import WhatsAppActionPlugin
from jarvis.commands.windows_mgr import WindowControlPlugin
from jarvis.config import JarvisConfig
from jarvis.controller import JarvisController
from jarvis.events import AssistantState
from jarvis.memory.demo_recorder import RecordedStep, format_steps_as_instruction
from jarvis.memory.learner import LearningStore
from jarvis.memory.routines import RoutineStore
from jarvis.services.autostart import is_autostart_enabled, set_autostart_enabled
from jarvis.services.reminders import ReminderManager, parse_alarm_time
from jarvis.state_machine import AssistantStateMachine
from jarvis.vision.ui_tree import UIElementMatch, rank_ui_elements


def test_whatsapp_action_fast_open_draft_and_confirmed_send() -> None:
    guard = UIAutomationGuard(enabled=True)
    clicks: list[tuple] = []
    typed: list[tuple[str, bool]] = []
    pressed: list[str] = []
    locator = MagicMock()

    # Sidebar hit found immediately (zero Ctrl+F needed)
    locator.find_elements.return_value = [
        UIElementMatch("Friend Circle, 10:15 AM", "ListItem", 180, 260, 200, 60, "WhatsApp")
    ]
    wa = WhatsAppActionPlugin(
        guard,
        locator,
        window_focus_fn=lambda: True,
        click_fn=lambda x, y, btn, dbl: clicks.append((x, y, btn, dbl)),
        type_fn=lambda t, enter: typed.append((t, enter)),
        press_fn=pressed.append,
        sleep_fn=lambda _s: None,
    )
    res_open = wa.execute({"action": "open_chat", "contact": "Friend Circle"})
    assert res_open.success is True
    assert res_open.data["used_search"] is False
    assert clicks == [(180, 260, "left", False)]

    # Draft message NEVER presses Enter automatically
    res_draft = wa.execute({"action": "draft_message", "contact": "Friend Circle", "message": "Hello team"})
    assert res_draft.success is True
    assert typed[-1] == ("Hello team", False)
    assert "enter" not in pressed

    # send_message requires confirmed=True
    res_ask = wa.execute({"action": "send_message", "contact": "Friend Circle", "message": "Hello team"})
    assert res_ask.success is False
    assert res_ask.data["needs_confirmation"] is True

    res_send = wa.execute(
        {"action": "send_message", "contact": "Friend Circle", "message": "Hello team", "confirmed": True}
    )
    assert res_send.success is True
    assert pressed[-1] == "enter"

    # Search fallback when chat not visible initially
    clicks.clear()
    typed.clear()
    pressed.clear()
    calls = [0]

    def fake_find(query="", control_type="", **_kw):
        calls[0] += 1
        if control_type == "edit":
            return [UIElementMatch("Search", "Edit", 200, 140, 260, 30, "WhatsApp")]
        if calls[0] == 1:
            return []  # Not visible before search
        return [UIElementMatch("Alex Team", "ListItem", 200, 250, 200, 60, "WhatsApp")]

    locator.find_elements.side_effect = fake_find
    res_fb = wa.execute({"action": "open_chat", "contact": "Alex"})
    assert res_fb.success is True
    assert res_fb.data["used_search"] is True
    assert typed == [("Alex", False)]


def test_watch_demo_formats_and_saves_workflow(tmp_path: Path) -> None:
    steps = [
        RecordedStep("right_click", "Message bubble", "ListItem", "WhatsApp", 830, 640),
        RecordedStep("click", "Select messages", "MenuItem", "WhatsApp", 860, 690),
        RecordedStep("key", keys="delete"),
    ]
    app, text = format_steps_as_instruction(steps)
    assert app == "whatsapp"
    assert "Right-click 'Message bubble'" in text
    assert "Press delete" in text

    store = LearningStore(tmp_path / "memory")
    fake_rec = MagicMock()
    fake_rec.start.return_value = True
    fake_rec.pending_meta = ("Delete msg demo", "")
    fake_rec.stop.return_value = steps

    plugin = WatchDemoPlugin(fake_rec, store)
    assert plugin.execute({"action": "start"}).success is True
    res_stop = plugin.execute({"action": "stop"})
    assert res_stop.success is True
    assert res_stop.data["step_count"] == 3
    saved = store.list_lessons(app="whatsapp")
    assert len(saved) == 1
    assert saved[0].category == "workflow"


def test_routines_store_and_safe_only_execution(tmp_path: Path) -> None:
    rstore = RoutineStore(tmp_path / "memory")
    reg = CommandRegistry()

    safe_calls: list[dict] = []

    class SafeStub:
        spec = SimpleNamespace(name="open_app", risk=RiskLevel.SAFE)
        patterns = []

        def execute(self, args):
            safe_calls.append(dict(args))
            return SimpleNamespace(success=True, spoken_response="Opened.")

    class ConfirmStub:
        spec = SimpleNamespace(name="close_app", risk=RiskLevel.CONFIRM)
        patterns = []

        def execute(self, _args):
            raise AssertionError("CONFIRM tool must never run inside a routine")

    reg.register(SafeStub())
    reg.register(ConfirmStub())
    plugin = RoutineControlPlugin(rstore, lambda: reg)

    # Reject CONFIRM tool in save
    bad = plugin.execute(
        {
            "action": "save",
            "name": "unsafe mode",
            "steps_json": json.dumps([{"tool": "close_app", "args": {"app": "brave"}}]),
        }
    )
    assert bad.success is False

    # Save & run SAFE routine
    ok_save = plugin.execute(
        {
            "action": "save",
            "name": "study mode",
            "description": "Open Obsidian and Brave",
            "steps_json": json.dumps(
                [
                    {"tool": "open_app", "args": {"app": "obsidian"}},
                    {"tool": "open_app", "args": {"app": "brave"}},
                ]
            ),
        }
    )
    assert ok_save.success is True
    assert rstore.markdown_path.exists()

    ok_run = plugin.execute({"action": "run", "name": "study mode"})
    assert ok_run.success is True
    assert len(safe_calls) == 2


def test_live_web_search_and_active_page_summarizer() -> None:
    def fake_get(url: str, **_kw):
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status.return_value = None
        if "wttr.in" in url:
            resp.json.return_value = {
                "current_condition": [{"temp_C": "29", "FeelsLikeC": "31", "humidity": "65", "windspeedKmph": "12", "weatherDesc": [{"value": "Partly cloudy"}]}],
                "nearest_area": [{"areaName": [{"value": "Mumbai"}]}],
                "weather": [{"mintempC": "24", "maxtempC": "32"}],
            }
        elif "finance.yahoo.com" in url:
            resp.json.return_value = {
                "chart": {"result": [{"meta": {"symbol": "BTC-INR", "currency": "INR", "regularMarketPrice": 4200000.0, "chartPreviousClose": 4000000.0}}]}
            }
        elif "api.duckduckgo.com" in url:
            resp.json.return_value = {"Heading": "ISRO", "AbstractText": "India's national space agency."}
        elif "youtube.com" in url:
            resp.text = '<html><head><title>Jarvis Demo - YouTube</title></head><script>"shortDescription":"Voice assistant build guide."</script></html>'
        else:
            resp.text = "<html><head><title>Example Article</title></head><body><script>bad()</script><p>Clean readable body text.</p></body></html>"
        return resp

    web = LiveWebSearchPlugin(http_get=fake_get)
    w_res = web.execute({"query": "Mumbai", "kind": "weather"})
    assert w_res.success is True and "29°C" in w_res.spoken_response

    f_res = web.execute({"query": "bitcoin price", "kind": "finance"})
    assert f_res.success is True and "BTC-INR" in f_res.spoken_response and "up 5.0 percent" in f_res.spoken_response

    g_res = web.execute({"query": "ISRO", "kind": "general"})
    assert g_res.success is True and "space agency" in g_res.spoken_response.lower()

    summ = SummarizeActivePagePlugin(
        url_getter=lambda: ("Example - Brave", "https://example.com/post"),
        http_get=fake_get,
    )
    s_res = summ.execute({})
    assert s_res.success is True
    assert "Clean readable body text" in s_res.data["content"]
    assert "bad()" not in s_res.data["content"]

    yt_res = summ.execute({"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"})
    assert yt_res.success is True
    assert "Voice assistant build guide" in yt_res.data["content"]


def test_clipboard_and_files_plugin_with_secret_block(tmp_path: Path) -> None:
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    doc = desktop / "notes.txt"
    doc.write_text("Quantum mechanics exam summary.", encoding="utf-8")
    env_file = desktop / ".env"
    env_file.write_text("SECRET=DO_NOT_READ", encoding="utf-8")

    clip = {"text": "Hello clipboard"}
    plugin = ClipboardAndFilesPlugin(
        home_dir=tmp_path,
        read_clip_fn=lambda: clip["text"],
        write_clip_fn=lambda t: clip.__setitem__("text", t),
    )
    assert "Hello clipboard" in plugin.execute({"action": "read_clipboard"}).spoken_response
    assert plugin.execute({"action": "write_clipboard", "text": "Updated"}).success is True
    assert clip["text"] == "Updated"

    found = plugin.execute({"action": "find_files", "query": "notes"})
    assert found.success is True and found.data["count"] == 1
    assert ".env" not in str(plugin.execute({"action": "find_files"}).data["files"])

    read_ok = plugin.execute({"action": "read_document", "query": "notes"})
    assert read_ok.success is True and "Quantum mechanics" in read_ok.data["content"]

    blocked = plugin.execute({"action": "read_document", "query": str(env_file)})
    assert blocked.success is False


def test_window_control_plugin_with_fakes() -> None:
    snapped: list[tuple[str, str]] = []
    plugin = WindowControlPlugin(
        list_fn=lambda: [(1, "Brave"), (2, "WhatsApp")],
        focus_fn=lambda q: "Brave" if "brave" in q.lower() else None,
        snap_fn=lambda q, side: (snapped.append((q, side)), f"{q.title()}")[1],
        minimize_others_fn=lambda _q: 3,
        state_fn=lambda _q, _c: "Brave",
    )
    assert plugin.execute({"action": "list"}).data["count"] == 2
    assert plugin.execute({"action": "focus", "window": "brave"}).success is True
    assert plugin.execute({"action": "snap_split", "window": "brave", "second_window": "whatsapp"}).success is True
    assert snapped == [("brave", "left"), ("whatsapp", "right")]
    assert plugin.execute({"action": "minimize_others", "window": "brave"}).data["minimized_count"] == 3


def test_reminders_manager_plugin_and_proactive_announce(tmp_path: Path) -> None:
    now_t = [1000.0]
    fired: list[str] = []
    mgr = ReminderManager(
        tmp_path / "reminders.json",
        on_fire=lambda r: fired.append(r.label),
        clock_fn=lambda: now_t[0],
    )
    r_plugin = ReminderControlPlugin(mgr)
    res_set = r_plugin.execute({"action": "set_timer", "delay_seconds": 10, "label": "Tea"})
    assert res_set.success is True
    assert len(mgr.list_active()) == 1

    now_t[0] = 1015.0
    mgr.check_due()
    assert fired == ["Tea"]
    assert mgr.list_active() == []

    dt_alarm = parse_alarm_time("7:30 am", now_dt=datetime(2026, 12, 20, 10, 0))
    assert dt_alarm.day == 21 and dt_alarm.hour == 7 and dt_alarm.minute == 30

    # Proactive TTS announcement runs cleanly when IDLE
    sm = AssistantStateMachine()
    spoken: list[str] = []
    fake_tts = MagicMock()
    fake_tts.speak.side_effect = lambda msg, **_kw: (spoken.append(msg), True)[1]
    fake_mic = MagicMock()
    ctrl = JarvisController(
        config=JarvisConfig(),
        state_machine=sm,
        mic=fake_mic,
        wakeword=None,
        recorder=MagicMock(),
        transcriber=MagicMock(),
        router=MagicMock(),
        tts=fake_tts,
        chimes=MagicMock(),
    )
    assert ctrl.announce_proactive("Reminder, sir: Drink water.") is True
    assert spoken == ["Reminder, sir: Drink water."]
    assert sm.state == AssistantState.IDLE


def test_system_controls_briefing_autostart_and_full_registry(tmp_path: Path) -> None:
    sys_p = SystemControlsPlugin(
        get_brightness_fn=lambda: 50,
        set_brightness_fn=lambda _v: True,
        set_theme_fn=lambda _d: True,
        open_uri_fn=lambda _u: None,
        list_outputs_fn=lambda: [{"id": "dev-1", "name": "Headphones"}],
        switch_output_fn=lambda _id: True,
        health_fn=lambda: {
            "cpu_pct": 18.0,
            "ram_pct": 54.0,
            "ram_used_gb": 8.6,
            "ram_total_gb": 16.0,
            "battery_pct": 85,
            "top_processes": [{"name": "brave.exe", "ram_pct": 12.0}],
        },
    )
    assert "18.0 percent" in sys_p.execute({"action": "health"}).spoken_response
    assert "65 percent" in sys_p.execute({"action": "brightness", "value": "up"}).spoken_response
    assert sys_p.execute({"action": "dark_mode"}).success is True
    assert sys_p.execute({"action": "switch_audio_output", "device": "headphones"}).success is True

    brief = MorningBriefingPlugin(
        weather_fn=lambda _c: {"location": "Ahmedabad", "temp_c": "27", "condition": "Sunny"},
        battery_fn=lambda: SimpleNamespace(percent=91, power_plugged=False),
        now_fn=lambda: datetime(2026, 12, 20, 8, 15),
    )
    b_res = brief.execute({})
    assert b_res.success is True
    assert "Good morning" in b_res.spoken_response
    assert "27°C" in b_res.spoken_response
    assert "91 percent" in b_res.spoken_response

    startup_dir = tmp_path / "Startup"
    assert is_autostart_enabled(startup_dir) is False
    assert set_autostart_enabled(True, project_dir=tmp_path, startup_dir=startup_dir) is True
    assert is_autostart_enabled(startup_dir) is True
    assert set_autostart_enabled(False, startup_dir=startup_dir) is False

    # Verify default registry builds cleanly with all v3.0 tools
    reg = create_default_registry(JarvisConfig())
    names = {p.spec.name for p in reg.plugins}
    for required in (
        "whatsapp_action",
        "watch_demo",
        "routine_control",
        "live_web_search",
        "summarize_active_page",
        "clipboard_and_files",
        "window_control",
        "reminder_control",
        "system_controls",
        "morning_briefing",
    ):
        assert required in names, f"Missing tool: {required}"


def test_log_bugfixes_head_fuzzy_taskbar_guard_store_close_and_open_folder(tmp_path: Path) -> None:
    # 1. Head-fuzzy match handles 'MommmChat' -> 'MomChat ❤️❤️, 11:02 AM, How are you?'
    elems = [
        UIElementMatch("Dad, 10:00 AM, Call me", "ListItem", 180, 620, 220, 60, "WhatsApp"),
        UIElementMatch("MomChat ❤️❤️, 11:02 AM, How are you?", "ListItem", 180, 310, 220, 60, "WhatsApp"),
    ]
    ranked = rank_ui_elements(elems, query="MommmChat")
    assert ranked and ranked[0].name.startswith("MomChat")

    # 2. ClickScreenPlugin clamps y=950 above taskbar unless target explicitly mentions taskbar/start
    guard = UIAutomationGuard(enabled=True)
    clicks: list[tuple] = []
    click_p = ClickScreenPlugin(guard, click_fn=lambda x, y, btn, dbl: clicks.append((x, y, btn, dbl)))
    r_msg = click_p.execute({"x": 500, "y": 950, "target_description": "WhatsApp message input box"})
    assert r_msg.success is True
    assert clicks[-1][1] < 944
    assert r_msg.data.get("clamped_above_taskbar") is True

    r_tb = click_p.execute({"x": 284, "y": 972, "target_description": "Taskbar Start button"})
    assert r_tb.success is True
    assert clicks[-1][1] == 972.0

    # 3. WhatsAppActionPlugin presses escape when search fails & uses fallback y < 940
    pressed: list[str] = []
    wa_clicks: list[tuple] = []
    locator = MagicMock()
    locator.find_elements.return_value = []
    wa = WhatsAppActionPlugin(
        guard,
        locator,
        window_focus_fn=lambda: True,
        click_fn=lambda x, y, btn, dbl: wa_clicks.append((x, y, btn, dbl)),
        type_fn=lambda _t, _e: None,
        press_fn=pressed.append,
        sleep_fn=lambda _s: None,
    )
    r_fail = wa.execute({"action": "open_chat", "contact": "unknown_xyz"})
    assert r_fail.success is False
    assert "escape" in pressed
    assert "visible_chats" in r_fail.data

    wa_clicks.clear()
    r_draft = wa.execute({"action": "draft_message", "message": "Hi"})
    assert r_draft.success is True
    assert wa_clicks[0][1] < 940

    # 4. CloseAppPlugin handles Microsoft Store & Task Manager; OpenAppPlugin resolves 'taskmgr'
    store_proc = MagicMock()
    store_proc.info = {"name": "WinStore.App.exe"}
    tm_proc = MagicMock()
    tm_proc.info = {"name": "Taskmgr.exe"}
    closer = CloseAppPlugin(
        {"microsoft store": "ms-windows-store:", "task manager": "taskmgr.exe"},
        process_iter_fn=lambda _attrs: [store_proc, tm_proc],
    )
    assert closer.execute({"app": "Microsoft Store"}).success is True
    store_proc.terminate.assert_called_once()
    assert closer.execute({"app": "task manager"}).success is True
    tm_proc.terminate.assert_called_once()

    opener = OpenAppPlugin({"task manager": "taskmgr.exe"}, discover_start_menu=False, launcher=lambda _t: None)
    assert opener.resolve_app("taskmgr") is not None

    # 5. ClipboardAndFilesPlugin ranks unzipped Study Vault/ folder above Study Vault.zip & opens it
    dl = tmp_path / "Downloads"
    dl.mkdir()
    vault_dir = dl / "Study Vault"
    physics_dir = vault_dir / "PHYSICS"
    physics_dir.mkdir(parents=True)
    (dl / "Study Vault.zip").write_bytes(b"zip")
    opened_paths: list[str] = []
    cf = ClipboardAndFilesPlugin(home_dir=tmp_path, open_path_fn=opened_paths.append)
    r_open = cf.execute({"action": "open_folder", "query": "Study Vault", "folder": "downloads"})
    assert r_open.success is True
    assert r_open.data["is_dir"] is True
    assert opened_paths == [str(vault_dir)]

    r_nested = cf.execute({"action": "open_folder", "query": "Study Vault/PHYSICS", "folder": "downloads"})
    assert r_nested.success is True
    assert opened_paths[-1] == str(physics_dir)
