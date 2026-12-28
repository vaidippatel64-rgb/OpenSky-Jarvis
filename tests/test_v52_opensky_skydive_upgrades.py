"""Tests for OpenSky-Jarvis v5.2 (OpenSkydive 5 + OpenSky 3 reliability & onboarding upgrades)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from jarvis.commands.registry import CommandRegistry
from jarvis.commands.ui_control import (
    JARVIS_INPUT_MAGIC,
    ClickMarkPlugin,
    ClickScreenPlugin,
    HighlightScreenPlugin,
    PressKeyPlugin,
    ScrollScreenPlugin,
    TypeTextPlugin,
    UIAutomationGuard,
    win32_click,
    win32_press_key,
    win32_scroll,
)
from jarvis.security.safety_gate import (
    DisplayFrameFence,
    SafetyGate,
    WindowIdentity,
    contains_luhn_card_number,
)
from jarvis.services.takeover import VK_ESCAPE, HumanTakeoverMonitor
from jarvis.ui.setup_wizard import (
    SetupWizardDialog,
    WizardSettings,
    apply_wizard_settings,
    detect_api_key_provider,
    needs_first_run_setup,
)
from jarvis.ui.spotlight import SpotlightOverlay
from jarvis.vision.action_guard import (
    ActionRepeatGuard,
    check_pre_click_redraw,
    expected_control_state,
    up_to_next_look,
)
from jarvis.vision.dsl import (
    DSLAnnotate,
    DSLClick,
    DSLClickMark,
    DSLDone,
    DSLHotkey,
    DSLScroll,
    DSLType,
    StreamingDSLFeed,
)
from jarvis.vision.som import MarkRegistry, ScreenMark
from jarvis.vision.ui_tree import UIElementLocator, UIElementMatch
from jarvis.vision.uia_helper import OutOfProcessUIAClient
from jarvis.vision.vision_agent import VisionActionAgent


# 1. Line-streaming DSL & VisionActionAgent integration
def test_streaming_dsl_feed_and_vision_agent_streaming_execution() -> None:
    feed = StreamingDSLFeed()
    # Chunk splits right inside a command line.
    assert feed.feed("click_mark 3 left : Exp") == []
    emitted = feed.feed("ort\ntype enter:Quarterly report\nhotkey ctrl+s\n")
    assert len(emitted) == 3
    assert isinstance(emitted[0], DSLClickMark) and emitted[0].mark_id == 3 and emitted[0].expected_name == "Export"
    assert isinstance(emitted[1], DSLType) and emitted[1].text == "Quarterly report" and emitted[1].press_enter is True
    assert isinstance(emitted[2], DSLHotkey) and emitted[2].keys == "ctrl+s"
    assert isinstance(feed.feed("circle 200,300,40 : Here\nscroll down 4\n")[0], DSLAnnotate)
    assert feed.feed("done Export finished\n") == [DSLDone(summary="Export finished")]

    guard = UIAutomationGuard(enabled=True)
    marks = MarkRegistry()
    marks.update([ScreenMark(3, "Export", "Button", 200, 300, 160, 280, 240, 320, "App")])
    events: list[str] = []
    reg = CommandRegistry()
    safe_gate = SafetyGate(identity_fn=lambda: WindowIdentity(hwnd=1, pid=10, process_name="notepad.exe", title="Notes"))
    reg.register(
        ClickMarkPlugin(
            guard,
            marks,
            click_fn=lambda x, y, _b, _d: events.append(f"click:{round(x)},{round(y)}"),
            safety_gate=safe_gate,
        )
    )
    reg.register(
        ClickScreenPlugin(
            guard,
            click_fn=lambda x, y, _b, _d: events.append(f"click_xy:{round(x)},{round(y)}"),
            safety_gate=safe_gate,
        )
    )
    reg.register(
        TypeTextPlugin(
            guard,
            type_fn=lambda t, enter: events.append(f"type:{t}:{enter}"),
            safety_gate=safe_gate,
        )
    )

    def _stream(_jpg: bytes, _prompt: str):
        yield "click_mark 3 : Export\n"
        # A second blind click in the same frame must be deferred until next capture.
        yield "click 500,500 : BlindSecond\n"
        yield "done Streamed cleanly\n"

    agent = VisionActionAgent(
        lambda: reg,
        guard,
        marks,
        capture_fn=lambda _lc: (b"jpg", marks.compact_legend(), "Notes"),
        model_stream_fn=_stream,
        safety_gate=safe_gate,
        sleep_fn=lambda _s: None,
    )
    res = agent.run("Export notes")
    assert res.success is True
    assert res.data.get("stream_dsl") is True
    assert events == ["click:200,300"]

    # JSON fallback inside streaming mode still works seamlessly.
    agent_json = VisionActionAgent(
        lambda: reg,
        guard,
        marks,
        capture_fn=lambda _lc: (b"jpg", [], "Notes"),
        model_stream_fn=lambda _j, _p: iter(['{"status": "done", ', '"action": "none", "summary": "JSON OK"}']),
        safety_gate=safe_gate,
        sleep_fn=lambda _s: None,
    )
    res_json = agent_json.run("Check notes")
    assert res_json.success is True and "JSON OK" in res_json.spoken_response


# 2. Win32 magic tag + 3 quiet timers + double-Esc human takeover
def test_magic_tag_stamped_and_takeover_ignores_synthetic_events() -> None:
    captured_extras: list[int] = []

    def _fake_send(inputs) -> None:
        for inp in inputs:
            if inp.type == 0:
                captured_extras.append(int(inp.mi.dwExtraInfo))
            elif inp.type == 1:
                captured_extras.append(int(inp.ki.dwExtraInfo))

    with patch("jarvis.commands.ui_control._send_inputs", side_effect=_fake_send):
        win32_click(400, 400, restore_cursor=False)
        win32_scroll("down", 2)
        win32_press_key("ctrl+c")

    assert captured_extras
    assert all(extra == JARVIS_INPUT_MAGIC for extra in captured_extras)

    now = [100.0]
    reasons: list[str] = []
    guard = UIAutomationGuard(enabled=True)
    mon = HumanTakeoverMonitor(
        guard,
        on_takeover=reasons.append,
        cursor_pos_fn=lambda: (100, 100),
        key_down_fn=lambda _vk: False,
        release_keys_fn=lambda: None,
        pointer_quiet_ms=300,
        click_quiet_ms=600,
        keyboard_quiet_ms=500,
        mouse_override_enabled=True,
        clock_fn=lambda: now[0],
    )
    mon.begin_ui_activity()
    # Jarvis's own magic-tagged input MUST be ignored.
    assert mon.record_human_event("pointer", extra_info=JARVIS_INPUT_MAGIC) is None
    assert not mon.is_in_quiet_period()
    assert not guard.aborted

    # Real user click triggers quiet timer + takeover immediately.
    assert mon.record_human_event("click", extra_info=0) == "human_click"
    assert mon.is_in_quiet_period("click") is True
    now[0] += 0.7
    assert mon.is_in_quiet_period("click") is False

    # Double-Esc triggers even after clearing takeover.
    guard.clear_takeover()
    assert mon.record_human_event("keyboard", extra_info=0, vk=VK_ESCAPE) == "human_keyboard"
    now[0] += 0.4
    guard.clear_takeover()
    assert mon.record_human_event("keyboard", extra_info=0, vk=VK_ESCAPE) == "double_esc"
    mon.end_ui_activity()


# 3. Host SafetyGate & DisplayFrameFence
def test_safety_gate_and_display_frame_fence() -> None:
    # Password manager / UAC blocked.
    gate_pw = SafetyGate(
        identity_fn=lambda: WindowIdentity(hwnd=11, pid=99, process_name="Bitwarden.exe", title="Bitwarden")
    )
    assert gate_pw.check_foreground().outcome == "block"
    assert gate_pw.check_click("Copy").outcome == "block"

    gate_uac = SafetyGate(
        identity_fn=lambda: WindowIdentity(hwnd=12, pid=100, process_name="consent.exe", title="UAC")
    )
    assert gate_uac.check_text_input("hello").outcome == "block"

    # Destructive commands & Luhn card number require confirmation.
    gate_ok = SafetyGate(
        identity_fn=lambda: WindowIdentity(hwnd=13, pid=101, process_name="powershell.exe", title="PowerShell")
    )
    assert contains_luhn_card_number("4111 1111 1111 1111") is True
    assert contains_luhn_card_number("1234 5678 9012 3456") is False
    assert gate_ok.check_text_input("rm -rf /tmp/foo").outcome == "confirm"
    assert gate_ok.check_text_input("Remove-Item C:\\x -Recurse").outcome == "confirm"
    assert gate_ok.check_text_input("DROP TABLE users;").outcome == "confirm"
    assert gate_ok.check_text_input("card 4111 1111 1111 1111").outcome == "confirm"
    assert gate_ok.check_text_input("hello world").outcome == "allow"
    assert gate_ok.check_hotkey("ctrl+alt+del").outcome == "block"
    assert gate_ok.check_hotkey("shift+delete").outcome == "confirm"

    # Sensitive window title triggers confirm on click.
    gate_pay = SafetyGate(
        identity_fn=lambda: WindowIdentity(hwnd=14, pid=102, process_name="brave.exe", title="Amazon Checkout")
    )
    assert gate_pay.check_click("Continue").outcome == "confirm"
    assert gate_pay.check_click("Continue", confirmed=True).outcome == "allow"

    # DisplayFrameFence detects window switch and recycled HWND start_time_ticks.
    w1 = WindowIdentity(hwnd=500, pid=200, process_name="notepad.exe", title="A", start_time_ticks=1000, monitor_bounds=(0, 0, 1920, 1080))
    w2 = WindowIdentity(hwnd=500, pid=200, process_name="notepad.exe", title="A", start_time_ticks=2000, monitor_bounds=(0, 0, 1920, 1080))
    w3 = WindowIdentity(hwnd=501, pid=200, process_name="notepad.exe", title="B", start_time_ticks=1000, monitor_bounds=(0, 0, 1920, 1080))
    fence = DisplayFrameFence(identity_fn=lambda: w1)
    snap = fence.snapshot()
    assert fence.verify(snap, current=w1)[0] is True
    assert fence.verify(snap, current=w2)[0] is False
    assert fence.verify(snap, current=w3)[0] is False


# 4. Annotation-only Guide Mode & HighlightScreenPlugin patterns + Platter overlay
def test_guide_mode_blocks_input_and_draws_annotations() -> None:
    guard = UIAutomationGuard(enabled=True, guide_mode=True)
    clicks: list[tuple[float, float]] = []
    highlights: list[tuple] = []
    cleared: list[bool] = []
    safe_gate = SafetyGate(identity_fn=lambda: WindowIdentity(hwnd=1, pid=1, process_name="notepad.exe", title="Doc"))

    click_p = ClickScreenPlugin(
        guard,
        click_fn=lambda x, y, _b, _d: clicks.append((x, y)),
        on_highlight_visual=lambda l, t, r, b, shape="box", label="": highlights.append((l, t, r, b, shape, label)),
        safety_gate=safe_gate,
    )
    res_click = click_p.execute({"x": 300, "y": 400, "target_description": "Save"})
    assert res_click.success is True and res_click.data.get("guide_mode") is True
    assert clicks == []
    assert len(highlights) == 1 and highlights[0][4] == "arrow"

    assert TypeTextPlugin(guard, type_fn=lambda *_a: clicks.append((0, 0)), safety_gate=safe_gate).execute({"text": "hi"}).data.get("blocked_by_guide_mode") is True
    assert PressKeyPlugin(guard, press_fn=lambda _k: clicks.append((0, 0)), safety_gate=safe_gate).execute({"keys": "enter"}).data.get("blocked_by_guide_mode") is True
    assert ScrollScreenPlugin(guard, scroll_fn=lambda *_a: clicks.append((0, 0)), safety_gate=safe_gate).execute({"direction": "down"}).data.get("blocked_by_guide_mode") is True
    assert clicks == []

    hl = HighlightScreenPlugin(
        on_highlight_visual=lambda l, t, r, b, shape="box", label="": highlights.append((l, t, r, b, shape, label)),
        on_clear_visual=lambda: cleared.append(True),
    )
    reg = CommandRegistry()
    reg.register(hl)
    hit_guide = reg.match_direct("show me where Export is")
    assert hit_guide is not None and hit_guide[1] == {"name": "export", "shape": "arrow"}
    hit_clear = reg.match_direct("clear annotations")
    assert hit_clear is not None and hit_clear[1] == {"action": "clear"}
    assert hl.execute({"action": "clear"}).success is True and cleared == [True]

    app = QApplication.instance() or QApplication([])
    assert app is not None
    overlay = SpotlightOverlay()
    overlay.show_annotation_normalized(100, 100, 300, 200, shape="platter", label="Tip")
    assert overlay._shape == "platter"
    overlay.clear_annotations()
    assert not overlay.isVisible()


# 5. Stateful instant scroll repeats
def test_scroll_screen_stateful_instant_repeats() -> None:
    guard = UIAutomationGuard(enabled=True)
    scrolled: list[tuple[str, int]] = []
    safe_gate = SafetyGate(identity_fn=lambda: WindowIdentity(hwnd=1, pid=1, process_name="brave.exe", title="Docs"))
    sp = ScrollScreenPlugin(guard, scroll_fn=lambda d, a: scrolled.append((d, a)), safety_gate=safe_gate)
    reg = CommandRegistry()
    reg.register(sp)

    # Before any scroll, 'again' / 'more' MUST NOT match direct routing.
    assert reg.match_direct("again") is None
    assert reg.match_direct("a little more") is None

    hit_lot = reg.match_direct("scroll down a lot")
    assert hit_lot is not None and hit_lot[1] == {"direction": "down", "amount": 7}
    assert sp.execute(hit_lot[1]).success is True

    hit_again = reg.match_direct("again")
    assert hit_again is not None
    assert sp.execute(hit_again[1]).success is True

    hit_half = reg.match_direct("a little more")
    assert hit_half is not None
    assert sp.execute(hit_half[1]).success is True

    assert scrolled == [("down", 7), ("down", 7), ("down", 3)]


# 6. Out-of-process C# UIA helper client & locator integration
def test_out_of_process_uia_client_and_locator_fallback() -> None:
    payload = json.dumps(
        {
            "window_id": "abc123",
            "window_title": "Sample App",
            "hwnd": 42,
            "pid": 77,
            "controls": [
                {"id": "c1", "name": "Export PDF", "role": "Button", "x": 200, "y": 150, "width": 80, "height": 30, "state": True}
            ],
        }
    )
    client = OutOfProcessUIAClient(
        Path("bin/UiaHelper.exe"),
        run_fn=lambda *_a, **_k: SimpleNamespace(returncode=0, stdout=payload),
    )
    win_id, matches = client.snapshot(window="Sample")
    assert win_id == "abc123"
    assert len(matches) == 1 and isinstance(matches[0], UIElementMatch)
    assert matches[0].control_id == "c1" and matches[0].state is True

    # Timeout never raises or hangs.
    def _timeout(*_a, **_k):
        raise subprocess.TimeoutExpired(cmd="UiaHelper.exe", timeout=1.0)

    t_client = OutOfProcessUIAClient(Path("bin/UiaHelper.exe"), run_fn=_timeout)
    assert t_client.snapshot() == ("", [])

    locator = UIElementLocator(oop_client=client, use_out_of_process=True)
    found = locator.find_elements(query="Export PDF", window="Sample")
    assert len(found) == 1 and found[0].name == "Export PDF"

    if sys.platform == "win32" and Path("bin/UiaHelper.exe").exists():
        real_client = OutOfProcessUIAClient(Path("bin/UiaHelper.exe"), timeout_seconds=1.5)
        wid, _ctrls = real_client.snapshot(max_nodes=15)
        assert isinstance(wid, str)


# 7. ActionGuard (up_to_next_look, redraw check, expected state, anti-repeat)
def test_action_guard_helpers() -> None:
    batch = [
        {"tool": "click_mark", "args": {"mark_id": 1}},
        {"tool": "type_text", "args": {"text": "abc"}},
        {"tool": "click_mark", "args": {"mark_id": 2}},
    ]
    trimmed, note = up_to_next_look(batch)
    assert len(trimmed) == 2 and "fresh look_at_screen" in note

    with_look = [
        {"tool": "click_mark", "args": {"mark_id": 1}},
        {"tool": "look_at_screen", "args": {}},
        {"tool": "click_mark", "args": {"mark_id": 2}},
    ]
    kept, note2 = up_to_next_look(with_look)
    assert len(kept) == 3 and note2 == ""

    img_a = Image.fromarray(np.full((100, 100, 3), 50, dtype=np.uint8))
    img_b = Image.fromarray(np.full((100, 100, 3), 52, dtype=np.uint8))
    img_c = Image.fromarray(np.full((100, 100, 3), 220, dtype=np.uint8))
    assert check_pre_click_redraw(img_a, img_b, 500, 500)[0] is True
    assert check_pre_click_redraw(img_a, img_c, 500, 500)[0] is False

    assert expected_control_state("click", "CheckBox", False) is True
    assert expected_control_state("click", "CheckBox", True) is False
    assert expected_control_state("click", "TabItem", False) is True

    rg = ActionRepeatGuard(coord_tolerance_norm=5.0)
    sig1 = rg.build_signature("click_screen", {"x": 200, "y": 300})
    sig2 = rg.build_signature("click_screen", {"x": 203, "y": 302})
    rg.record_attempt(sig1, changed=False)
    assert rg.is_blocked_repeat(sig2) is True
    rg.record_attempt(sig1, changed=True)
    assert rg.is_blocked_repeat(sig2) is False


# 8. First-Run Setup Wizard helpers & offscreen dialog
def test_setup_wizard_helpers_and_dialog(tmp_path: Path) -> None:
    dummy_gem = "AIza" + "Sy" + "DUMMY1234567890"
    dummy_or = "sk-" + "or-v1-" + "abc123"
    dummy_oa = "sk-" + "proj-12345"
    assert detect_api_key_provider(dummy_gem) == "gemini"
    assert detect_api_key_provider(dummy_or) == "openrouter"
    assert detect_api_key_provider(dummy_oa) == "openai"
    assert detect_api_key_provider("") == "none"

    env_path = tmp_path / ".env"
    cfg_path = tmp_path / "config.yaml"
    assert needs_first_run_setup(env_path, cfg_path) is True

    summary = apply_wizard_settings(
        WizardSettings(
            ai_mode="gemini_live",
            api_key=dummy_gem,
            mic_device="Test Mic",
            persona="friday",
            mouse_override_abort=True,
            guide_mode=True,
        ),
        env_path=env_path,
        config_path=cfg_path,
    )
    assert summary["provider"] == "gemini" and summary["key_var"] == "GEMINI_API_KEY"
    assert needs_first_run_setup(env_path, cfg_path) is False
    assert f"GEMINI_API_KEY={dummy_gem}" in env_path.read_text(encoding="utf-8")
    cfg_text = cfg_path.read_text(encoding="utf-8")
    assert "persona: friday" in cfg_text and "guide_mode: true" in cfg_text

    app = QApplication.instance() or QApplication([])
    assert app is not None
    dlg = SetupWizardDialog(
        env_path=tmp_path / ".env2",
        config_path=tmp_path / "config2.yaml",
        devices_fn=lambda: [(0, "USB Mic")],
        mic_level_fn=lambda _dev: 0.42,
    )
    dlg._go_next()  # Step 2 (mic)
    dlg._run_mic_test()
    assert dlg._mic_bar.value() == 42
    dlg._go_next()  # Step 3 (persona & safety)
    assert dlg._next_btn.text() == "Finish"
    dlg._go_next()  # Finish & save
    assert dlg.saved_summary is not None and (tmp_path / "config2.yaml").exists()
