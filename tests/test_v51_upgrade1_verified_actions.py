"""Upgrade 1 tests: OpenSky verified actions (scroll_moved, UIA re-check, Esc-only takeover)."""

from __future__ import annotations

from types import SimpleNamespace

from PIL import Image, ImageDraw

from jarvis.commands.ui_control import ClickMarkPlugin, ScrollScreenPlugin, UIAutomationGuard
from jarvis.config import SafetyConfig
from jarvis.services.takeover import VK_ESCAPE, HumanTakeoverMonitor
from jarvis.vision.outcome import scroll_moved, verify_mark_target
from jarvis.vision.som import MarkRegistry, ScreenMark
from jarvis.vision.ui_tree import UIElementMatch


def _make_striped_page(offset_y: int) -> Image.Image:
    img = Image.new("RGB", (400, 300), (20, 24, 30))
    draw = ImageDraw.Draw(img)
    for row in range(-40, 360, 28):
        y = row + offset_y
        draw.rectangle([40, y, 360, y + 10], fill=(180, 210, 240))
        if (row // 28) % 2 == 0:
            draw.rectangle([40, y + 13, 210, y + 18], fill=(95, 130, 165))
    return img


def test_scroll_moved_detects_real_motion_and_rejects_noise() -> None:
    before = _make_striped_page(0)
    scrolled_down = _make_striped_page(-18)
    assert scroll_moved(before, scrolled_down, x_norm=500, y_norm=500, direction="down") is True
    assert scroll_moved(before, before, x_norm=500, y_norm=500, direction="down") is False

    # Small localized clock/caret redraw must NOT count as a scroll.
    caret = before.copy()
    draw = ImageDraw.Draw(caret)
    draw.rectangle([198, 148, 202, 164], fill=(255, 255, 255))
    assert scroll_moved(before, caret, x_norm=500, y_norm=500, direction="down") is False


def test_scroll_screen_plugin_verification_flag_and_hint() -> None:
    guard = UIAutomationGuard(enabled=True)
    before = _make_striped_page(0)
    after_moved = _make_striped_page(-20)

    frames_ok = iter([before, after_moved])
    p_ok = ScrollScreenPlugin(
        guard,
        scroll_fn=lambda *_a: None,
        grab_fn=lambda: next(frames_ok),
        verify_scroll=True,
    )
    res_ok = p_ok.execute({"direction": "down", "amount": 4})
    assert res_ok.success is True
    assert res_ok.data["scroll_verified"] is True

    frames_same = iter([before, before])
    p_same = ScrollScreenPlugin(
        guard,
        scroll_fn=lambda *_a: None,
        grab_fn=lambda: next(frames_same),
        verify_scroll=True,
    )
    res_same = p_same.execute({"direction": "down", "amount": 4})
    assert res_same.success is True
    assert res_same.data["scroll_verified"] is False
    assert "didn't visibly move" in res_same.spoken_response
    assert "hint" in res_same.data


def test_verify_mark_target_and_click_mark_stale_guard() -> None:
    mark = ScreenMark(1, "Submit", "Button", 400, 300, 360, 280, 440, 320, "App")
    good_loc = SimpleNamespace(
        find_elements=lambda **_kw: [UIElementMatch("Submit", "Button", 405, 304, 80, 40, "App")]
    )
    assert verify_mark_target(good_loc, mark) == (True, "verified")

    moved_loc = SimpleNamespace(
        find_elements=lambda **_kw: [UIElementMatch("Submit", "Button", 400, 520, 80, 40, "App")]
    )
    ok, reason = verify_mark_target(moved_loc, mark)
    assert ok is False and "moved" in reason

    guard = UIAutomationGuard(enabled=True)
    marks = MarkRegistry()
    marks.update([mark])
    clicks: list[tuple[float, float]] = []
    plugin = ClickMarkPlugin(
        guard,
        marks,
        click_fn=lambda x, y, *_a: clicks.append((x, y)),
        locator=moved_loc,
    )
    res = plugin.execute({"mark_id": 1, "expected_name": "Submit"})
    assert res.success is False
    assert clicks == []


def test_takeover_esc_only_mode_ignores_mouse_bumps() -> None:
    assert SafetyConfig().mouse_override_abort is False
    guard = UIAutomationGuard(enabled=True)
    cursor = [(500, 500)]
    now = [10.0]
    esc = [False]
    mon = HumanTakeoverMonitor(
        guard,
        cursor_pos_fn=lambda: cursor[0],
        key_down_fn=lambda vk: esc[0] if vk == VK_ESCAPE else False,
        release_keys_fn=lambda: None,
        mouse_override_enabled=False,
        clock_fn=lambda: now[0],
    )
    with mon.activity_scope():
        cursor[0] = (120, 120)
        assert mon.poll_once() is None
        assert guard.aborted is False

        # Double-Esc still aborts instantly.
        esc[0] = True
        assert mon.poll_once() is None
        esc[0] = False
        now[0] += 0.1
        assert mon.poll_once() is None
        esc[0] = True
        now[0] += 0.1
        assert mon.poll_once() == "double_esc"
        assert guard.aborted is True
