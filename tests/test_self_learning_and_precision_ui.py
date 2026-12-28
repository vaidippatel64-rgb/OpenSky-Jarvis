"""Tests for v2.4 self-learning engine, precision UI locating, grid overlay, and UWP app close."""

from __future__ import annotations

import asyncio
import io
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import numpy as np
from PIL import Image

from jarvis.audio.stream_player import StreamingAudioPlayer
from jarvis.brain.ollama_client import OllamaClient
from jarvis.commands.apps import CloseAppPlugin
from jarvis.commands.learning import (
    ForgetLessonPlugin,
    LearnLessonPlugin,
    ListLearnedLessonsPlugin,
)
from jarvis.commands.registry import CommandRegistry
from jarvis.commands.ui_control import (
    ClickMarkPlugin,
    ClickScreenPlugin,
    ClickUIElementPlugin,
    FindUIElementPlugin,
    UIAutomationGuard,
)
from jarvis.config import GeminiLiveConfig, OllamaConfig
from jarvis.live.gemini_live import (
    GeminiLiveSessionRunner,
    execute_live_tool_call,
)
from jarvis.memory.learner import LearningStore
from jarvis.vision.screen import LookAtScreenPlugin, annotate_screen_grid, capture_screen_jpeg
from jarvis.vision.som import MarkRegistry, ScreenMark, dedupe_and_number_marks
from jarvis.vision.ui_tree import UIElementMatch, rank_ui_elements


def test_learning_store_crud_dedup_filter_forget_and_markdown(tmp_path: Path) -> None:
    root = tmp_path / "memory"
    raw_dir = root / "_raw"
    raw_dir.mkdir(parents=True)
    raw_file = raw_dir / "keep.md"
    raw_file.write_text("Untouched reference", encoding="utf-8")

    store = LearningStore(root)
    store.ensure_initialized()
    assert store.list_lessons() == []
    assert store.format_for_prompt() == ""

    # Create first lesson
    l1, created1 = store.learn(
        title="Default browser is Brave",
        instruction="Use Brave, not Chrome.",
        category="rule",
        app="general",
        trigger="opening browser",
        mistake="opening Chrome",
    )
    assert created1 is True
    assert l1.id == "L001"
    assert l1.reinforcements == 1
    assert store.json_path.exists()
    assert store.markdown_path.exists()
    md = store.markdown_path.read_text(encoding="utf-8")
    assert "L001 — Default browser is Brave" in md
    assert "Use Brave, not Chrome." in md

    # Deduplicate / reinforce matching lesson in same app
    l1_upd, created_upd = store.learn(
        title="Default browser is Brave!",
        instruction="Always open Brave browser instead of Chrome.",
        category="correction",
        app="general",
    )
    assert created_upd is False
    assert l1_upd.id == "L001"
    assert l1_upd.reinforcements == 2
    assert l1_upd.category == "correction"
    assert "Always open Brave" in l1_upd.instruction

    # Create second lesson for WhatsApp
    l2, created2 = store.learn(
        title="Open WhatsApp group accurately",
        instruction="Use find_ui_element or Ctrl+F search first.",
        category="workflow",
        app="whatsapp",
    )
    assert created2 is True
    assert l2.id == "L002"

    # Filtering
    wa_only = store.list_lessons(app="whatsapp")
    assert [x.id for x in wa_only] == ["L002"]
    q_only = store.list_lessons(query="brave")
    assert [x.id for x in q_only] == ["L001"]

    # Prompt formatting
    prompt_txt = store.format_for_prompt()
    assert "L001" in prompt_txt
    assert "L002" in prompt_txt
    assert "app:whatsapp" in prompt_txt

    # Forget by ID and by keyword
    removed_id = store.forget("L002")
    assert removed_id is not None and removed_id.id == "L002"
    assert store.forget("L999") is None

    removed_kw = store.forget("brave")
    assert removed_kw is not None and removed_kw.id == "L001"
    assert store.list_lessons() == []

    # _raw/ file untouched
    assert raw_file.read_text(encoding="utf-8") == "Untouched reference"


def test_learning_plugins_and_direct_regex_matching(tmp_path: Path) -> None:
    store = LearningStore(tmp_path / "memory")
    learn_p = LearnLessonPlugin(store)
    list_p = ListLearnedLessonsPlugin(store)
    forget_p = ForgetLessonPlugin(store)

    reg = CommandRegistry()
    for p in (learn_p, list_p, forget_p):
        reg.register(p)

    hit_learn = reg.match_direct("learn that my favorite browser is Brave")
    assert hit_learn is not None
    assert hit_learn[0].spec.name == "learn_lesson"
    res = hit_learn[0].execute(hit_learn[1])
    assert res.success is True
    assert res.data["created"] is True

    hit_list = reg.match_direct("what have you learned")
    assert hit_list is not None
    assert hit_list[0].spec.name == "list_learned_lessons"
    res_list = hit_list[0].execute(hit_list[1])
    assert res_list.success is True
    assert res_list.data["count"] == 1

    hit_about = reg.match_direct("what did i teach you about Brave")
    assert hit_about is not None
    assert hit_about[0].execute(hit_about[1]).data["count"] == 1

    hit_forget = reg.match_direct("forget rule about Brave")
    assert hit_forget is not None
    assert hit_forget[0].spec.name == "forget_lesson"
    res_forget = hit_forget[0].execute(hit_forget[1])
    assert res_forget.success is True
    assert list_p.execute({}).data["count"] == 0


def test_gemini_live_mid_session_context_update_on_learn_lesson(tmp_path: Path) -> None:
    store = LearningStore(tmp_path / "memory")
    reg = CommandRegistry()
    reg.register(LearnLessonPlugin(store))
    reg.register(ForgetLessonPlugin(store))

    context_updates: list[str] = []
    tool_responses: list = []

    class FakeSession:
        def __init__(self) -> None:
            self._sent = False

        async def send_realtime_input(self, **_kw) -> None:
            pass

        async def send_tool_response(self, function_responses) -> None:
            tool_responses.extend(function_responses)

        async def send_context_update(self, *, system_instruction=None, tools=None) -> None:
            if system_instruction is not None and getattr(system_instruction, "parts", None):
                context_updates.append(system_instruction.parts[0].text)

        async def receive(self):
            if not self._sent:
                self._sent = True
                yield SimpleNamespace(
                    go_away=None,
                    server_content=None,
                    tool_call=SimpleNamespace(
                        function_calls=[
                            SimpleNamespace(
                                id="learn-1",
                                name="learn_lesson",
                                args={
                                    "title": "Use Ctrl+F in WhatsApp",
                                    "instruction": "Press Ctrl+F to search chats before clicking.",
                                    "category": "workflow",
                                    "app": "whatsapp",
                                },
                            )
                        ]
                    ),
                )
                yield SimpleNamespace(
                    go_away=SimpleNamespace(time_left="2s"),
                    tool_call=None,
                    server_content=None,
                )
            else:
                await asyncio.sleep(0.05)

    class FakeCM:
        async def __aenter__(self):
            return FakeSession()

        async def __aexit__(self, *_a):
            return False

    class FakeMic:
        def set_gated(self, _g: bool) -> None:
            pass

        def get_preroll(self):
            return []

        def read_frame(self, timeout: float = 0.05):
            time.sleep(min(timeout, 0.01))
            return None

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(live=SimpleNamespace(connect=lambda **_kw: FakeCM()))
    )
    player = StreamingAudioPlayer(sample_rate=24000, output_writer=lambda _c, _sr: None)
    runner = GeminiLiveSessionRunner(
        config=GeminiLiveConfig(model="gemini-4-live"),
        registry=reg,
        api_key="test-key",
        learning_store=store,
        client_override=fake_client,
    )
    reason = runner.run_session(threading.Event(), FakeMic(), player)
    player.stop()

    assert reason == "go_away"
    assert len(tool_responses) == 1
    assert tool_responses[0].response["ok"] is True
    assert len(context_updates) == 1
    assert "Use Ctrl+F in WhatsApp" in context_updates[0]
    assert "Press Ctrl+F to search chats before clicking." in context_updates[0]


def test_ollama_client_injects_learned_rules() -> None:
    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps({"action": "reply", "args": {}, "reply": "Understood, sir."})
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ollama = OllamaClient(
        OllamaConfig(),
        http_client=client,
        learned_context_fn=lambda: "- [L001 | rule | app:general] Default browser is Brave",
    )
    decision = ollama.decide("open my browser", tools=[])
    assert decision.reply == "Understood, sir."
    sys_msg = captured_payloads[0]["messages"][0]["content"]
    assert "Learned Rules & Workflows:" in sys_msg
    assert "Default browser is Brave" in sys_msg


def test_screen_grid_overlay_and_last_click_crosshair() -> None:
    plain = Image.new("RGB", (640, 360), color=(20, 30, 40))

    # Default capture_screen_jpeg keeps pixels clean (no overlay)
    clean_bytes = capture_screen_jpeg(max_width=640, quality=90, grab_fn=lambda: plain)
    clean_img = Image.open(io.BytesIO(clean_bytes))
    assert clean_img.size == (640, 360)

    # Grid + last_click produces valid annotated JPEG with distinct pixel differences
    ann_bytes = capture_screen_jpeg(
        max_width=640,
        quality=90,
        grab_fn=lambda: plain,
        grid_overlay=True,
        last_click=(130, 640),
    )
    assert ann_bytes[:2] == b"\xff\xd8"
    ann_img = Image.open(io.BytesIO(ann_bytes))
    assert ann_img.size == (640, 360)

    diff = np.abs(np.asarray(ann_img, dtype=np.int16) - np.asarray(clean_img, dtype=np.int16))
    assert int(diff.sum()) > 10000

    # Check direct annotate helper marks target area strongly near (130, 640) norm
    direct = annotate_screen_grid(plain, show_grid=False, last_click=(500, 500))
    px = int(500 * 640 / 1000)
    py = int(500 * 360 / 1000)
    r, g, b = direct.getpixel((px, py))
    assert r > 200 and g < 100


def test_rank_ui_elements_and_find_click_plugins_and_post_click_marker() -> None:
    elems = [
        UIElementMatch("Sam Taylor, 9:58 AM", "ListItem", 140, 670, 220, 60, "WhatsApp"),
        UIElementMatch("Friend Circle, 10:15 AM, 2 unread", "ListItem", 140, 260, 220, 60, "WhatsApp"),
        UIElementMatch("Friend Circle, 10:15 AM, 2 unread", "ListItem", 144, 263, 210, 55, "WhatsApp"),
        UIElementMatch("Friend Circle Container", "Pane", 140, 260, 800, 700, "WhatsApp"),
        UIElementMatch("Delete for everyone", "MenuItem", 540, 600, 180, 35, "WhatsApp"),
    ]
    ranked = rank_ui_elements(elems, query="Friend Circle")
    assert ranked[0].name.startswith("Friend Circle, 10:15 AM")
    # Prefers tighter inner bounding box (210x55 at 144,263) and collapses duplicate.
    assert ranked[0].x == 144
    assert ranked[0].y == 263
    same_name = [m for m in ranked if m.name == "Friend Circle, 10:15 AM, 2 unread"]
    assert len(same_name) == 1

    fake_locator = MagicMock()
    fake_locator.find_elements.side_effect = lambda query="", **_kw: rank_ui_elements(elems, query=query)

    guard = UIAutomationGuard(enabled=True)
    clicks: list[tuple] = []
    ripples: list[tuple] = []

    find_p = FindUIElementPlugin(fake_locator)
    click_ui_p = ClickUIElementPlugin(
        guard,
        fake_locator,
        click_fn=lambda x, y, btn, dbl: clicks.append((x, y, btn, dbl)),
        on_click_visual=lambda x, y: ripples.append((x, y)),
    )

    f_res = find_p.execute({"query": "Friend Circle", "window": "WhatsApp"})
    assert f_res.success is True
    assert f_res.data["matches"][0]["y"] == 263

    c_res = click_ui_p.execute({"name": "Friend Circle", "window": "WhatsApp"})
    assert c_res.success is True
    assert clicks == [(144, 263, "left", False)]
    assert ripples == [(144, 263)]

    # Sensitive target discovered by UIA MUST request confirmation
    ask_del = click_ui_p.execute({"name": "Delete for everyone", "window": "WhatsApp"})
    assert ask_del.success is False
    assert ask_del.data["needs_confirmation"] is True
    assert len(clicks) == 1

    # Confirmed executes
    ok_del = click_ui_p.execute(
        {"name": "Delete for everyone", "window": "WhatsApp", "confirmed": True}
    )
    assert ok_del.success is True
    assert len(clicks) == 2

    # Kill switch blocks click_ui_element
    guard.set_enabled(False)
    blocked = click_ui_p.execute({"name": "Friend Circle"})
    assert blocked.success is False
    assert len(clicks) == 2

    # execute_live_tool_call forwards last_click=(x, y) to send_screen_fn
    guard.set_enabled(True)
    reg = CommandRegistry()
    reg.register(ClickScreenPlugin(guard, click_fn=lambda *_a: None))
    reg.register(click_ui_p)
    seen_markers: list = []

    async def send_with_marker(*, last_click=None) -> bool:
        seen_markers.append(last_click)
        return True

    live_res = asyncio.run(
        execute_live_tool_call(
            reg,
            "click_ui_element",
            {"name": "Friend Circle", "window": "WhatsApp"},
            send_screen_fn=send_with_marker,
            post_action_delay=0.0,
        )
    )
    assert live_res["ok"] is True
    assert live_res["updated_screen_attached"] is True
    assert live_res["click_marker"] == [144, 263]
    assert seen_markers == [(144.0, 263.0)]


def test_close_app_supports_whatsapp_and_protects_explorer() -> None:
    wa_proc = MagicMock()
    wa_proc.info = {"name": "WhatsApp.Root.exe"}
    exp_proc = MagicMock()
    exp_proc.info = {"name": "explorer.exe"}

    closer = CloseAppPlugin(
        {"whatsapp": "whatsapp:", "explorer": "explorer.exe"},
        require_confirm=True,
        process_iter_fn=lambda _attrs: [wa_proc, exp_proc],
    )
    res_wa = closer.execute({"app": "whatsapp"})
    assert res_wa.success is True
    assert res_wa.data["exe"] == "whatsapp.root.exe"
    wa_proc.terminate.assert_called_once()
    exp_proc.terminate.assert_not_called()

    # Protected process still refused
    res_exp = closer.execute({"app": "explorer"})
    assert res_exp.success is False
    assert "protected" in res_exp.spoken_response.lower()


def test_set_of_mark_dedupe_overlay_click_mark_and_legend() -> None:
    raw = [
        ScreenMark(0, "Huge Container", "Pane", 500, 500, 0, 0, 900, 900, "WhatsApp"),
        ScreenMark(0, "Taskbar Icon", "Button", 480, 972, 460, 950, 500, 995, "WhatsApp"),
        ScreenMark(0, "Bottom Row Wrapper", "Pane", 180, 420, 40, 380, 320, 460, "WhatsApp"),
        ScreenMark(0, "MomChat", "ListItem", 182, 422, 60, 395, 300, 448, "WhatsApp"),
        ScreenMark(0, "Search", "Edit", 180, 140, 60, 120, 300, 160, "WhatsApp"),
        ScreenMark(0, "Delete for everyone", "MenuItem", 540, 600, 450, 580, 630, 620, "WhatsApp"),
    ]
    numbered = dedupe_and_number_marks(raw, max_marks=50)
    # Huge container & taskbar icon dropped; wrapper collapsed in favor of tighter ListItem; sorted top-to-bottom.
    assert [m.id for m in numbered] == [1, 2, 3]
    assert numbered[0].name == "Search"
    assert numbered[1].name == "MomChat"
    assert numbered[2].name == "Delete for everyone"

    registry = MarkRegistry()
    registry.update(numbered)
    assert registry.get(2).name == "MomChat"
    legend = registry.compact_legend()
    assert legend[1]["id"] == 2 and legend[1]["name"] == "MomChat"

    # Annotated image with 4-edge grid, red taskbar danger strip, SoM badges, and click crosshair.
    plain = Image.new("RGB", (640, 360), color=(25, 30, 38))
    clean_bytes = capture_screen_jpeg(max_width=640, quality=90, grab_fn=lambda: plain)
    som_bytes = capture_screen_jpeg(
        max_width=640,
        quality=90,
        grab_fn=lambda: plain,
        grid_overlay=True,
        marks=numbered,
        last_click=(182, 422),
    )
    assert som_bytes[:2] == b"\xff\xd8"
    diff = np.abs(
        np.asarray(Image.open(io.BytesIO(som_bytes)), dtype=np.int16)
        - np.asarray(Image.open(io.BytesIO(clean_bytes)), dtype=np.int16)
    )
    assert int(diff.sum()) > 20000

    # ClickMarkPlugin accuracy, sensitive guard, kill-switch, and stale ID error.
    guard = UIAutomationGuard(enabled=True)
    clicks: list[tuple] = []
    ripples: list[tuple] = []
    cm = ClickMarkPlugin(
        guard,
        registry,
        click_fn=lambda x, y, btn, dbl: clicks.append((x, y, btn, dbl)),
        on_click_visual=lambda x, y: ripples.append((x, y)),
    )
    ok = cm.execute({"mark_id": 2})
    assert ok.success is True
    assert clicks == [(182, 422, "left", False)]
    assert ripples == [(182, 422)]

    miss = cm.execute({"mark_id": 99})
    assert miss.success is False
    assert "look_at_screen" in miss.data["hint"]

    ask_del = cm.execute({"mark_id": 3})
    assert ask_del.success is False
    assert ask_del.data["needs_confirmation"] is True
    assert len(clicks) == 1

    ok_del = cm.execute({"mark_id": 3, "confirmed": True})
    assert ok_del.success is True
    assert len(clicks) == 2

    guard.set_enabled(False)
    assert cm.execute({"mark_id": 1}).success is False

    # execute_live_tool_call attaches marks legend on look_at_screen and click_mark post-action screenshot.
    guard.set_enabled(True)
    reg = CommandRegistry()
    reg.register(LookAtScreenPlugin())
    reg.register(cm)

    async def fake_send(*, last_click=None) -> bool:
        return True

    look_res = asyncio.run(
        execute_live_tool_call(
            reg,
            "look_at_screen",
            {},
            send_screen_fn=fake_send,
            get_marks_legend_fn=registry.compact_legend,
        )
    )
    assert look_res["ok"] is True
    assert len(look_res["marks"]) == 3

    click_res = asyncio.run(
        execute_live_tool_call(
            reg,
            "click_mark",
            {"mark_id": 2},
            send_screen_fn=fake_send,
            get_marks_legend_fn=registry.compact_legend,
            post_action_delay=0.0,
        )
    )
    assert click_res["ok"] is True
    assert click_res["click_marker"] == [182, 422]
    assert len(click_res["marks"]) == 3
