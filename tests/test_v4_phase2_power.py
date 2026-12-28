"""Tests for v4.0 Phase 2: Quota-proof brain, OCR + SoM boost, clipboard history, organizer, dictation, and Python lab."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw

from jarvis.audio.stream_player import StreamingAudioPlayer
from jarvis.brain.router import HybridCommandRouter
from jarvis.commands.clipboard_files import ClipboardAndFilesPlugin
from jarvis.commands.dictation import DictationModePlugin, DictationState, format_dictated_text
from jarvis.commands.file_organizer import FileOrganizerPlugin
from jarvis.commands.ocr_tool import ScreenOCRPlugin
from jarvis.commands.python_lab import PythonLabPlugin, validate_sandbox_ast
from jarvis.commands.registry import create_default_registry
from jarvis.commands.ui_control import UIAutomationGuard
from jarvis.config import GeminiLiveConfig, JarvisConfig
from jarvis.controller import JarvisController
from jarvis.live.gemini_live import GeminiLiveSessionRunner, build_live_config
from jarvis.live.quota import GeminiKeyPool
from jarvis.services.clipboard_history import ClipboardHistoryService, is_secret_text
from jarvis.state_machine import AssistantStateMachine
from jarvis.vision.ocr import OCRResult, OCRWord, ScreenOCREngine, find_text_matches
from jarvis.vision.som import ScreenMark, merge_ocr_marks


def test_key_pool_rotation_and_cooldown() -> None:
    pool = GeminiKeyPool.from_env(
        {"GEMINI_API_KEY": "k1", "GEMINI_API_KEYS": "k1, k2; k3"}
    )
    assert pool.key_count == 3
    assert pool.active_key == "k1"

    pool.mark_rate_limited("k1", cooldown_seconds=60.0, now=100.0)
    assert pool.next_available_key(now=105.0) == "k2"
    pool.mark_rate_limited("k2", cooldown_seconds=60.0, now=105.0)
    assert pool.next_available_key(now=106.0) == "k3"
    pool.mark_rate_limited("k3", cooldown_seconds=60.0, now=106.0)
    assert pool.next_available_key(now=107.0) is None
    assert pool.seconds_until_ready(now=110.0) == 50.0
    assert pool.next_available_key(now=161.0) == "k1"


def test_gemini_runner_rotates_key_on_rate_limit_and_controller_recovers() -> None:
    pool = GeminiKeyPool(["key-a", "key-b"], default_cooldown_seconds=30.0)
    calls: list[int] = []

    class FakeRunner:
        def __init__(self) -> None:
            self.key_pool = pool

        def run_session(self, **_kw):
            calls.append(1)
            return "rate_limited" if len(calls) == 1 else "user_ended"

    class FakeMic:
        def set_gated(self, _g):
            pass

        def clear_queue(self):
            pass

        def get_preroll(self):
            return []

    class FakeTTS:
        def speak(self, *_a, **_kw):
            return True

    class FakeChimes:
        def play_cancel(self):
            pass

        def play_error(self):
            pass

    class FakePlayer:
        def set_muted(self, _m):
            pass

        def clear(self):
            pass

    sm = AssistantStateMachine()
    ctrl = JarvisController(
        config=JarvisConfig(),
        state_machine=sm,
        mic=FakeMic(),
        wakeword=None,
        recorder=None,
        transcriber=None,
        router=None,
        tts=FakeTTS(),
        chimes=FakeChimes(),
        live_runner=FakeRunner(),
        stream_player=FakePlayer(),
        active_mode="gemini_live",
    )
    gen = sm.on_wake()
    ctrl._handle_gemini_live_session(gen)
    assert ctrl.active_mode == "local"
    assert ctrl._quota_cooldown_until > time.monotonic()

    # Simulate cooldown expiry -> next wake recovers automatically.
    ctrl._quota_cooldown_until = time.monotonic() - 1.0
    gen2 = sm.on_wake()
    ctrl._run_wake_turn(gen2)
    assert ctrl.active_mode == "gemini_live"
    assert len(calls) == 2


def test_ocr_phrase_match_som_merge_and_plugin() -> None:
    words = [
        OCRWord("Open", 200, 300, 170, 285, 230, 315, line=0),
        OCRWord("Profile", 280, 300, 245, 285, 315, 315, line=0),
        OCRWord("Delete", 500, 300, 470, 285, 530, 315, line=1),
        OCRWord("Taskbar", 500, 975, 460, 960, 540, 990, line=2),
    ]
    sample = OCRResult(text="Open Profile\nDelete\nTaskbar", words=words, lines=["Open Profile", "Delete", "Taskbar"])

    matches = find_text_matches(sample, "open profile")
    assert matches and matches[0].text == "Open Profile"
    assert 170 <= matches[0].x <= 315

    # Merge into sparse UIA marks skips taskbar & overlaps.
    uia = [ScreenMark(1, "Open", "Button", 200, 300, 170, 285, 230, 315, "App")]
    merged = merge_ocr_marks(uia, words)
    names = [m.name for m in merged]
    assert "Profile" in names and "Delete" in names and "Taskbar" not in names
    assert [m.id for m in merged] == list(range(1, len(merged) + 1))

    guard = UIAutomationGuard(enabled=True)
    clicked: list[tuple[float, float]] = []
    engine = ScreenOCREngine(backend_fn=lambda _img: sample, grab_fn=lambda: Image.new("RGB", (100, 100)))
    plugin = ScreenOCRPlugin(engine, guard=guard, click_fn=lambda x, y, *_a: clicked.append((x, y)))

    assert plugin.execute({"action": "read_all"}).success is True
    assert plugin.execute({"action": "find_text", "query": "Profile"}).data["matches"][0]["text"] == "Profile"

    # Sensitive OCR target still requires confirmation!
    sens = plugin.execute({"action": "click_text", "query": "Delete"})
    assert not sens.success and sens.data["needs_confirmation"] is True

    ok = plugin.execute({"action": "click_text", "query": "Profile"})
    assert ok.success is True and clicked == [(280, 300)]

    guard.set_dry_run(True)
    clicked.clear()
    dry = plugin.execute({"action": "click_text", "query": "Profile"})
    assert dry.success is True and dry.data["dry_run"] is True and clicked == []


def test_clipboard_history_redaction_search_and_restore(tmp_path: Path) -> None:
    restored: list[str] = []
    hist = ClipboardHistoryService(
        tmp_path / "clip.json",
        seq_fn=lambda: 1,
        read_fn=lambda: "",
        write_fn=restored.append,
    )
    assert is_secret_text("AIzaSyDUMMYDUMMYDUMMYDUMMY12345") is True
    assert hist.record_text("AIzaSyDUMMYDUMMYDUMMYDUMMY12345") is False
    assert hist.record_text("Physics formula E=mc^2", source_window="PDF") is True
    assert hist.record_text("Physics formula E=mc^2", source_window="PDF") is False  # Dedup top
    assert hist.record_text("Meeting link meet.example/abc", source_window="Brave") is True

    plugin = ClipboardAndFilesPlugin(home_dir=tmp_path, clipboard_history=hist)
    assert plugin.execute({"action": "clipboard_history"}).data["count"] == 2
    assert plugin.execute({"action": "search_clipboard", "query": "Physics"}).data["count"] == 1
    r = plugin.execute({"action": "restore_clipboard", "query": "Physics"})
    assert r.success and restored == ["Physics formula E=mc^2"]
    assert plugin.execute({"action": "clear_clipboard_history"}).data["cleared"] == 2


def test_file_organizer_preview_confirm_collision_and_undo(tmp_path: Path) -> None:
    dl = tmp_path / "Downloads"
    dl.mkdir()
    (dl / "notes.pdf").write_text("pdf", encoding="utf-8")
    (dl / "photo.png").write_bytes(b"png")
    (dl / ".env").write_text("SECRET=1", encoding="utf-8")
    (dl / "existing_dir").mkdir()

    plugin = FileOrganizerPlugin(home_dir=tmp_path, undo_path=tmp_path / "undo.json")
    prev = plugin.execute({"action": "preview", "folder": "downloads"})
    assert prev.success and prev.data["count"] == 2
    assert prev.data["categories"] == {"PDFs": 1, "Images": 1}

    unconf = plugin.execute({"action": "organize", "folder": "downloads"})
    assert not unconf.success and unconf.data["needs_confirmation"] is True
    assert (dl / "notes.pdf").exists()

    done = plugin.execute({"action": "organize", "folder": "downloads", "confirmed": True})
    assert done.success and done.data["moved"] == 2
    assert (dl / "PDFs" / "notes.pdf").exists()
    assert (dl / "Images" / "photo.png").exists()
    assert (dl / ".env").exists()  # Secret untouched!
    assert (dl / "existing_dir").is_dir()

    undone = plugin.execute({"action": "undo"})
    assert undone.success and undone.data["restored"] == 2
    assert (dl / "notes.pdf").exists() and (dl / "photo.png").exists()


def test_dictation_formatting_and_router_bypass() -> None:
    assert format_dictated_text("hello comma world period new line second line question mark") == (
        "hello, world.\nsecond line?"
    )
    state = DictationState()
    typed: list[str] = []
    guard = UIAutomationGuard(enabled=True)
    reg = create_default_registry(JarvisConfig(), ui_guard=guard, dictation_state=state)
    plugin = DictationModePlugin(guard, state=state, type_fn=lambda t, _e: typed.append(t))
    assert plugin.execute({"action": "start"}).success and state.active

    class FailOllama:
        def decide(self, *_a, **_kw):
            raise AssertionError("Ollama must not be called during dictation!")

    router = HybridCommandRouter(
        reg,
        FailOllama(),  # type: ignore[arg-type]
        JarvisConfig(),
        dictation_state=state,
        dictation_type_fn=lambda t, _e: typed.append(t),
    )
    out = router.route("Hello comma Jarvis period")
    assert out.executed_command == "dictation_mode"
    assert typed == ["Hello, Jarvis. "]

    stop_out = router.route("stop dictation")
    assert stop_out.executed_command == "dictation_mode"
    assert state.active is False


def test_python_lab_ast_guard_and_matplotlib_chart(tmp_path: Path) -> None:
    assert validate_sandbox_ast("import os\nos.listdir('.')")[0] is False
    assert validate_sandbox_ast("open('x.txt', 'w')")[0] is False
    assert validate_sandbox_ast("x = ().__class__")[0] is False
    assert validate_sandbox_ast("print(2 + 2)")[0] is True

    plugin = PythonLabPlugin(output_dir=tmp_path / "charts", timeout_seconds=10.0)
    blocked = plugin.execute({"code": "import subprocess; subprocess.run(['cmd'])"})
    assert not blocked.success and blocked.data["blocked"] is True

    ok = plugin.execute(
        {
            "code": (
                "xs = [0, 1, 2, 3]\n"
                "ys = [0, 1, 4, 9]\n"
                "plt.plot(xs, ys)\n"
                "save_chart('square.png')\n"
                "print('sum=', sum(ys))\n"
            )
        }
    )
    assert ok.success is True
    assert "sum= 14" in ok.data["stdout"]
    assert len(ok.data["charts"]) == 1
    assert Path(ok.data["charts"][0]).exists()


def test_phase2_live_tool_count_47() -> None:
    cfg = JarvisConfig()
    cfg.gemini_live.slim_toolset = False
    reg = create_default_registry(cfg)
    live_cfg = build_live_config(cfg.gemini_live, reg)
    names = [d.name for d in live_cfg.tools[0].function_declarations]
    assert len(names) >= 47
    for expected in ("read_screen_text", "organize_files", "dictation_mode", "run_python_sandbox"):
        assert expected in names
