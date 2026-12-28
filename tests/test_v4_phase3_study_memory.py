"""Tests for v4.0 Phase 3: Missions, Study/Error Doctor, Habits, Lecture Notes, and Screen Memory."""

from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from PIL import Image

from jarvis.commands.base import CommandPlugin, CommandResult, CommandSpec, RiskLevel
from jarvis.commands.habits import HabitTrackerPlugin
from jarvis.commands.lectures import LectureNotesPlugin
from jarvis.commands.missions import MissionControlPlugin
from jarvis.commands.registry import CommandRegistry, create_default_registry
from jarvis.commands.screen_memory import ScreenMemoryPlugin
from jarvis.commands.study_doctor import StudyAndErrorDoctorPlugin, diagnose_error_text
from jarvis.config import JarvisConfig
from jarvis.live.gemini_live import build_live_config
from jarvis.memory.habits import HabitStore
from jarvis.services.lecture_recorder import LectureRecorder
from jarvis.services.missions import MissionRunner, MissionStore
from jarvis.services.screen_memory import ScreenMemoryService, is_private_window_title
from jarvis.vision.ocr import OCRResult, ScreenOCREngine


def test_mission_runner_pauses_for_confirm_and_blocks_disabled(tmp_path: Path) -> None:
    calls: list[str] = []

    class SafeStep(CommandPlugin):
        @property
        def spec(self):
            return CommandSpec(name="safe_step", description="safe", risk=RiskLevel.SAFE)

        @property
        def patterns(self):
            return []

        def execute(self, args):
            calls.append(f"safe:{args.get('v')}")
            return CommandResult(success=True, spoken_response="ok")

    class ConfirmStep(CommandPlugin):
        @property
        def spec(self):
            return CommandSpec(name="confirm_step", description="confirm", risk=RiskLevel.CONFIRM)

        @property
        def patterns(self):
            return []

        def confirm_prompt(self, _args):
            return "Confirm this step?"

        def execute(self, _args):
            calls.append("confirmed")
            return CommandResult(success=True, spoken_response="done")

    class DisabledStep(CommandPlugin):
        @property
        def spec(self):
            return CommandSpec(name="disabled_step", description="disabled", risk=RiskLevel.DISABLED)

        @property
        def patterns(self):
            return []

        def execute(self, _args):
            calls.append("NEVER")
            return CommandResult(success=True, spoken_response="bad")

    reg = CommandRegistry()
    reg.register(SafeStep())
    reg.register(ConfirmStep())
    reg.register(DisabledStep())

    store = MissionStore(tmp_path)
    runner = MissionRunner(store, lambda: reg)
    plugin = MissionControlPlugin(store, runner)

    steps = [
        {"tool": "safe_step", "args": {"v": 1}},
        {"tool": "confirm_step", "args": {}},
        {"tool": "safe_step", "args": {"v": 2}},
    ]
    r1 = plugin.execute({"action": "start_mission", "goal": "Prep", "steps_json": json.dumps(steps)})
    assert r1.success is False and r1.data["needs_confirmation"] is True
    assert calls == ["safe:1"]

    r2 = plugin.execute({"action": "resume", "mission_id": r1.data["id"], "confirmed": True})
    assert r2.success is True and r2.data["status"] == "completed"
    assert calls == ["safe:1", "confirmed", "safe:2"]

    bad = plugin.execute(
        {"action": "start_mission", "goal": "Bad", "steps_json": json.dumps([{"tool": "disabled_step", "args": {}}])}
    )
    assert bad.success is False and bad.data["status"] == "failed"
    assert "NEVER" not in calls


def test_study_tutor_and_error_doctor(tmp_path: Path) -> None:
    tb = 'File "app.py", line 14\nModuleNotFoundError: No module named \'requests\''
    diag = diagnose_error_text(tb)
    assert diag["error_type"] == "ModuleNotFoundError"
    assert diag["location"] == "app.py:14"
    assert "pip install requests" in diag["fix"]

    copied: list[str] = []
    ocr = ScreenOCREngine(backend_fn=lambda _i: OCRResult(text="def f(x):\n    return x * 2"))
    plugin = StudyAndErrorDoctorPlugin(
        ocr,
        flashcards_path=tmp_path / "cards.json",
        read_clip_fn=lambda: tb,
        write_clip_fn=copied.append,
    )

    exp = plugin.execute({"action": "explain_screen", "question": "What does f(x) do?", "answer": "Doubles x"})
    assert exp.success and exp.data["content_type"] == "code"

    quiz = plugin.execute({"action": "quiz_me"})
    assert quiz.success and quiz.data["answer"] == "Doubles x"

    err_res = plugin.execute({"action": "diagnose_error", "copy_fix": True})
    assert err_res.success and copied == ["pip install requests"]


def test_habits_streaks_and_daily_wrapup(tmp_path: Path) -> None:
    store = HabitStore(tmp_path)
    d1 = date(2026, 12, 18)
    d2 = d1 + timedelta(days=1)
    d3 = d2 + timedelta(days=1)

    store.check_in("Study Physics", today=d1)
    store.check_in("Study Physics", today=d2)
    store.check_in("Study Physics", today=d2)  # Idempotent same-day check-in.
    rec = store.check_in("Study Physics", today=d3)
    assert rec.streak == 3 and rec.best_streak == 3

    wrap_path, info = store.write_daily_wrapup(notes="Solved 20 problems.", today=d3)
    assert wrap_path.exists()
    assert "Study Physics" in info["completed"]
    assert (tmp_path / "HABITS.md").exists()

    plugin = HabitTrackerPlugin(store)
    assert plugin.execute({"action": "add_habit", "name": "Workout"}).success is True
    assert plugin.execute({"action": "delete_habit", "name": "Workout"}).success is True


def test_lecture_recorder_markdown_output(tmp_path: Path) -> None:
    rec = LectureRecorder(
        tmp_path / "lectures",
        transcribe_fn=lambda _arr: "Today we cover Newton's second law.",
    )
    rec._recording = True
    rec._title = "Physics Lecture 1"
    rec._started_at = "2026-12-20T10:00:00"
    chunk = np.ones(1600, dtype=np.int16) * 500
    assert "Newton" in rec.append_audio_chunk(chunk, sample_rate=16000)

    plugin = LectureNotesPlugin(rec)
    stopped = plugin.execute({"action": "stop"})
    assert stopped.success is True
    assert Path(stopped.data["path"]).exists()
    assert plugin.execute({"action": "list"}).data["notes"]
    read_res = plugin.execute({"action": "read", "title": "physics"})
    assert read_res.success and "Newton's second law" in read_res.data["content"]


def test_screen_memory_fts_privacy_prune_and_wipe(tmp_path: Path) -> None:
    svc = ScreenMemoryService(tmp_path, enabled=False, retention_days=7, save_thumbnails=True)
    assert svc.enabled is False
    assert is_private_window_title("1Password Vault") is True

    # Blocked private window must NOT be stored.
    assert svc.capture_once(
        image=Image.new("RGB", (200, 120), (10, 10, 10)),
        window_title="Bank Login - Incognito",
        ocr_text="secret balance",
        force=True,
    ) is None

    now = time.time()
    old_id = svc.capture_once(
        image=Image.new("RGB", (200, 120), (20, 40, 60)),
        window_title="Brave - Old Tab",
        ocr_text="ancient thermodynamics pdf",
        ts_epoch=now - 10 * 86400,
        force=True,
    )
    new_id = svc.capture_once(
        image=Image.new("RGB", (200, 120), (200, 180, 120)),
        window_title="VS Code - jarvis",
        ocr_text="invoice calculation chart",
        ts_epoch=now,
        force=True,
    )
    assert old_id is not None and new_id is not None

    hits = svc.search("invoice")
    assert len(hits) == 1 and "VS Code" in hits[0]["window_title"]

    pruned = svc.prune(now_epoch=now)
    assert pruned == 1
    assert svc.search("thermodynamics") == []

    plugin = ScreenMemoryPlugin(svc)
    unconf = plugin.execute({"action": "wipe_all"})
    assert not unconf.success and unconf.data["needs_confirmation"] is True
    wiped = plugin.execute({"action": "wipe_all", "confirmed": True})
    assert wiped.success and wiped.data["removed"] == 1


def test_phase3_live_tool_count_52() -> None:
    cfg = JarvisConfig()
    cfg.gemini_live.slim_toolset = False
    reg = create_default_registry(cfg)
    live_cfg = build_live_config(cfg.gemini_live, reg)
    names = [d.name for d in live_cfg.tools[0].function_declarations]
    assert len(names) >= 52
    for expected in ("mission_control", "study_assistant", "habit_tracker", "lecture_notes", "screen_memory"):
        assert expected in names
