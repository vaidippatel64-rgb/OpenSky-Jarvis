"""Phase 4 tests: On-screen drawing annotations + Second-Brain Vault (AGENTS.md & skills/)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from jarvis.commands.memory import RememberNotePlugin
from jarvis.commands.ui_control import HighlightScreenPlugin
from jarvis.live.gemini_live import build_system_instruction
from jarvis.memory.store import MemoryStore


def test_spotlight_overlay_annotations_and_arrows_render_cleanly() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QApplication
    from jarvis.ui.spotlight import SpotlightOverlay

    _app = QApplication.instance() or QApplication([])
    overlay = SpotlightOverlay(persona="jarvis")

    for shape, label in (("box", "Settings"), ("circle", "Track 25"), ("arrow", "Click here")):
        overlay.show_annotation_normalized(200, 200, 320, 280, shape=shape, label=label)
        assert overlay._shape == shape
        assert overlay._label == label
        pix = QPixmap(max(1, overlay.width()), max(1, overlay.height()))
        overlay.render(pix)

    overlay.show_arrow_normalized(100, 100, 420, 320, label="Look here")
    assert overlay._shape == "arrow"
    assert overlay._label == "Look here"
    pix = QPixmap(max(1, overlay.width()), max(1, overlay.height()))
    overlay.render(pix)
    overlay.stop()
    assert not overlay.isVisible()


def test_highlight_screen_supports_6_arg_and_legacy_4_arg_callbacks() -> None:
    seen_6: list[tuple] = []
    plugin_6 = HighlightScreenPlugin(
        on_highlight_visual=lambda l, t, r, b, sh="box", lbl="": seen_6.append((l, t, r, b, sh, lbl))
    )
    res_6 = plugin_6.execute({"x": 400, "y": 300, "shape": "circle", "label": "Track 25"})
    assert res_6.success is True
    assert res_6.data["shape"] == "circle"
    assert res_6.data["label"] == "Track 25"
    assert seen_6 and seen_6[-1][4:] == ("circle", "Track 25")

    seen_4: list[tuple] = []
    plugin_4 = HighlightScreenPlugin(
        on_highlight_visual=lambda l, t, r, b: seen_4.append((l, t, r, b))
    )
    res_4 = plugin_4.execute({"x": 500, "y": 500, "shape": "arrow", "label": "Here"})
    assert res_4.success is True
    assert len(seen_4) == 1


def test_second_brain_vault_agents_skills_raw_safety_and_ranked_search(tmp_path: Path) -> None:
    mem_dir = tmp_path / "memory"
    ext_vault = tmp_path / "obsidian_vault"
    ext_vault.mkdir()
    (ext_vault / "physics.md").write_text("# Physics\nBernoulli equation relates pressure and velocity.\n", encoding="utf-8")
    (ext_vault / "skills").mkdir()
    (ext_vault / "skills" / "exam_prep.md").write_text("# Exam Prep\nQuiz the user with 3 rapid questions.\n", encoding="utf-8")

    store = MemoryStore(mem_dir, vault_dir=ext_vault)
    store.ensure_initialized()
    assert store.skills_dir.is_dir()

    # AGENTS.md read
    (mem_dir / "AGENTS.md").write_text("Always prefer concise answers with examples.\n", encoding="utf-8")
    assert "concise answers" in store.read_agents_md()

    # Save & list drop-in skill via MemoryStore and RememberNotePlugin(kind='skill')
    plugin = RememberNotePlugin(store)
    r_skill = plugin.execute({"kind": "skill", "title": "Code Review", "content": "Check edge cases first."})
    assert r_skill.success is True
    assert r_skill.data["kind"] == "skill"
    names = [s["name"] for s in store.list_skills()]
    assert "code-review" in names
    assert "exam_prep" in names
    skills_ctx = store.read_skills_context()
    assert "code-review" in skills_ctx and "exam_prep" in skills_ctx

    # Path traversal blocked on save_skill
    with pytest.raises(ValueError):
        store.save_skill("../_raw/evil", "bad")

    # _raw/ remains searchable and strictly untouched
    raw_file = store.raw_dir / "syllabus.txt"
    raw_file.write_text("Circuit theory midterm covers Thevenin theorem.\n", encoding="utf-8")

    # Ranked multi-token search across local + _raw + external vault
    hits_raw = store.search_notes("Thevenin midterm")
    assert hits_raw and "_raw/syllabus.txt" in hits_raw[0]["path"]
    hits_vault = store.search_notes("Bernoulli velocity")
    assert hits_vault and hits_vault[0]["path"].startswith("vault:")

    # System instruction injects AGENTS.md & custom skills cleanly
    instr = build_system_instruction(
        store.read_profile(),
        agents_text=store.read_agents_md(),
        skills_text=skills_ctx,
    )
    assert "Second-Brain Agent Instructions (AGENTS.md):" in instr
    assert "Custom Drop-In Skills (memory/skills):" in instr
    assert "concise answers" in instr
    assert "code-review" in instr
