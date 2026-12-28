"""Tests for second-brain MemoryStore, memory plugins, and JPEG screen capture."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from jarvis.commands.memory import (
    ListMemoriesPlugin,
    RememberNotePlugin,
    SearchMemoryPlugin,
)
from jarvis.memory.store import MemoryStore
from jarvis.vision.screen import LookAtScreenPlugin, capture_screen_jpeg


def test_memory_store_init_save_list_search_and_guards(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory")
    store.ensure_initialized()

    assert store.profile_path.exists()
    assert store.notes_dir.is_dir()
    assert store.raw_dir.is_dir()
    assert "Jarvis Profile" in store.read_profile()

    # Save & append note
    note_path = store.save_note("Project Ideas", "Build a desktop voice assistant.")
    assert note_path.exists()
    assert store.notes_dir in note_path.parents
    store.save_note("Project Ideas", "Add screen sharing.")
    text = note_path.read_text(encoding="utf-8")
    assert "desktop voice assistant" in text
    assert "Add screen sharing" in text

    # Drop a read-only reference file in _raw/
    raw_file = store.raw_dir / "reference.md"
    raw_file.write_text("# Ref\nThe secret codename is ArcReactor.\n", encoding="utf-8")

    listed = store.list_notes()
    assert "PROFILE.md" in listed
    assert "notes/project-ideas.md" in listed
    assert "_raw/reference.md" in listed

    hits = store.search_notes("arcreactor")
    assert len(hits) == 1
    assert hits[0]["path"] == "_raw/reference.md"

    # Path traversal and _raw writes must be rejected
    with pytest.raises(ValueError):
        store.save_note("../_raw/hack", "bad")
    with pytest.raises(ValueError):
        store.save_note("a/b", "bad")
    with pytest.raises(ValueError):
        store.save_note("empty", "   ")


def test_memory_plugins(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory")
    remember = RememberNotePlugin(store)
    search = SearchMemoryPlugin(store)
    lister = ListMemoriesPlugin(store)

    res_save = remember.execute({"content": "Exam is on Tuesday"})
    assert res_save.success is True

    res_search = search.execute({"query": "Tuesday"})
    assert res_search.success is True
    assert "Tuesday" in res_search.spoken_response

    res_miss = search.execute({"query": "nonexistent_topic_xyz"})
    assert res_miss.success is True
    assert "didn't find" in res_miss.spoken_response.lower()

    res_list = lister.execute({})
    assert res_list.success is True
    assert "2 memory files" in res_list.spoken_response


def test_capture_screen_jpeg_resizes_wide_image() -> None:
    wide_img = Image.new("RGBA", (2560, 1440), color=(20, 120, 220, 255))
    jpeg_bytes = capture_screen_jpeg(
        max_width=1280, quality=75, grab_fn=lambda: wide_img
    )
    assert jpeg_bytes[:2] == b"\xff\xd8"  # JPEG magic header
    decoded = Image.open(io.BytesIO(jpeg_bytes))
    assert decoded.size == (1280, 720)
    assert decoded.mode == "RGB"

    look = LookAtScreenPlugin()
    assert look.execute({}).success is False
