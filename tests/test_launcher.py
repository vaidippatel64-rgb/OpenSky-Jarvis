"""Tests for the native Jarvis.exe launcher, icon, and single-instance mutex."""

from __future__ import annotations

import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from PIL import Image

from jarvis.app import _acquire_single_instance_mutex, _release_single_instance_mutex


@pytest.mark.skipif(sys.platform != "win32", reason="Windows named mutex test")
def test_single_instance_mutex_prevents_duplicates() -> None:
    unique_name = f"Local\\JarvisTestMutex_{uuid.uuid4().hex}"
    h1 = _acquire_single_instance_mutex(unique_name)
    assert h1 is not None and h1 != 0
    try:
        h2 = _acquire_single_instance_mutex(unique_name)
        assert h2 is None
    finally:
        _release_single_instance_mutex(h1)

    h3 = _acquire_single_instance_mutex(unique_name)
    assert h3 is not None and h3 != 0
    _release_single_instance_mutex(h3)


def test_jarvis_icon_and_exe_launchers_valid() -> None:
    ico_path = Path("assets/jarvis.ico")
    if ico_path.exists():
        with Image.open(ico_path) as img:
            assert img.format == "ICO"

    repo_exe = Path("Jarvis.exe")
    if not repo_exe.exists():
        pytest.skip("Jarvis.exe not built in this checkout")

    repo_bytes = repo_exe.read_bytes()
    assert repo_bytes[:2] == b"MZ"

    proc_repo = subprocess.run([str(repo_exe), "--check"], capture_output=True, timeout=10)
    assert proc_repo.returncode == 0

    for candidate in (
        Path.home() / "OneDrive" / "Desktop" / "Jarvis.exe",
        Path.home() / "Desktop" / "Jarvis.exe",
    ):
        if candidate.exists():
            assert candidate.read_bytes() == repo_bytes
            proc_desk = subprocess.run([str(candidate), "--check"], capture_output=True, timeout=10)
            assert proc_desk.returncode == 0
            break
