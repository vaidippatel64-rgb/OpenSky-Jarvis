"""Windows Startup folder toggle for silent background auto-start (no admin needed)."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_LAUNCHER_NAME = "Jarvis.vbs"


def get_startup_dir(startup_dir: Path | None = None) -> Path:
    if startup_dir is not None:
        return Path(startup_dir)
    appdata = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def is_autostart_enabled(startup_dir: Path | None = None) -> bool:
    return (get_startup_dir(startup_dir) / _LAUNCHER_NAME).exists()


def set_autostart_enabled(
    enabled: bool,
    project_dir: Path | None = None,
    startup_dir: Path | None = None,
) -> bool:
    """Create or remove a silent VBScript launcher inside Windows Startup folder."""
    s_dir = get_startup_dir(startup_dir)
    target = s_dir / _LAUNCHER_NAME

    if not enabled:
        try:
            if target.exists():
                target.unlink()
            logger.info("Windows auto-start disabled (%s removed).", target)
            return False
        except OSError as exc:
            logger.warning("Could not remove auto-start script %s: %s", target, exc)
            return target.exists()

    proj = Path(project_dir) if project_dir is not None else Path.cwd()
    pythonw = proj / ".venv" / "Scripts" / "pythonw.exe"
    exe = str(pythonw if pythonw.exists() else Path(sys.executable))
    # Escape quotes cleanly for VBScript.
    proj_esc = str(proj).replace('"', '""')
    exe_esc = exe.replace('"', '""')
    vbs = (
        'WScript.Sleep 3000\n'
        'Set sh = CreateObject("WScript.Shell")\n'
        f'sh.CurrentDirectory = "{proj_esc}"\n'
        f'sh.Run """{exe_esc}"" -m jarvis", 0, False\n'
    )
    try:
        s_dir.mkdir(parents=True, exist_ok=True)
        target.write_text(vbs, encoding="utf-8")
        logger.info("Windows auto-start enabled (%s).", target)
        return True
    except OSError as exc:
        logger.warning("Could not enable auto-start (%s): %s", target, exc)
        return False
