"""Out-of-process client for the DPI-aware C# UI Automation helper (bin/UiaHelper.exe)."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_HELPER_PATH = Path(__file__).resolve().parents[3] / "bin" / "UiaHelper.exe"
_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


class OutOfProcessUIAClient:
    """Runs UiaHelper.exe with a strict timeout so hung apps can never freeze Jarvis."""

    def __init__(
        self,
        helper_path: Path | None = None,
        *,
        timeout_seconds: float = 1.2,
        run_fn: Callable[..., Any] | None = None,
    ) -> None:
        self._helper_path = Path(helper_path) if helper_path is not None else _DEFAULT_HELPER_PATH
        self._timeout_seconds = max(0.2, float(timeout_seconds))
        self._run_fn = run_fn

    @property
    def helper_path(self) -> Path:
        return self._helper_path

    def is_available(self) -> bool:
        if self._run_fn is not None:
            return True
        return sys.platform == "win32" and self._helper_path.exists()

    def parse_snapshot_json(self, raw_json: str) -> tuple[str, list[Any]]:
        from jarvis.vision.ui_tree import UIElementMatch

        if not raw_json or not raw_json.strip():
            return ("", [])
        data = json.loads(raw_json)
        if not isinstance(data, dict):
            return ("", [])
        window_id = str(data.get("window_id") or "").strip()
        default_title = str(data.get("window_title") or "").strip()
        raw_controls = data.get("controls")
        if not isinstance(raw_controls, list):
            return (window_id, [])
        matches: list[UIElementMatch] = []
        for item in raw_controls:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            try:
                x = int(item.get("x", 0))
                y = int(item.get("y", 0))
                w = int(item.get("width", 0))
                h = int(item.get("height", 0))
            except (TypeError, ValueError):
                continue
            if not (0 <= x <= 1000 and 0 <= y <= 1000 and w > 0 and h > 0):
                continue
            raw_state = item.get("state")
            state = bool(raw_state) if isinstance(raw_state, bool) else None
            matches.append(
                UIElementMatch(
                    name=name,
                    control_type=str(item.get("role") or "Custom"),
                    x=x,
                    y=y,
                    width=w,
                    height=h,
                    window_title=str(item.get("window_title") or default_title),
                    control_id=str(item.get("id") or ""),
                    state=state,
                )
            )
        return (window_id, matches)

    def snapshot(
        self,
        window: str = "",
        *,
        max_nodes: int = 512,
    ) -> tuple[str, list[Any]]:
        if not self.is_available():
            return ("", [])
        timeout_ms = max(150, min(4000, int(round(self._timeout_seconds * 900.0))))
        cmd = [
            str(self._helper_path),
            "--self-pid",
            str(os.getpid()),
            "--max-nodes",
            str(max(10, min(4000, int(max_nodes)))),
            "--timeout-ms",
            str(timeout_ms),
        ]
        if window and window.strip():
            cmd.extend(["--window", window.strip()])
        runner = self._run_fn or subprocess.run
        try:
            proc = runner(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self._timeout_seconds,
                creationflags=_CREATE_NO_WINDOW,
            )
            if getattr(proc, "returncode", 1) != 0:
                return ("", [])
            return self.parse_snapshot_json(str(getattr(proc, "stdout", "") or ""))
        except subprocess.TimeoutExpired:
            logger.debug("UiaHelper.exe timed out after %.2fs; skipping.", self._timeout_seconds)
            return ("", [])
        except Exception as exc:
            logger.debug("UiaHelper.exe invocation failed: %s", exc)
            return ("", [])
