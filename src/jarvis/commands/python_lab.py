"""AST-guarded isolated Python calculation & matplotlib chart runner (Stark Lab)."""

from __future__ import annotations

import ast
import logging
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)

logger = logging.getLogger(__name__)

_BLOCKED_MODULES: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "http",
        "urllib",
        "httpx",
        "requests",
        "ctypes",
        "winreg",
        "pathlib",
        "importlib",
        "pickle",
        "multiprocessing",
        "threading",
        "signal",
        "tempfile",
    }
)
_BLOCKED_CALLS: frozenset[str] = frozenset(
    {"eval", "exec", "compile", "__import__", "open", "input", "breakpoint", "globals", "locals"}
)


def validate_sandbox_ast(code: str) -> tuple[bool, str]:
    """Validate user/AI Python code against blocked imports, calls, and dunder escapes."""
    src = (code or "").strip()
    if not src:
        return (False, "Code cannot be empty.")
    if len(src) > 8000:
        return (False, "Code exceeds the 8000-character sandbox limit.")
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return (False, f"Syntax error: {exc.msg} (line {exc.lineno}).")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _BLOCKED_MODULES:
                    return (False, f"Blocked import: '{root}' is not allowed in the sandbox.")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".", 1)[0]
            if mod in _BLOCKED_MODULES:
                return (False, f"Blocked import: '{mod}' is not allowed in the sandbox.")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _BLOCKED_CALLS:
                return (False, f"Blocked call: '{node.func.id}()' is not allowed in the sandbox.")
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("system", "popen", "remove", "unlink", "rmdir"):
                return (False, f"Blocked attribute call: '.{node.func.attr}()'.")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            return (False, f"Blocked dunder access: '{node.attr}'.")
    return (True, "")


def _default_open_chart(path: str) -> None:
    if hasattr(os, "startfile"):
        os.startfile(path)  # type: ignore[attr-defined]


class PythonLabPlugin(CommandPlugin):
    """Runs safe math/data scripts and saves matplotlib charts into memory/lab_outputs/."""

    def __init__(
        self,
        output_dir: Path | None = None,
        timeout_seconds: float = 10.0,
        open_fn: Callable[[str], None] = _default_open_chart,
    ) -> None:
        self._output_dir = Path(output_dir) if output_dir is not None else Path("memory/lab_outputs")
        self._timeout = max(1.0, float(timeout_seconds))
        self._open_fn = open_fn
        self._spec = CommandSpec(
            name="run_python_sandbox",
            description=(
                "Run a sandboxed Python calculation or generate a matplotlib chart safely "
                "(no filesystem/network/subprocess access). Use save_chart('name.png') to save plots "
                "inside memory/lab_outputs/."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "code": "Python snippet (math, numpy, matplotlib pre-available; call save_chart('chart.png') for charts).",
                "open_chart": "Boolean; open the first saved chart image automatically (default false).",
            },
            examples=["plot a sine wave with matplotlib"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return []

    def execute(self, args: dict[str, Any]) -> CommandResult:
        code = str(args.get("code") or "")
        ok, err = validate_sandbox_ast(code)
        if not ok:
            return CommandResult(
                success=False,
                spoken_response=f"Sandbox blocked that script, sir: {err}",
                data={"blocked": True, "error": err},
            )

        self._output_dir.mkdir(parents=True, exist_ok=True)
        out_dir_resolved = str(self._output_dir.resolve())
        before = {p.name for p in self._output_dir.glob("*") if p.is_file()}

        harness = (
            "import json, math, os\n"
            "import matplotlib\n"
            "matplotlib.use('Agg')\n"
            "import matplotlib.pyplot as plt\n"
            "try:\n"
            "    import numpy as np\n"
            "except Exception:\n"
            "    np = None\n"
            f"_OUT_DIR = {out_dir_resolved!r}\n"
            "_SAVED_CHARTS = []\n"
            "def save_chart(filename='chart.png'):\n"
            "    safe = os.path.basename(str(filename or 'chart.png'))\n"
            "    if not safe.lower().endswith(('.png', '.jpg', '.jpeg', '.svg')):\n"
            "        safe += '.png'\n"
            "    dest = os.path.join(_OUT_DIR, safe)\n"
            "    plt.savefig(dest, dpi=140, bbox_inches='tight')\n"
            "    plt.close('all')\n"
            "    _SAVED_CHARTS.append(dest)\n"
            "    return dest\n"
            + code
            + "\n"
            "if _SAVED_CHARTS:\n"
            "    print('__JARVIS_CHARTS__=' + json.dumps(_SAVED_CHARTS))\n"
        )

        fd, tmp_script = tempfile.mkstemp(prefix="jarvis_lab_", suffix=".py")
        os.close(fd)
        try:
            Path(tmp_script).write_text(harness, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-I", tmp_script],
                capture_output=True,
                text=True,
                timeout=self._timeout,
                cwd=out_dir_resolved,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return CommandResult(
                success=False,
                spoken_response=f"The script exceeded the {self._timeout:.0f}-second safety limit, sir.",
                data={"timeout": True},
            )
        except Exception as exc:
            logger.warning("Python sandbox execution failed: %s", exc)
            return CommandResult(
                success=False,
                spoken_response="I couldn't run that sandbox script, sir.",
            )
        finally:
            try:
                os.unlink(tmp_script)
            except OSError:
                pass

        stdout_lines: list[str] = []
        charts: list[str] = []
        import json

        for line in (proc.stdout or "").splitlines():
            if line.startswith("__JARVIS_CHARTS__="):
                try:
                    charts.extend(json.loads(line.split("=", 1)[1]))
                except Exception:
                    pass
            else:
                stdout_lines.append(line)

        if not charts:
            for p in sorted(self._output_dir.glob("*")):
                if p.is_file() and p.name not in before:
                    charts.append(str(p.resolve()))

        stdout = "\n".join(stdout_lines).strip()[:2000]
        stderr = (proc.stderr or "").strip()[:1000]
        if proc.returncode != 0:
            return CommandResult(
                success=False,
                spoken_response=f"That script hit an error, sir: {stderr.splitlines()[-1] if stderr else 'unknown error'}",
                data={"returncode": proc.returncode, "stdout": stdout, "stderr": stderr, "charts": charts},
            )

        if args.get("open_chart") is True and charts:
            try:
                self._open_fn(charts[0])
            except Exception as exc:
                logger.debug("Could not open chart %s: %s", charts[0], exc)

        spoken = stdout[:180] if stdout else (f"Done and saved {len(charts)} chart(s), sir." if charts else "Calculation complete, sir.")
        return CommandResult(
            success=True,
            spoken_response=spoken,
            data={"stdout": stdout, "stderr": stderr, "charts": charts},
        )
