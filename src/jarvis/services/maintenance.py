"""Jarvis Doctor health diagnostics and secret-safe brain backup utility."""

from __future__ import annotations

import importlib.util
import os
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from jarvis.config import load_config

_EXCLUDED_PARTS = frozenset({"secrets", ".venv", "__pycache__", ".git", "timeline_thumbs", "backups"})


def _is_secret_file(path: Path) -> bool:
    name = path.name.lower()
    if name.startswith(".env") or name.endswith(".key") or name.endswith(".pem"):
        return True
    if name in ("google_credentials.json", "google_token.json"):
        return True
    if any(p.lower() in _EXCLUDED_PARTS for p in path.parts):
        return True
    return False


def run_doctor(base_dir: Path | None = None, config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Run non-invasive system, package, model, and config health checks (zero secrets logged)."""
    root = Path(base_dir) if base_dir else Path.cwd()
    cfg_file = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    cfg = load_config(cfg_file)

    checks: list[dict[str, Any]] = []

    def _add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    env_path = root / ".env"
    has_env_key = bool(os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GEMINI_API_KEYS", "").strip())
    _add("config_yaml", cfg_file.exists(), str(cfg_file.name))
    _add("env_file_present", env_path.exists() or has_env_key, "present" if env_path.exists() else ("env_var" if has_env_key else "missing"))
    _add("memory_dir", (root / cfg.memory.dir).exists(), str(cfg.memory.dir))

    for pkg in ("PySide6", "google.genai", "matplotlib", "pyaudiowpatch", "pypdf", "sherpa_onnx", "psutil"):
        _add(f"pkg_{pkg}", importlib.util.find_spec(pkg) is not None, "installed" if importlib.util.find_spec(pkg) else "missing")

    # Optional packages (warn softly rather than fail core readiness).
    for opt in ("cv2", "mediapipe"):
        present = importlib.util.find_spec(opt) is not None
        _add(f"opt_{opt}", present, "installed" if present else "not installed (Phase 5 optional)")

    try:
        resp = httpx.get(f"{cfg.ollama.base_url.rstrip('/')}/api/tags", timeout=1.5)
        models = [m.get("name", "") for m in resp.json().get("models", [])] if resp.status_code == 200 else []
        _add("ollama", resp.status_code == 200, f"models={models}" if models else f"HTTP {resp.status_code}")
    except Exception as exc:
        _add("ollama", False, f"offline ({type(exc).__name__})")

    _add("screen_memory_default_off", not cfg.screen_memory.enabled, f"enabled={cfg.screen_memory.enabled}")
    return {
        "ok": all(c["ok"] for c in checks if not c["name"].startswith("opt_") and c["name"] != "ollama"),
        "passed": sum(1 for c in checks if c["ok"]),
        "total": len(checks),
        "checks": checks,
    }


def backup_brain(
    memory_dir: Path | None = None,
    config_path: Path | None = None,
    backups_dir: Path | None = None,
) -> Path:
    """Create a timestamped .zip backup of memory/ and config.yaml, excluding all secrets."""
    mem = Path(memory_dir) if memory_dir else Path("memory")
    cfg = Path(config_path) if config_path else Path("config.yaml")
    out_dir = Path(backups_dir) if backups_dir else Path("backups")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_path = out_dir / f"jarvis_brain_{stamp}.zip"

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if cfg.exists() and not _is_secret_file(cfg):
            zf.write(cfg, arcname="config.yaml")
        if mem.exists():
            for path in sorted(mem.rglob("*")):
                if not path.is_file():
                    continue
                rel = path.relative_to(mem)
                if _is_secret_file(rel):
                    continue
                zf.write(path, arcname=f"memory/{rel.as_posix()}")
    return zip_path
