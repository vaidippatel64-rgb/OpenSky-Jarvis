"""Idempotent one-time setup script for Jarvis offline models."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import httpx

KOKORO_RELEASE_BASE = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"
)
KOKORO_FILES = (
    "kokoro-v1.0.int8.onnx",
    "voices-v1.0.bin",
)
VOICE_ID_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/wespeaker_en_voxceleb_CAM%2B%2B_LM.onnx"
)
OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"


def _download_atomic(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"  [ok] Already exists: {dest} ({size_mb:.1f} MB)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  [dl] Downloading {dest.name} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Jarvis-Setup/0.1"})
    downloaded = 0
    last_pct = -10
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = int(downloaded * 100 / total)
                if pct >= last_pct + 20:
                    last_pct = pct
                    print(f"       {pct}% ({downloaded / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB)")
    os.replace(tmp, dest)
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"  [ok] Saved: {dest} ({size_mb:.1f} MB)")


def setup_openwakeword() -> None:
    print("\n1) Setting up openWakeWord ONNX models (hey_jarvis_v0.1)...")
    import openwakeword.utils

    openwakeword.utils.download_models(model_names=["hey_jarvis"])
    print("  [ok] openWakeWord models ready.")


def setup_kokoro(models_dir: Path) -> None:
    print("\n2) Setting up Kokoro ONNX British voice (bm_george)...")
    for filename in KOKORO_FILES:
        _download_atomic(f"{KOKORO_RELEASE_BASE}/{filename}", models_dir / filename)


def setup_voice_id(model_path: Path) -> None:
    print("\n5) Setting up local Voice ID speaker model (WeSpeaker CAM++ LM)...")
    _download_atomic(VOICE_ID_URL, model_path)


def setup_whisper(model_name: str = "base.en") -> None:
    print(f"\n3) Pre-warming faster-whisper ({model_name}, int8 CPU)...")
    from faster_whisper import WhisperModel

    WhisperModel(model_name, device="cpu", compute_type="int8")
    print(f"  [ok] faster-whisper '{model_name}' cached and ready.")


def check_ollama(model_name: str, pull_if_missing: bool) -> None:
    print(f"\n4) Checking local Ollama ({OLLAMA_URL}, model={model_name})...")
    try:
        resp = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=3.0)
        resp.raise_for_status()
        installed = [str(m.get("name", "")) for m in resp.json().get("models", [])]
    except Exception:
        print(
            "  [warn] Ollama daemon is not running right now.\n"
            "         Direct commands still work immediately. Start Ollama later and run:\n"
            f"         ollama pull {model_name}"
        )
        return

    found = any(
        n.lower() == model_name.lower() or n.lower().startswith(f"{model_name.lower()}:")
        for n in installed
    )
    if found:
        print(f"  [ok] Ollama model '{model_name}' is already installed.")
        return

    print(f"  [info] Ollama is running, installed models: {installed or 'none'}")
    if pull_if_missing and shutil.which("ollama"):
        print(f"  [dl] Pulling '{model_name}' via ollama pull...")
        rc = subprocess.call(["ollama", "pull", model_name])
        if rc == 0:
            print(f"  [ok] Ollama model '{model_name}' pulled successfully.")
        else:
            print(f"  [warn] ollama pull exited with code {rc}.")
    else:
        print(f"  [info] To install the local fallback model, run: ollama pull {model_name}")


def main() -> int:
    from jarvis.config import load_config

    cfg = load_config("config.yaml")
    parser = argparse.ArgumentParser(description="Download offline models for Jarvis.")
    parser.add_argument(
        "--pull-ollama",
        action="store_true",
        help=f"Automatically run 'ollama pull {cfg.ollama.model}' if Ollama is running.",
    )
    parser.add_argument(
        "--ollama-model",
        default=cfg.ollama.model,
        help="Ollama model tag to check/pull.",
    )
    args = parser.parse_args()

    setup_openwakeword()
    setup_kokoro(Path(cfg.tts.models_dir))
    setup_whisper(cfg.stt.model)
    check_ollama(args.ollama_model, pull_if_missing=args.pull_ollama)
    setup_voice_id(Path(cfg.voice_id.model_path))

    print("\nSetup complete. Launch Jarvis with: .\\.venv\\Scripts\\python.exe -m jarvis")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
