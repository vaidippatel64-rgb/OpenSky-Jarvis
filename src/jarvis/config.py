"""Typed configuration loading and persistence for Jarvis."""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

import yaml

logger = logging.getLogger(__name__)

DEFAULT_APPS: dict[str, str] = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "chrome": "chrome",
    "edge": "msedge",
    "explorer": "explorer.exe",
    "file explorer": "explorer.exe",
    "vscode": "code",
    "vs code": "code",
    "visual studio code": "code",
    "terminal": "wt.exe",
    "powershell": "powershell.exe",
    "paint": "mspaint.exe",
    "task manager": "taskmgr.exe",
    "settings": "ms-settings:",
    "windows settings": "ms-settings:",
    "system settings": "ms-settings:",
    "control panel": "control.exe",
    "camera": "microsoft.windows.camera:",
    "clock": "ms-clock:",
    "store": "ms-windows-store:",
    "microsoft store": "ms-windows-store:",
    "snipping tool": "ms-screenclip:",
    "cmd": "cmd.exe",
    "command prompt": "cmd.exe",
    "word": "winword",
    "excel": "excel",
    "powerpoint": "powerpnt",
    "spotify": "spotify",
    "discord": "discord",
    "whatsapp": "whatsapp:",
    "brave": "brave",
    "brave browser": "brave",
    "google chrome": "chrome",
    "microsoft edge": "msedge",
    "firefox": "firefox",
}


@dataclass
class MicConfig:
    device: str | int | None = None


@dataclass
class WakeWordConfig:
    model: str = "hey_jarvis_v0.1"
    threshold: float = 0.38
    cooldown_seconds: float = 1.5
    extra_models: list[str] = field(
        default_factory=lambda: ["models/wakeword/hey_ultron.onnx"]
    )


@dataclass
class STTConfig:
    engine: str = "hybrid"
    language: str = "en-IN"
    google_timeout_seconds: float = 4.0
    model: str = "base.en"
    compute_type: str = "int8"
    silence_duration_seconds: float = 0.85
    min_speech_seconds: float = 0.30
    max_record_seconds: float = 12.0
    followup_seconds: float = 5.0
    confirm_seconds: float = 7.0
    vad_threshold: float = 0.35
    energy_threshold: float = 0.008
    beam_size: int = 1
    initial_prompt: str = (
        "Voice commands for Jarvis: open Notepad, open YouTube, open Settings, "
        "open Chrome, open Edge, open VS Code, open Calculator, open File Explorer, "
        "open Spotify, play music on YouTube, search Google, volume up, volume down, "
        "mute, unmute, pause, next track, close app, battery status, take a screenshot, "
        "lock screen."
    )


@dataclass
class TTSConfig:
    engine: str = "kokoro"
    voice: str = "bm_george"
    lang: str = "en-gb"
    speed: float = 1.05
    fallback_sapi: bool = True
    models_dir: str = "models/kokoro"


@dataclass
class OllamaConfig:
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:3b"
    deep_model: str = "qwen3.5:9b"
    auto_escalate_deep: bool = True
    provider: str = "ollama"
    openai_base_url: str = ""
    openai_model: str = ""
    openai_api_key_env: str = "OPENAI_API_KEY"
    timeout_seconds: float = 15.0
    keep_alive: str = "15m"
    history_turns: int = 4
    history_ttl_seconds: float = 120.0


@dataclass
class VoiceIDConfig:
    enabled: bool = True
    threshold: float = 0.38
    model_path: str = "models/voice_id/wespeaker_en_voxceleb_CAM++_LM.onnx"
    voiceprint_path: str = "models/voice_id/owner_voiceprint.npy"


@dataclass
class GoogleWorkspaceConfig:
    credentials_path: str = "secrets/google_credentials.json"
    token_path: str = "secrets/google_token.json"


@dataclass
class UIConfig:
    orb_size: int = 72
    position: tuple[int, int] | None = None
    hotkey: str = "Ctrl+Alt+Space"
    chimes_enabled: bool = True
    persona: str = "jarvis"
    language_mode: str = "en"


@dataclass
class StarkLabConfig:
    hud_hotkey: str = "Ctrl+Alt+H"
    hand_gestures_enabled: bool = False
    face_shield_enabled: bool = False
    auto_lock_on_snooper: bool = False
    away_pause_seconds: float = 120.0
    sound_pack: str = "stark"


@dataclass
class SafetyConfig:
    confirm_close_app: bool = True
    allow_power_commands: bool = False
    allow_ui_automation: bool = True
    mouse_override_abort: bool = False
    low_level_hooks: bool = True
    guide_mode: bool = False
    safety_gate_enabled: bool = True
    use_out_of_process_uia: bool = True
    action_guard_enabled: bool = True


@dataclass
class GeminiLiveConfig:
    model: str = "gemini-4-live"
    voice: str = "Charon"
    language_code: str = "en-GB"
    idle_disconnect_seconds: float = 45.0
    screen_share_enabled: bool = False
    screen_grid_overlay: bool = True
    screen_fps_interval_seconds: float = 1.5
    screen_max_width: int = 1280
    screen_jpeg_quality: int = 75
    rapid_mode: bool = True
    vad_silence_ms: int = 380
    vad_prefix_padding_ms: int = 80
    screen_delta_threshold: float = 3.2
    slim_toolset: bool = True
    vision_model: str = "gemini-3.5-flash-lite"
    cdp_port: int = 9222
    vision_thinking_budget: int = 1024
    local_thinking_fallback: bool = True
    vision_provider: str = "auto"  # auto | gemini | openrouter | openai_compat | local
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "google/gemini-2.5-flash"
    openrouter_api_key_env: str = "OPENROUTER_API_KEY"
    stream_dsl: bool = False


@dataclass
class MemoryConfig:
    dir: str = "memory"
    profile_file: str = "PROFILE.md"
    vault_dir: str = ""


@dataclass
class ScreenMemoryConfig:
    enabled: bool = False
    interval_seconds: float = 10.0
    retention_days: int = 7
    save_thumbnails: bool = True


@dataclass
class PhoneRemoteConfig:
    enabled: bool = False
    host: str = "0.0.0.0"
    port: int = 8765
    pin: str = ""


@dataclass
class JarvisConfig:
    mode: str = "auto"
    gemini_live: GeminiLiveConfig = field(default_factory=GeminiLiveConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    screen_memory: ScreenMemoryConfig = field(default_factory=ScreenMemoryConfig)
    phone_remote: PhoneRemoteConfig = field(default_factory=PhoneRemoteConfig)
    stark_lab: StarkLabConfig = field(default_factory=StarkLabConfig)
    voice_id: VoiceIDConfig = field(default_factory=VoiceIDConfig)
    google: GoogleWorkspaceConfig = field(default_factory=GoogleWorkspaceConfig)
    mic: MicConfig = field(default_factory=MicConfig)
    wakeword: WakeWordConfig = field(default_factory=WakeWordConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    apps: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_APPS))


def _coerce_position(raw: Any) -> tuple[int, int] | None:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            return (int(raw[0]), int(raw[1]))
        except (TypeError, ValueError):
            logger.warning("Invalid ui.position value %r; ignoring.", raw)
            return None
    logger.warning("Invalid ui.position value %r; ignoring.", raw)
    return None


def _merge_dataclass(instance: Any, data: dict[str, Any]) -> Any:
    if not isinstance(data, dict):
        return instance
    for f in fields(instance):
        if f.name not in data:
            continue
        value = data[f.name]
        current = getattr(instance, f.name)
        if is_dataclass(current) and isinstance(value, dict):
            _merge_dataclass(current, value)
        elif f.name == "position" and isinstance(instance, UIConfig):
            setattr(instance, f.name, _coerce_position(value))
        elif f.name == "apps" and isinstance(instance, JarvisConfig):
            if isinstance(value, dict):
                merged = dict(DEFAULT_APPS)
                for k, v in value.items():
                    if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                        merged[k.strip().lower()] = v.strip()
                setattr(instance, f.name, merged)
        else:
            setattr(instance, f.name, value)
    return instance


def load_config(path: str | Path = "config.yaml") -> JarvisConfig:
    """Load Jarvis configuration from YAML, deep-merged over safe defaults."""
    cfg = JarvisConfig()
    cfg_path = Path(path)
    if not cfg_path.exists():
        logger.info("Config file %s not found; using defaults.", cfg_path)
        return cfg

    try:
        raw_text = cfg_path.read_text(encoding="utf-8")
        data = yaml.safe_load(raw_text)
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("Failed to parse config %s (%s); using defaults.", cfg_path, exc)
        return cfg

    if data is None:
        return cfg
    if not isinstance(data, dict):
        logger.warning("Config %s root must be a mapping; using defaults.", cfg_path)
        return cfg

    return _merge_dataclass(cfg, data)


def _write_yaml_atomic(cfg_path: Path, data: dict[str, Any]) -> None:
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".config_", suffix=".tmp", dir=str(cfg_path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            yaml.safe_dump(data, tmp_file, sort_keys=False, allow_unicode=True)
        os.replace(tmp_name, cfg_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def save_orb_position(path: str | Path, x: int, y: int) -> None:
    """Atomically persist the dragged orb coordinates into config.yaml."""
    cfg_path = Path(path)
    existing: dict[str, Any] = {}
    if cfg_path.exists():
        try:
            loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, yaml.YAMLError) as exc:
            logger.warning("Could not read %s before saving position (%s).", cfg_path, exc)

    ui_section = existing.get("ui")
    if not isinstance(ui_section, dict):
        ui_section = {}
        existing["ui"] = ui_section
    ui_section["position"] = [int(x), int(y)]
    _write_yaml_atomic(cfg_path, existing)


def save_mic_device(path: str | Path, device: str | int | None) -> None:
    """Atomically persist the preferred microphone device name into config.yaml."""
    cfg_path = Path(path)
    existing: dict[str, Any] = {}
    if cfg_path.exists():
        try:
            loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, yaml.YAMLError) as exc:
            logger.warning("Could not read %s before saving mic device (%s).", cfg_path, exc)

    mic_section = existing.get("mic")
    if not isinstance(mic_section, dict):
        mic_section = {}
        existing["mic"] = mic_section
    mic_section["device"] = device
    _write_yaml_atomic(cfg_path, existing)


def _read_yaml_dict(cfg_path: Path) -> dict[str, Any]:
    if not cfg_path.exists():
        return {}
    try:
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("Could not read %s before updating (%s).", cfg_path, exc)
        return {}


def save_persona(path: str | Path, persona: str) -> None:
    """Atomically persist the selected persona ('jarvis' or 'ultron')."""
    cfg_path = Path(path)
    existing = _read_yaml_dict(cfg_path)
    ui_section = existing.get("ui")
    if not isinstance(ui_section, dict):
        ui_section = {}
        existing["ui"] = ui_section
    ui_section["persona"] = persona.strip().lower()
    _write_yaml_atomic(cfg_path, existing)


def save_voice_id_enabled(path: str | Path, enabled: bool) -> None:
    """Atomically persist the Voice ID speaker-verification toggle."""
    cfg_path = Path(path)
    existing = _read_yaml_dict(cfg_path)
    vid_section = existing.get("voice_id")
    if not isinstance(vid_section, dict):
        vid_section = {}
        existing["voice_id"] = vid_section
    vid_section["enabled"] = bool(enabled)
    _write_yaml_atomic(cfg_path, existing)


def load_dotenv_if_present(path: str | Path = ".env") -> None:
    """Load simple KEY=VALUE entries from .env without overriding existing env vars."""
    env_path = Path(path)
    if not env_path.exists():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError as exc:
        logger.warning("Could not read %s (%s).", env_path, exc)


def resolve_engine_mode(
    config: JarvisConfig,
    env: Mapping[str, str] | None = None,
) -> Literal["gemini_live", "local"]:
    """Resolve active engine mode from config + GEMINI_API_KEY availability."""
    source_env = os.environ if env is None else env
    has_key = bool(source_env.get("GEMINI_API_KEY", "").strip())
    requested = (config.mode or "auto").strip().lower()
    if requested == "local":
        return "local"
    if requested == "gemini_live":
        return "gemini_live" if has_key else "local"
    return "gemini_live" if has_key else "local"
