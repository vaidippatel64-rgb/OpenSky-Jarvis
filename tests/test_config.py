"""Tests for Jarvis configuration loading and persistence."""

from pathlib import Path

from jarvis.config import (
    DEFAULT_APPS,
    JarvisConfig,
    load_config,
    load_dotenv_if_present,
    save_mic_device,
    save_orb_position,
)


def test_load_defaults_when_file_missing(tmp_path: Path) -> None:
    cfg = load_config(tmp_path / "missing.yaml")
    assert isinstance(cfg, JarvisConfig)
    assert cfg.mic.device is None
    assert cfg.mode == "auto"
    assert cfg.gemini_live.model == "gemini-4-live"
    assert cfg.memory.dir == "memory"
    assert cfg.wakeword.model == "hey_jarvis_v0.1"
    assert cfg.wakeword.threshold == 0.38
    assert cfg.stt.engine == "hybrid"
    assert cfg.stt.language == "en-IN"
    assert cfg.stt.vad_threshold == 0.35
    assert cfg.stt.model == "base.en"
    assert cfg.stt.silence_duration_seconds == 0.85
    assert cfg.stt.beam_size == 1
    assert cfg.tts.voice == "bm_george"
    assert cfg.ollama.model == "qwen2.5:3b"
    assert cfg.ollama.keep_alive == "15m"
    assert cfg.ui.position is None
    assert cfg.safety.confirm_close_app is True
    assert cfg.safety.allow_power_commands is False
    assert cfg.apps["notepad"] == DEFAULT_APPS["notepad"]
    assert cfg.apps["settings"] == "ms-settings:"


def test_partial_yaml_override_preserves_defaults(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "ollama:\n  model: 'qwen2.5:1.5b'\n"
        "ui:\n  position: [120, 340]\n"
        "apps:\n  spotify: 'spotify.exe'\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.ollama.model == "qwen2.5:1.5b"
    assert cfg.ollama.base_url == "http://127.0.0.1:11434"
    assert cfg.ui.position == (120, 340)
    assert cfg.ui.hotkey == "Ctrl+Alt+Space"
    assert cfg.apps["spotify"] == "spotify.exe"
    assert cfg.apps["notepad"] == "notepad.exe"


def test_malformed_yaml_falls_back_to_defaults(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("ollama: [unclosed\n  bad: :", encoding="utf-8")
    cfg = load_config(cfg_file)
    assert cfg.tts.engine == "kokoro"
    assert cfg.wakeword.threshold == 0.38


def test_empty_yaml_falls_back_to_defaults(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("", encoding="utf-8")
    cfg = load_config(cfg_file)
    assert cfg.stt.model == "base.en"


def test_save_orb_position_round_trip(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("ollama:\n  model: 'qwen2.5:3b'\n", encoding="utf-8")

    save_orb_position(cfg_file, 980, 620)
    save_mic_device(cfg_file, "Headset Microphone (Realtek(R) Audio)")
    cfg = load_config(cfg_file)
    assert cfg.ui.position == (980, 620)
    assert cfg.mic.device == "Headset Microphone (Realtek(R) Audio)"
    assert cfg.ollama.model == "qwen2.5:3b"


def test_load_dotenv_if_present_does_not_override_existing(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nJARVIS_TEST_NEW="hello_world"\nJARVIS_TEST_EXISTING=from_file\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("JARVIS_TEST_NEW", raising=False)
    monkeypatch.setenv("JARVIS_TEST_EXISTING", "already_set")

    load_dotenv_if_present(env_file)
    import os

    assert os.environ["JARVIS_TEST_NEW"] == "hello_world"
    assert os.environ["JARVIS_TEST_EXISTING"] == "already_set"
