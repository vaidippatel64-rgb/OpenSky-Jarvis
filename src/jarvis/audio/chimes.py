"""Synthesized subtle Jarvis audio chimes (pure numpy, zero external assets)."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

CHIME_SAMPLE_RATE = 24000


def _tone(
    freq_start: float,
    freq_end: float,
    duration: float,
    gain: float = 0.16,
    sample_rate: int = CHIME_SAMPLE_RATE,
) -> np.ndarray:
    count = max(1, int(sample_rate * duration))
    t = np.linspace(0.0, duration, count, endpoint=False, dtype=np.float32)
    freqs = np.linspace(freq_start, freq_end, count, dtype=np.float32)
    phase = 2.0 * np.pi * np.cumsum(freqs) / sample_rate
    wave = np.sin(phase, dtype=np.float32)
    # Soft attack and decay envelope to avoid speaker clicks.
    attack = min(count // 4, max(1, int(sample_rate * 0.012)))
    release = min(count // 2, max(1, int(sample_rate * 0.04)))
    env = np.ones(count, dtype=np.float32)
    env[:attack] = np.linspace(0.0, 1.0, attack, dtype=np.float32)
    env[-release:] = np.linspace(1.0, 0.0, release, dtype=np.float32)
    return (wave * env * gain).astype(np.float32)


def generate_wake_chime(sample_rate: int = CHIME_SAMPLE_RATE) -> np.ndarray:
    """Soft ascending dual-tone futuristic wake chime (~150 ms)."""
    part1 = _tone(520.0, 620.0, 0.065, gain=0.14, sample_rate=sample_rate)
    gap = np.zeros(int(sample_rate * 0.015), dtype=np.float32)
    part2 = _tone(780.0, 960.0, 0.075, gain=0.16, sample_rate=sample_rate)
    return np.concatenate([part1, gap, part2])


def generate_ack_chime(sample_rate: int = CHIME_SAMPLE_RATE) -> np.ndarray:
    """Subtle confirmation blip (~65 ms)."""
    return _tone(740.0, 880.0, 0.065, gain=0.11, sample_rate=sample_rate)


def generate_cancel_chime(sample_rate: int = CHIME_SAMPLE_RATE) -> np.ndarray:
    """Soft descending interrupt blip (~90 ms)."""
    return _tone(600.0, 380.0, 0.09, gain=0.12, sample_rate=sample_rate)


def generate_error_chime(sample_rate: int = CHIME_SAMPLE_RATE) -> np.ndarray:
    """Gentle low double-pulse for errors."""
    pulse = _tone(260.0, 230.0, 0.07, gain=0.14, sample_rate=sample_rate)
    gap = np.zeros(int(sample_rate * 0.05), dtype=np.float32)
    return np.concatenate([pulse, gap, pulse])


def generate_stark_wake_chime(
    pitch_scale: float = 1.0,
    sample_rate: int = CHIME_SAMPLE_RATE,
) -> np.ndarray:
    """Harmonic Arc-Reactor power-up sweep (~190 ms)."""
    s = max(0.7, min(1.3, float(pitch_scale)))
    f1 = _tone(380.0 * s, 760.0 * s, 0.095, gain=0.11, sample_rate=sample_rate)
    f2 = _tone(760.0 * s, 1140.0 * s, 0.095, gain=0.07, sample_rate=sample_rate)
    tail = _tone(880.0 * s, 1320.0 * s, 0.09, gain=0.12, sample_rate=sample_rate)
    return np.concatenate([(f1 + f2).astype(np.float32), tail])


def generate_hud_open_chime(
    pitch_scale: float = 1.0,
    sample_rate: int = CHIME_SAMPLE_RATE,
) -> np.ndarray:
    """Crisp holographic HUD expansion chirp (~130 ms)."""
    s = max(0.7, min(1.3, float(pitch_scale)))
    a = _tone(460.0 * s, 920.0 * s, 0.07, gain=0.12, sample_rate=sample_rate)
    b = _tone(1100.0 * s, 1380.0 * s, 0.06, gain=0.10, sample_rate=sample_rate)
    return np.concatenate([a, b])


def generate_alert_chime(
    pitch_scale: float = 1.0,
    sample_rate: int = CHIME_SAMPLE_RATE,
) -> np.ndarray:
    """Subtle Stark warning triple-pulse (~170 ms)."""
    s = max(0.7, min(1.3, float(pitch_scale)))
    p = _tone(520.0 * s, 440.0 * s, 0.045, gain=0.12, sample_rate=sample_rate)
    gap = np.zeros(int(sample_rate * 0.025), dtype=np.float32)
    return np.concatenate([p, gap, p, gap, p])


_PERSONA_PITCH: dict[str, float] = {
    "jarvis": 1.0,
    "ultron": 0.80,
    "friday": 1.16,
    "coach": 1.06,
}


class ChimePlayer:
    """Non-blocking synthesized chime player supporting Classic and Stark Audio Packs."""

    def __init__(
        self,
        enabled: bool = True,
        sound_pack: str = "stark",
        persona: str = "jarvis",
    ) -> None:
        self.enabled = enabled
        self._sound_pack = (sound_pack or "stark").strip().lower()
        self._persona = (persona or "jarvis").strip().lower()
        self._rebuild_banks()

    @property
    def sound_pack(self) -> str:
        return self._sound_pack

    def set_sound_pack(self, pack: str) -> str:
        self._sound_pack = "classic" if (pack or "").strip().lower() == "classic" else "stark"
        self._rebuild_banks()
        return self._sound_pack

    def set_persona(self, persona_key: str) -> None:
        self._persona = (persona_key or "jarvis").strip().lower()
        self._rebuild_banks()

    def _rebuild_banks(self) -> None:
        scale = _PERSONA_PITCH.get(self._persona, 1.0)
        if self._sound_pack == "stark":
            self._wake = generate_stark_wake_chime(scale)
            self._ack = _tone(820.0 * scale, 1020.0 * scale, 0.06, gain=0.11)
            self._cancel = _tone(640.0 * scale, 340.0 * scale, 0.095, gain=0.12)
            self._error = generate_alert_chime(scale)
        else:
            self._wake = generate_wake_chime()
            self._ack = generate_ack_chime()
            self._cancel = generate_cancel_chime()
            self._error = generate_error_chime()
        self._hud_open = generate_hud_open_chime(scale)
        self._alert = generate_alert_chime(scale)

    def _play(self, samples: np.ndarray) -> None:
        if not self.enabled:
            return
        try:
            import sounddevice as sd

            sd.play(samples, samplerate=CHIME_SAMPLE_RATE, blocking=False)
        except Exception as exc:
            logger.debug("Chime playback skipped (%s).", exc)

    def play_wake(self) -> None:
        self._play(self._wake)

    def play_ack(self) -> None:
        self._play(self._ack)

    def play_cancel(self) -> None:
        self._play(self._cancel)

    def play_error(self) -> None:
        self._play(self._error)

    def play_hud_open(self) -> None:
        self._play(self._hud_open)

    def play_alert(self) -> None:
        self._play(self._alert)
