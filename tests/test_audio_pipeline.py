"""Hardware-free tests for STT recording, wake-word cooldown, and TTS playback."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from jarvis.audio.mic import resample_to_16k_int16
from jarvis.audio.stt import (
    GoogleSpeechTranscriber,
    HybridTranscriber,
    SpeechRecorder,
    WhisperTranscriber,
)
from jarvis.audio.tts import TTSPlayer
from jarvis.audio.wakeword import WakeWordDetector
from jarvis.config import STTConfig, TTSConfig, WakeWordConfig


def _loud_frame() -> np.ndarray:
    return np.full(1280, 12000, dtype=np.int16)


def _silent_frame() -> np.ndarray:
    return np.zeros(1280, dtype=np.int16)


def test_speech_recorder_captures_speech_and_stops_on_silence() -> None:
    cfg = STTConfig(silence_duration_seconds=0.24, max_record_seconds=5.0, energy_threshold=0.05)
    now = [0.0]

    def clock() -> float:
        return now[0]

    frames = [_silent_frame(), _loud_frame(), _loud_frame(), _silent_frame(), _silent_frame(), _silent_frame(), _silent_frame()]
    idx = [0]

    def source(_timeout: float) -> np.ndarray | None:
        now[0] += 0.08
        if idx[0] >= len(frames):
            return _silent_frame()
        f = frames[idx[0]]
        idx[0] += 1
        return f

    rec = SpeechRecorder(cfg, clock=clock, use_silero_vad=False)
    levels: list[float] = []
    audio = rec.record(
        source,
        cancel_event=threading.Event(),
        preroll=[_silent_frame()],
        on_level=levels.append,
    )
    assert audio is not None
    assert audio.dtype == np.float32
    assert audio.size > 1280 * 3
    assert levels[-1] == 0.0


def test_speech_recorder_followup_timeout_returns_none() -> None:
    cfg = STTConfig(energy_threshold=0.05)
    now = [0.0]

    def source(_timeout: float) -> np.ndarray:
        now[0] += 0.1
        return _silent_frame()

    rec = SpeechRecorder(cfg, clock=lambda: now[0], use_silero_vad=False)
    result = rec.record(source, cancel_event=threading.Event(), initial_timeout=0.35)
    assert result is None


def test_speech_recorder_aborts_immediately_on_cancel() -> None:
    cfg = STTConfig()
    cancel = threading.Event()
    cancel.set()
    rec = SpeechRecorder(cfg, use_silero_vad=False)
    result = rec.record(lambda _t: _loud_frame(), cancel_event=cancel)
    assert result is None


def test_wakeword_detector_threshold_cooldown_and_reset() -> None:
    class FakeOWWModel:
        def __init__(self) -> None:
            self.scores = [0.1, 0.8, 0.9, 0.85]
            self.resets = 0

        def predict(self, _frame: np.ndarray) -> dict[str, float]:
            score = self.scores.pop(0) if self.scores else 0.0
            return {"hey_jarvis_v0.1": score}

        def reset(self) -> None:
            self.resets += 1

    fake = FakeOWWModel()
    det = WakeWordDetector(
        WakeWordConfig(model="hey_jarvis_v0.1", threshold=0.5, cooldown_seconds=1.5),
        model_override=fake,
    )
    frame = _silent_frame()
    assert det.process_frame(frame, now=1.0) is False
    assert det.process_frame(frame, now=1.1) is True
    assert fake.resets == 1
    # Within cooldown -> ignored even with high score
    assert det.process_frame(frame, now=1.5) is False
    # After cooldown -> triggers again
    assert det.process_frame(frame, now=3.0) is True
    assert fake.resets == 2


def test_tts_player_interrupt_and_levels() -> None:
    class FakeBackend:
        def synthesize(self, _text: str) -> tuple[np.ndarray, int]:
            # 400 ms sine wave at 16 kHz -> 10 chunks of 40 ms
            t = np.linspace(0, 0.4, 6400, endpoint=False, dtype=np.float32)
            return np.sin(2 * np.pi * 440 * t).astype(np.float32) * 0.5, 16000

    cancel = threading.Event()
    chunks_written = 0
    levels: list[float] = []

    def writer(_chunk: np.ndarray, _sr: int) -> None:
        nonlocal chunks_written
        chunks_written += 1
        if chunks_written == 2:
            cancel.set()

    player = TTSPlayer(
        TTSConfig(fallback_sapi=False),
        backend=FakeBackend(),
        audio_writer=writer,
        chunk_ms=40,
    )
    completed = player.speak("Testing interrupt", cancel, on_level=levels.append)
    assert completed is False
    assert chunks_written == 2
    assert any(lvl > 0.0 for lvl in levels)
    assert levels[-1] == 0.0


def test_speech_recorder_rolling_preroll_autogain_and_min_speech() -> None:
    cfg = STTConfig(
        silence_duration_seconds=0.16,
        min_speech_seconds=0.24,
        max_record_seconds=5.0,
        energy_threshold=0.01,
    )
    now = [0.0]
    # Quiet pre-onset frame (distinct non-zero marker) followed by quiet speech (~0.04 peak)
    pre1 = np.full(1280, 100, dtype=np.int16)
    pre2 = np.full(1280, 120, dtype=np.int16)
    quiet_speech = np.full(1280, 1200, dtype=np.int16)  # ~0.0366 float peak
    silent = np.zeros(1280, dtype=np.int16)
    frames = [pre1, pre2, quiet_speech, quiet_speech, silent, silent, silent, silent, silent]
    idx = [0]

    def source(_timeout: float) -> np.ndarray | None:
        now[0] += 0.08
        if idx[0] >= len(frames):
            return silent
        f = frames[idx[0]]
        idx[0] += 1
        return f

    rec = SpeechRecorder(cfg, clock=lambda: now[0], use_silero_vad=False)
    audio = rec.record(source, cancel_event=threading.Event())
    assert audio is not None
    # Auto-gain should boost quiet ~0.0366 peak noticeably toward ~0.44+ (capped at 12x)
    assert float(np.max(np.abs(audio))) > 0.3
    # Should include both edge pads (2 * 2560 samples) + pre-roll + speech + min_speech silence
    assert audio.size >= 2 * 2560 + 4 * 1280
    # Verify opening edges are zero-padded for Whisper safety
    assert float(np.max(np.abs(audio[:1600]))) == 0.0
    assert float(np.max(np.abs(audio[-1600:]))) == 0.0


def test_speech_recorder_silero_vad_captures_soft_speech() -> None:
    cfg = STTConfig(
        silence_duration_seconds=0.16,
        min_speech_seconds=0.16,
        vad_threshold=0.35,
        energy_threshold=0.05,  # high RMS threshold proves VAD drives capture
    )
    now = [0.0]
    soft_voice = np.full(1280, 160, dtype=np.int16)  # ~0.0049 RMS (below energy_threshold!)
    vad_scores = [0.05, 0.72, 0.80, 0.04, 0.04, 0.04, 0.04]
    idx = [0]

    def source(_timeout: float) -> np.ndarray | None:
        now[0] += 0.08
        return soft_voice

    def fake_vad(_frame: np.ndarray) -> float:
        score = vad_scores[idx[0]] if idx[0] < len(vad_scores) else 0.02
        idx[0] += 1
        return score

    rec = SpeechRecorder(cfg, clock=lambda: now[0], vad_fn=fake_vad, use_silero_vad=False)
    audio = rec.record(source, cancel_event=threading.Event())
    assert audio is not None
    assert audio.size >= 2 * 2560 + 4 * 1280


def test_resample_to_16k_int16_48khz() -> None:
    t = np.linspace(0, 0.08, 3840, endpoint=False, dtype=np.float32)
    wave_48k = np.sin(2 * np.pi * 440 * t).astype(np.float32) * 0.5
    out_16k = resample_to_16k_int16(wave_48k, src_rate=48000, target_samples=1280)
    assert out_16k.dtype == np.int16
    assert out_16k.shape == (1280,)
    assert int(np.max(np.abs(out_16k))) > 10000


def test_hybrid_transcriber_google_primary_and_whisper_fallback() -> None:
    import speech_recognition as sr

    audio = np.ones(3200, dtype=np.float32) * 0.1
    cfg = STTConfig(engine="hybrid", language="en-IN")

    # 1. Google succeeds -> Whisper never called
    class OkRec:
        def recognize_google(self, _audio_data, language="en-IN"):
            assert language == "en-IN"
            return "open YouTube"

    class FailIfCalledWhisper:
        def __init__(self) -> None:
            self.calls = 0

        def warmup(self) -> None:
            pass

        def transcribe(self, _a: np.ndarray) -> str:
            self.calls += 1
            return "fallback text"

    w_spy = FailIfCalledWhisper()
    hyb_ok = HybridTranscriber(cfg, google=GoogleSpeechTranscriber(recognizer_override=OkRec()), whisper=w_spy)
    assert hyb_ok.transcribe(audio) == "open YouTube"
    assert w_spy.calls == 0

    # 2. Google UnknownValueError -> returns "" without calling Whisper
    class UnknownRec:
        def recognize_google(self, _audio_data, language="en-IN"):
            raise sr.UnknownValueError()

    hyb_unk = HybridTranscriber(cfg, google=GoogleSpeechTranscriber(recognizer_override=UnknownRec()), whisper=w_spy)
    assert hyb_unk.transcribe(audio) == ""
    assert w_spy.calls == 0

    # 3. Google RequestError (offline) -> seamlessly falls back to Whisper
    class OfflineRec:
        def recognize_google(self, _audio_data, language="en-IN"):
            raise sr.RequestError("offline")

    hyb_off = HybridTranscriber(cfg, google=GoogleSpeechTranscriber(recognizer_override=OfflineRec()), whisper=w_spy)
    assert hyb_off.transcribe(audio) == "fallback text"
    assert w_spy.calls == 1


def test_tts_player_falls_back_when_kokoro_models_missing(tmp_path: Path) -> None:
    class FakeFallback:
        def synthesize(self, _text: str) -> tuple[np.ndarray, int]:
            return np.zeros(800, dtype=np.float32), 16000

    written: list[int] = []
    player = TTSPlayer(
        TTSConfig(engine="kokoro", models_dir=str(tmp_path / "missing_models"), fallback_sapi=True),
        fallback=FakeFallback(),
        audio_writer=lambda c, _sr: written.append(c.size),
    )
    assert player.active_backend_name == "FakeFallback"
    assert player.speak("Hello sir", threading.Event()) is True
    assert sum(written) == 800
