"""Local neural TTS (Kokoro ONNX) with COM-safe SAPI fallback and fast interrupt."""

from __future__ import annotations

import contextlib
import logging
import os
import tempfile
import threading
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np

from jarvis.config import TTSConfig

logger = logging.getLogger(__name__)


class TTSBackend(Protocol):
    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        ...


class KokoroBackend:
    """Offline British Jarvis voice via kokoro-onnx (default: bm_george)."""

    def __init__(
        self,
        model_path: Path,
        voices_path: Path,
        voice: str = "bm_george",
        lang: str = "en-gb",
        speed: float = 1.05,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Kokoro model not found: {model_path}")
        if not voices_path.exists():
            raise FileNotFoundError(f"Kokoro voices file not found: {voices_path}")

        self._model_path = model_path
        self._voices_path = voices_path
        self._voice = voice
        self._lang = lang
        self._speed = speed
        self._kokoro = None
        self._lock = threading.Lock()

    def _ensure_loaded(self):
        if self._kokoro is None:
            with self._lock:
                if self._kokoro is None:
                    from kokoro_onnx import Kokoro

                    logger.info(
                        "Loading Kokoro TTS model from %s (voice=%s)...",
                        self._model_path,
                        self._voice,
                    )
                    self._kokoro = Kokoro(str(self._model_path), str(self._voices_path))
        return self._kokoro

    def set_voice(self, voice: str, lang: str | None = None) -> None:
        with self._lock:
            self._voice = voice
            if lang is not None:
                self._lang = lang

    def warmup(self) -> None:
        self._ensure_loaded()

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        kokoro = self._ensure_loaded()
        samples, sample_rate = kokoro.create(
            text,
            voice=self._voice,
            speed=self._speed,
            lang=self._lang,
        )
        return np.asarray(samples, dtype=np.float32), int(sample_rate)


class SapiFallbackBackend:
    """COM-safe Windows SAPI (pyttsx3) fallback returning PCM arrays."""

    def __init__(self, rate: int = 185) -> None:
        self._rate = rate
        self._lock = threading.Lock()

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        with self._lock:
            with _com_context():
                import pyttsx3

                fd, tmp_wav = tempfile.mkstemp(prefix="jarvis_sapi_", suffix=".wav")
                os.close(fd)
                try:
                    engine = pyttsx3.init()
                    engine.setProperty("rate", self._rate)
                    engine.save_to_file(text, tmp_wav)
                    engine.runAndWait()
                    engine.stop()
                    return _read_wav_float32(tmp_wav)
                finally:
                    try:
                        os.unlink(tmp_wav)
                    except OSError:
                        pass


@contextlib.contextmanager
def _com_context():
    initialized = False
    try:
        import comtypes

        comtypes.CoInitialize()
        initialized = True
    except Exception:
        pass
    try:
        yield
    finally:
        if initialized:
            try:
                import comtypes

                comtypes.CoUninitialize()
            except Exception:
                pass


def _read_wav_float32(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data.astype(np.float32), int(sample_rate)


def _find_kokoro_files(models_dir: Path) -> tuple[Path, Path]:
    voices = models_dir / "voices-v1.0.bin"
    candidates = [
        models_dir / "kokoro-v1.0.int8.onnx",
        models_dir / "kokoro-v1.0.onnx",
        models_dir / "kokoro-v1.0.fp16.onnx",
    ]
    for model_path in candidates:
        if model_path.exists():
            return model_path, voices
    return candidates[0], voices


class TTSPlayer:
    """Chunked, interruptible audio player with automatic SAPI fallback."""

    def __init__(
        self,
        config: TTSConfig,
        backend: TTSBackend | None = None,
        fallback: TTSBackend | None = None,
        audio_writer: Callable[[np.ndarray, int], None] | None = None,
        chunk_ms: int = 40,
    ) -> None:
        self._config = config
        self._chunk_ms = chunk_ms
        self._audio_writer = audio_writer
        self._fallback = fallback if fallback is not None else (
            SapiFallbackBackend() if config.fallback_sapi else None
        )
        self._backend: TTSBackend | None = backend
        if self._backend is None:
            self._backend = self._init_default_backend()

    def _init_default_backend(self) -> TTSBackend | None:
        if self._config.engine.lower() == "kokoro":
            models_dir = Path(self._config.models_dir)
            model_path, voices_path = _find_kokoro_files(models_dir)
            try:
                return KokoroBackend(
                    model_path=model_path,
                    voices_path=voices_path,
                    voice=self._config.voice,
                    lang=self._config.lang,
                    speed=self._config.speed,
                )
            except FileNotFoundError as exc:
                logger.warning(
                    "%s — falling back to Windows SAPI voice.", exc
                )
                return self._fallback
        return self._fallback

    @property
    def active_backend_name(self) -> str:
        if self._backend is None:
            return "none"
        return type(self._backend).__name__

    def warmup(self) -> None:
        warmup_fn = getattr(self._backend, "warmup", None)
        if callable(warmup_fn):
            try:
                warmup_fn()
            except Exception as exc:
                logger.warning("TTS warm-up failed: %s", exc)

    def set_voice(self, voice: str, lang: str | None = None) -> None:
        setter = getattr(self._backend, "set_voice", None)
        if callable(setter):
            setter(voice, lang)

    def _synthesize(self, text: str) -> tuple[np.ndarray, int] | None:
        if self._backend is not None:
            try:
                return self._backend.synthesize(text)
            except Exception as exc:
                logger.warning(
                    "Primary TTS backend (%s) failed: %s",
                    type(self._backend).__name__,
                    exc,
                )
        if self._fallback is not None and self._fallback is not self._backend:
            try:
                return self._fallback.synthesize(text)
            except Exception as exc:
                logger.warning("Fallback TTS backend failed: %s", exc)
        return None

    def speak(
        self,
        text: str,
        cancel_event: threading.Event,
        muted: bool = False,
        on_level: Callable[[float], None] | None = None,
    ) -> bool:
        """Speak text aloud; returns False if interrupted via cancel_event."""
        cleaned = text.strip()
        if muted or not cleaned:
            return True
        if cancel_event.is_set():
            return False

        synth = self._synthesize(cleaned)
        if synth is None or cancel_event.is_set():
            return not cancel_event.is_set()

        samples, sample_rate = synth
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return True

        chunk_size = max(1, int(sample_rate * (self._chunk_ms / 1000.0)))
        completed = True

        try:
            if self._audio_writer is not None:
                for start in range(0, samples.size, chunk_size):
                    if cancel_event.is_set():
                        completed = False
                        break
                    chunk = samples[start : start + chunk_size]
                    if on_level is not None:
                        rms = float(np.sqrt(np.mean(chunk * chunk)))
                        on_level(min(1.0, rms * 4.5))
                    self._audio_writer(chunk, sample_rate)
            else:
                import sounddevice as sd

                with sd.OutputStream(
                    samplerate=sample_rate,
                    channels=1,
                    dtype="float32",
                    blocksize=chunk_size,
                ) as stream:
                    for start in range(0, samples.size, chunk_size):
                        if cancel_event.is_set():
                            completed = False
                            break
                        chunk = samples[start : start + chunk_size]
                        if on_level is not None:
                            rms = float(np.sqrt(np.mean(chunk * chunk)))
                            on_level(min(1.0, rms * 4.5))
                        stream.write(chunk.reshape(-1, 1))
        except Exception as exc:
            logger.warning("Audio output error during TTS playback: %s", exc)
            completed = False
        finally:
            if on_level is not None:
                on_level(0.0)

        return completed
