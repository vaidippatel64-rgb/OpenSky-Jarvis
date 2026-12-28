"""Silero-VAD speech recorder and Hybrid Google (en-IN) / Whisper transcriber."""

from __future__ import annotations

import collections
import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from jarvis.audio.mic import compute_rms
from jarvis.config import STTConfig

logger = logging.getLogger(__name__)


class SpeechRecorder:
    """Captures one utterance with Silero VAD, rolling pre-roll, and auto-gain."""

    def __init__(
        self,
        config: STTConfig,
        sample_rate: int = 16000,
        clock: Callable[[], float] = time.monotonic,
        vad_fn: Callable[[np.ndarray], float] | None = None,
        use_silero_vad: bool = True,
    ) -> None:
        self._config = config
        self._sample_rate = sample_rate
        self._clock = clock
        self._vad_fn = vad_fn
        self._use_silero_vad = use_silero_vad
        self._silero_vad: Any = None
        self._vad_load_attempted = False

    def _get_vad_fn(self) -> Callable[[np.ndarray], float] | None:
        if self._vad_fn is not None:
            return self._vad_fn
        if not self._use_silero_vad:
            return None
        if not self._vad_load_attempted:
            self._vad_load_attempted = True
            try:
                from openwakeword.vad import VAD

                self._silero_vad = VAD()
                logger.info("Silero VAD enabled for speech endpointing.")
            except Exception as exc:
                logger.warning("Silero VAD unavailable (%s); using RMS fallback.", exc)
                self._silero_vad = None
        if self._silero_vad is None:
            return None
        return lambda frame: float(self._silero_vad.predict(frame))

    def record(
        self,
        frame_source: Callable[[float], np.ndarray | None],
        cancel_event: threading.Event,
        initial_timeout: float | None = None,
        preroll: list[np.ndarray] | None = None,
        on_level: Callable[[float], None] | None = None,
    ) -> np.ndarray | None:
        """Record speech into a normalized, padded float32 [-1, 1] array."""
        vad_fn = self._get_vad_fn()
        if self._silero_vad is not None:
            try:
                self._silero_vad.reset_states()
            except Exception:
                pass

        wait_limit = (
            self._config.max_record_seconds
            if initial_timeout is None
            else initial_timeout
        )
        start_wait = self._clock()
        rolling_preroll: collections.deque[np.ndarray] = collections.deque(maxlen=4)
        if preroll:
            for pf in preroll[-4:]:
                rolling_preroll.append(pf)

        collected: list[np.ndarray] = []
        speech_started = False
        speech_start_time = 0.0
        last_voice_time = 0.0

        try:
            while not cancel_event.is_set():
                now = self._clock()
                if not speech_started and (now - start_wait) >= wait_limit:
                    return None
                if speech_started and (now - speech_start_time) >= self._config.max_record_seconds:
                    break

                frame = frame_source(0.08)
                if frame is None:
                    continue

                rms = compute_rms(frame)
                if on_level is not None:
                    on_level(min(1.0, rms * 5.0))

                if vad_fn is not None:
                    try:
                        vad_score = vad_fn(frame)
                    except Exception:
                        vad_score = 1.0 if rms >= self._config.energy_threshold else 0.0
                    is_voice = (vad_score >= self._config.vad_threshold) and (rms >= 0.002)
                else:
                    is_voice = rms >= self._config.energy_threshold

                now = self._clock()

                if not speech_started:
                    if is_voice:
                        speech_started = True
                        speech_start_time = now
                        last_voice_time = now
                        if rolling_preroll:
                            collected.extend(rolling_preroll)
                        collected.append(frame)
                    else:
                        rolling_preroll.append(frame)
                else:
                    collected.append(frame)
                    if is_voice:
                        last_voice_time = now
                    elif (
                        (now - speech_start_time) >= self._config.min_speech_seconds
                        and (now - last_voice_time) >= self._config.silence_duration_seconds
                    ):
                        break
        finally:
            if on_level is not None:
                on_level(0.0)

        if cancel_event.is_set() or not collected:
            return None

        audio = np.concatenate(collected).astype(np.float32) / 32768.0
        peak = float(np.max(np.abs(audio)))
        if 0.005 < peak < 0.85:
            gain = min(12.0, 0.88 / peak)
            audio = audio * gain
        audio = np.clip(audio, -1.0, 1.0)

        # Pad 160 ms silence on both edges so STT never trims boundary syllables.
        pad = np.zeros(int(self._sample_rate * 0.16), dtype=np.float32)
        return np.concatenate([pad, audio, pad])


class GoogleSpeechTranscriber:
    """Fast free Google Web Speech recognizer (great for Indian English en-IN)."""

    def __init__(
        self,
        language: str = "en-IN",
        timeout: float = 4.0,
        recognizer_override: Any = None,
    ) -> None:
        self._language = language
        self._timeout = timeout
        self._recognizer = recognizer_override

    def _ensure_recognizer(self) -> Any:
        if self._recognizer is None:
            import speech_recognition as sr

            rec = sr.Recognizer()
            rec.operation_timeout = self._timeout
            self._recognizer = rec
        return self._recognizer

    def transcribe(self, audio_f32: np.ndarray) -> str:
        if audio_f32.size == 0:
            return ""
        import speech_recognition as sr

        rec = self._ensure_recognizer()
        pcm_int16 = (np.clip(audio_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
        audio_data = sr.AudioData(pcm_int16.tobytes(), 16000, 2)
        try:
            text = rec.recognize_google(audio_data, language=self._language)
            return str(text).strip()
        except sr.UnknownValueError:
            return ""


class WhisperTranscriber:
    """Lazy-loading local faster-whisper CPU transcriber (offline-first)."""

    def __init__(self, config: STTConfig, model_override: Any = None) -> None:
        self._config = config
        self._model = model_override
        self._lock = threading.Lock()

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                logger.info(
                    "Loading faster-whisper model '%s' (%s, CPU)...",
                    self._config.model,
                    self._config.compute_type,
                )
                try:
                    self._model = WhisperModel(
                        self._config.model,
                        device="cpu",
                        compute_type=self._config.compute_type,
                        local_files_only=True,
                    )
                except Exception:
                    logger.info(
                        "Local cache miss for '%s'; downloading from Hugging Face...",
                        self._config.model,
                    )
                    self._model = WhisperModel(
                        self._config.model,
                        device="cpu",
                        compute_type=self._config.compute_type,
                        local_files_only=False,
                    )
        return self._model

    def warmup(self) -> None:
        self._ensure_model()

    def transcribe(self, audio_f32: np.ndarray) -> str:
        if audio_f32.size == 0:
            return ""
        model = self._ensure_model()
        prompt = self._config.initial_prompt.strip() or None
        segments, _info = model.transcribe(
            audio_f32,
            language="en",
            beam_size=int(self._config.beam_size),
            vad_filter=False,
            initial_prompt=prompt,
            condition_on_previous_text=False,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
        return text.strip()


class HybridTranscriber:
    """Uses Google Speech (en-IN) primary with automatic local Whisper fallback."""

    def __init__(
        self,
        config: STTConfig,
        google: GoogleSpeechTranscriber | None = None,
        whisper: WhisperTranscriber | None = None,
    ) -> None:
        self._config = config
        self._google = google or GoogleSpeechTranscriber(
            language=config.language,
            timeout=config.google_timeout_seconds,
        )
        self._whisper = whisper or WhisperTranscriber(config)

    def warmup(self) -> None:
        if self._config.engine.lower() in ("whisper", "hybrid"):
            self._whisper.warmup()

    def transcribe(self, audio_f32: np.ndarray) -> str:
        if audio_f32.size == 0:
            return ""
        engine = self._config.engine.lower()
        if engine == "whisper":
            text = self._whisper.transcribe(audio_f32)
            logger.info("STT (whisper): %r", text)
            return text

        if engine == "google":
            try:
                text = self._google.transcribe(audio_f32)
                logger.info("STT (google): %r", text)
                return text
            except Exception as exc:
                logger.warning("Google STT failed (%s).", exc)
                return ""

        # Default: hybrid (Google primary -> local Whisper offline fallback)
        try:
            text = self._google.transcribe(audio_f32)
            logger.info("STT (google/%s): %r", self._config.language, text)
            return text
        except Exception as exc:
            logger.warning("Google STT unavailable (%s); falling back to local Whisper.", exc)
            text = self._whisper.transcribe(audio_f32)
            logger.info("STT (whisper fallback): %r", text)
            return text
