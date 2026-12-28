"""AI Lecture & Meeting Note-Taker using Windows WASAPI loopback audio."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from jarvis.audio.mic import resample_to_16k_int16

logger = logging.getLogger(__name__)

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(title: str) -> str:
    slug = _SLUG_RE.sub("-", (title or "lecture").strip().lower()).strip("-")
    return slug[:40] or "lecture"


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    for attempt in range(5):
        try:
            tmp.write_text(content, encoding="utf-8")
            import os

            os.replace(tmp, path)
            return
        except OSError:
            if attempt == 4:
                path.write_text(content, encoding="utf-8")
                tmp.unlink(missing_ok=True)
                return
            time.sleep(0.05 * (attempt + 1))


class LectureRecorder:
    """Captures WASAPI loopback system audio in chunks and saves timestamped Markdown notes."""

    def __init__(
        self,
        output_dir: Path,
        *,
        chunk_seconds: float = 20.0,
        transcribe_fn: Callable[[np.ndarray], str] | None = None,
    ) -> None:
        self._out_dir = Path(output_dir)
        self._chunk_seconds = max(2.0, float(chunk_seconds))
        self._transcribe_fn = transcribe_fn
        self._whisper_model: Any = None

        self._lock = threading.Lock()
        self._recording = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._title = ""
        self._started_at = ""
        self._segments: list[tuple[str, str]] = []
        self._last_saved_path: Path | None = None
        self._error = ""

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "recording": self._recording,
                "title": self._title,
                "started_at": self._started_at,
                "segments": len(self._segments),
                "last_saved_path": str(self._last_saved_path) if self._last_saved_path else "",
                "error": self._error,
            }

    def _transcribe_chunk(self, audio_f32: np.ndarray) -> str:
        if self._transcribe_fn is not None:
            return (self._transcribe_fn(audio_f32) or "").strip()
        try:
            if self._whisper_model is None:
                from faster_whisper import WhisperModel

                self._whisper_model = WhisperModel("base.en", compute_type="int8")
            segs, _info = self._whisper_model.transcribe(audio_f32, beam_size=1, vad_filter=True)
            return " ".join(s.text.strip() for s in segs if s.text.strip())
        except Exception as exc:
            logger.debug("Lecture chunk transcription skipped: %s", exc)
            return ""

    def append_audio_chunk(self, pcm_int16: np.ndarray, sample_rate: int = 16000) -> str:
        """Process one audio chunk directly (useful for testing or offline ingestion)."""
        if pcm_int16.size == 0:
            return ""
        resampled = (
            resample_to_16k_int16(pcm_int16, sample_rate)
            if sample_rate != 16000
            else pcm_int16.astype(np.int16, copy=False)
        )
        audio_f32 = resampled.astype(np.float32) / 32768.0
        text = self._transcribe_chunk(audio_f32)
        if text:
            stamp = datetime.now().strftime("%H:%M:%S")
            with self._lock:
                self._segments.append((stamp, text))
        return text

    def start(self, title: str = "Lecture Notes") -> tuple[bool, str]:
        with self._lock:
            if self._recording:
                return (True, f"Already recording '{self._title}', sir.")
            self._title = (title or "Lecture Notes").strip()[:80]
            self._started_at = datetime.now().isoformat(timespec="seconds")
            self._segments = []
            self._error = ""
            self._stop_event.clear()
            self._recording = True
            self._thread = threading.Thread(
                target=self._record_loop, name="JarvisLectureLoopback", daemon=True
            )
            self._thread.start()
        return (True, f"Started recording lecture '{self._title}', sir.")

    def stop(self) -> tuple[bool, Path | None, dict[str, Any]]:
        self._stop_event.set()
        with self._lock:
            thread = self._thread
            self._thread = None
            was_recording = self._recording
        if thread is not None:
            thread.join(timeout=3.0)
        with self._lock:
            self._recording = False
            title = self._title or "lecture"
            started = self._started_at or datetime.now().isoformat(timespec="seconds")
            segments = list(self._segments)
        if not was_recording and not segments:
            return (False, None, {"error": "not_recording"})

        dt = datetime.now()
        filename = f"{dt.strftime('%Y-%m-%d_%H%M')}_{_slugify(title)}.md"
        path = self._out_dir / filename
        summary_lines = [txt for _ts, txt in segments[:3]]
        summary = " ".join(summary_lines)[:400] if summary_lines else "No speech detected in loopback audio."
        md_lines = [
            f"# {title}",
            "",
            f"- **Started:** {started}",
            f"- **Ended:** {dt.isoformat(timespec='seconds')}",
            f"- **Segments captured:** {len(segments)}",
            "",
            "## Quick Summary",
            summary,
            "",
            "## Timestamped Transcript",
        ]
        if segments:
            for ts, txt in segments:
                md_lines.append(f"- **[{ts}]** {txt}")
        else:
            md_lines.append("_No audible speech captured._")
        md_lines.append("")
        _write_text_atomic(path, "\n".join(md_lines))
        with self._lock:
            self._last_saved_path = path
        return (True, path, {"path": str(path), "title": title, "segments": len(segments), "summary": summary})

    def list_notes(self, limit: int = 12) -> list[dict[str, str]]:
        if not self._out_dir.exists():
            return []
        files = sorted(self._out_dir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
        return [{"name": p.name, "path": str(p)} for p in files[: max(1, int(limit))]]

    def read_note(self, query: str) -> tuple[Path | None, str]:
        if not self._out_dir.exists():
            return (None, "")
        files = sorted(self._out_dir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not files:
            return (None, "")
        needle = (query or "").strip().lower()
        target = files[0]
        if needle:
            for f in files:
                if needle in f.name.lower():
                    target = f
                    break
        return (target, target.read_text(encoding="utf-8", errors="replace")[:4000])

    def _record_loop(self) -> None:
        try:
            import pyaudiowpatch as pyaudio
        except Exception as exc:
            with self._lock:
                self._error = f"PyAudioWPatch unavailable: {exc}"
            logger.warning("Lecture loopback unavailable: %s", exc)
            return

        pa = None
        stream = None
        try:
            pa = pyaudio.PyAudio()
            loopback = pa.get_default_wasapi_loopback()
            rate = int(loopback.get("defaultSampleRate", 48000))
            channels = max(1, int(loopback.get("maxInputChannels", 2)))
            frames_per_buffer = 1024
            stream = pa.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=rate,
                frames_per_buffer=frames_per_buffer,
                input=True,
                input_device_index=int(loopback["index"]),
            )
            buf: list[np.ndarray] = []
            buf_samples = 0
            chunk_target = int(rate * self._chunk_seconds)
            while not self._stop_event.is_set():
                raw = stream.read(frames_per_buffer, exception_on_overflow=False)
                arr = np.frombuffer(raw, dtype=np.int16)
                if channels > 1:
                    arr = arr.reshape(-1, channels).mean(axis=1).astype(np.int16)
                buf.append(arr)
                buf_samples += arr.size
                if buf_samples >= chunk_target:
                    merged = np.concatenate(buf)
                    buf.clear()
                    buf_samples = 0
                    self.append_audio_chunk(merged, sample_rate=rate)
            if buf:
                self.append_audio_chunk(np.concatenate(buf), sample_rate=rate)
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
            logger.warning("WASAPI loopback recording stopped with error: %s", exc)
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            if pa is not None:
                try:
                    pa.terminate()
                except Exception:
                    pass
