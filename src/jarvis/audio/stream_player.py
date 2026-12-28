"""Low-latency interruptible 24 kHz PCM streaming audio player for Gemini Live."""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class StreamingAudioPlayer:
    """Plays 24 kHz mono int16 PCM chunks with instant (<20 ms) clear/barge-in."""

    def __init__(
        self,
        sample_rate: int = 24000,
        chunk_ms: int = 25,
        on_level: Callable[[float], None] | None = None,
        output_writer: Callable[[np.ndarray, int], None] | None = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self._chunk_samples = max(1, int(self.sample_rate * (chunk_ms / 1000.0)))
        self._on_level = on_level
        self._output_writer = output_writer
        self._queue: queue.Queue[tuple[int, bytes] | None] = queue.Queue()
        self._epoch = 0
        self._remainder = b""
        self._remainder_epoch = 0
        self._lock = threading.Lock()
        self._muted = False
        self._playing = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing.is_set() or not self._queue.empty()

    @property
    def muted(self) -> bool:
        with self._lock:
            return self._muted

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)
        if muted:
            self.clear()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name="JarvisStreamPlayer", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 1.5) -> None:
        self._stop_event.set()
        self.clear()
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def enqueue(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes:
            return
        with self._lock:
            if self._muted:
                return
            self._queue.put((self._epoch, pcm_bytes))

    def clear(self) -> None:
        """Immediately discard queued audio and reset orb level (mid-sentence interrupt)."""
        with self._lock:
            self._epoch += 1
            self._remainder = b""
            self._remainder_epoch = self._epoch
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            self._playing.clear()
        if self._on_level is not None:
            try:
                self._on_level(0.0)
            except Exception:
                pass

    def _emit_level(self, chunk_int16: np.ndarray) -> None:
        if self._on_level is None or chunk_int16.size == 0:
            return
        samples = chunk_int16.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples)))
        try:
            self._on_level(min(1.0, rms * 4.5))
        except Exception:
            pass

    def _write_pcm(self, epoch: int, pcm_bytes: bytes, stream: Any) -> None:
        with self._lock:
            if epoch != self._epoch or self._muted:
                return
            if self._remainder_epoch == epoch and self._remainder:
                pcm_bytes = self._remainder + pcm_bytes
                self._remainder = b""
            if len(pcm_bytes) % 2 != 0:
                self._remainder = pcm_bytes[-1:]
                self._remainder_epoch = epoch
                pcm_bytes = pcm_bytes[:-1]
        if not pcm_bytes:
            return
        samples = np.frombuffer(pcm_bytes, dtype=np.int16)
        for start in range(0, samples.size, self._chunk_samples):
            if self._stop_event.is_set():
                return
            with self._lock:
                if epoch != self._epoch or self._muted:
                    return
                self._playing.set()
            chunk = samples[start : start + self._chunk_samples]
            self._emit_level(chunk)
            if self._output_writer is not None:
                self._output_writer(chunk, self.sample_rate)
            else:
                stream.write(chunk.reshape(-1, 1))

    def _run(self) -> None:
        stream = None
        try:
            if self._output_writer is None:
                import sounddevice as sd

                stream = sd.OutputStream(
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="int16",
                    blocksize=self._chunk_samples,
                )
                stream.start()

            while not self._stop_event.is_set():
                try:
                    item = self._queue.get(timeout=0.05)
                except queue.Empty:
                    if self._playing.is_set():
                        self._playing.clear()
                        if self._on_level is not None:
                            try:
                                self._on_level(0.0)
                            except Exception:
                                pass
                    continue

                if item is None:
                    break
                epoch, pcm_bytes = item
                with self._lock:
                    if epoch != self._epoch or self._muted:
                        continue
                self._write_pcm(epoch, pcm_bytes, stream)
        except Exception as exc:
            logger.warning("Streaming audio player error: %s", exc)
        finally:
            self._playing.clear()
            if self._on_level is not None:
                try:
                    self._on_level(0.0)
                except Exception:
                    pass
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
