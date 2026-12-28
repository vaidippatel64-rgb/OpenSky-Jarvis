"""Persistent microphone stream with WASAPI auto-selection and 16 kHz resampling."""

from __future__ import annotations

import collections
import logging
import math
import queue
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_HOST_API_PRIORITY: dict[str, int] = {
    "windows wasapi": 3,
    "windows directsound": 2,
    "mme": 1,
}

_EXCLUDED_NAME_TOKENS = (
    "microsoft sound mapper",
    "primary sound capture driver",
    "stereo mix",
    "pc speaker",
)


def compute_rms(frame_int16: np.ndarray) -> float:
    """Return normalized RMS energy in [0.0, 1.0] for int16 PCM audio."""
    if frame_int16.size == 0:
        return 0.0
    samples = frame_int16.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(samples * samples)))
    return min(1.0, max(0.0, rms))


def resample_to_16k_int16(
    samples_f32: np.ndarray,
    src_rate: int,
    target_samples: int = 1280,
) -> np.ndarray:
    """Resample mono float32 audio at src_rate cleanly to 16 kHz int16."""
    arr = np.asarray(samples_f32, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.zeros(target_samples, dtype=np.int16)

    if int(src_rate) != 16000:
        from scipy.signal import resample_poly

        g = math.gcd(16000, int(src_rate))
        up = 16000 // g
        down = int(src_rate) // g
        arr = resample_poly(arr, up, down).astype(np.float32)

    if target_samples > 0 and arr.size != target_samples:
        if arr.size > target_samples:
            arr = arr[:target_samples]
        else:
            arr = np.pad(arr, (0, target_samples - arr.size), mode="constant")

    clipped = np.clip(arr, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16)


def _normalize_device_name(name: str) -> str:
    return " ".join(name.lower().strip().split())


def list_input_devices() -> list[tuple[int, str]]:
    """Return deduplicated user-facing input microphones preferring WASAPI."""
    try:
        import sounddevice as sd

        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
    except Exception as exc:
        logger.debug("Could not enumerate input devices: %s", exc)
        return []

    # Map canonical key -> (priority, idx, name)
    best: dict[str, tuple[int, int, str]] = {}
    candidates: list[tuple[int, int, str, str]] = []
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        raw_name = str(dev.get("name", "")).strip()
        norm = _normalize_device_name(raw_name)
        if not norm or any(tok in norm for tok in _EXCLUDED_NAME_TOKENS):
            continue
        api_idx = int(dev.get("hostapi", -1))
        api_name = (
            _normalize_device_name(str(hostapis[api_idx].get("name", "")))
            if 0 <= api_idx < len(hostapis)
            else ""
        )
        priority = _HOST_API_PRIORITY.get(api_name, 0)
        if priority == 0:
            # Exclude WDM-KS and unknown raw kernel APIs.
            continue
        candidates.append((priority, idx, raw_name, norm))

    # Process highest-priority (WASAPI) first so full untruncated names win over MME (31-char cap).
    candidates.sort(key=lambda item: (-item[0], item[1]))
    for priority, idx, raw_name, norm in candidates:
        matched_key = None
        for existing_key in best:
            if existing_key == norm or existing_key.startswith(norm) or norm.startswith(existing_key):
                matched_key = existing_key
                break
        if matched_key is None:
            best[norm] = (priority, idx, raw_name)

    return [(idx, name) for _prio, idx, name in best.values()]


def resolve_input_device(
    device_pref: str | int | None,
) -> tuple[int | None, int, str]:
    """Resolve user preference or Windows default to its best host API (preferring WASAPI)."""
    import sounddevice as sd

    devices = sd.query_devices()
    available = list_input_devices()

    if isinstance(device_pref, int):
        if 0 <= device_pref < len(devices):
            info = devices[device_pref]
            return (
                device_pref,
                int(round(float(info.get("default_samplerate", 16000)))),
                str(info.get("name", f"Device {device_pref}")),
            )

    target_name: str | None = None
    if isinstance(device_pref, str) and device_pref.strip():
        target_name = _normalize_device_name(device_pref)
    else:
        default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
        if isinstance(default_in, int) and 0 <= default_in < len(devices):
            target_name = _normalize_device_name(str(devices[default_in].get("name", "")))

    if target_name:
        for idx, name in available:
            norm = _normalize_device_name(name)
            if norm == target_name:
                sr = int(round(float(devices[idx].get("default_samplerate", 16000))))
                return idx, sr, name
        for idx, name in available:
            norm = _normalize_device_name(name)
            if norm.startswith(target_name) or target_name.startswith(norm) or target_name in norm:
                sr = int(round(float(devices[idx].get("default_samplerate", 16000))))
                return idx, sr, name

    if available:
        idx, name = available[0]
        sr = int(round(float(devices[idx].get("default_samplerate", 16000))))
        return idx, sr, name

    return None, 16000, "System Default"


class MicStream:
    """Wraps one persistent PortAudio InputStream delivering 16 kHz int16 frames."""

    def __init__(
        self,
        sample_rate: int = 16000,
        block_size: int = 1280,
        preroll_blocks: int = 18,
        max_queue_size: int = 128,
        device: str | int | None = None,
        on_level: Callable[[float], None] | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.block_size = block_size
        self._device_pref = device
        self._native_rate = sample_rate
        self._active_device_name = "System Default"
        self._preroll: collections.deque[np.ndarray] = collections.deque(
            maxlen=preroll_blocks
        )
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_queue_size)
        self._gated = threading.Event()
        self._lock = threading.Lock()
        self._stream: Any = None
        self._on_level = on_level

    @property
    def active_device_name(self) -> str:
        return self._active_device_name

    def _callback(
        self, indata: np.ndarray, frames: int, time_info: Any, status: Any
    ) -> None:
        if status:
            logger.debug("Mic stream status: %s", status)
        if self._gated.is_set():
            return
        if indata.dtype == np.int16:
            frame = np.asarray(indata[:, 0], dtype=np.int16).copy()
        else:
            raw_f32 = np.asarray(indata[:, 0], dtype=np.float32)
            frame = resample_to_16k_int16(
                raw_f32, self._native_rate, target_samples=self.block_size
            )
        with self._lock:
            self._preroll.append(frame)
        try:
            self._queue.put_nowait(frame)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(frame)
            except (queue.Empty, queue.Full):
                pass
        if self._on_level is not None:
            try:
                self._on_level(compute_rms(frame))
            except Exception:
                pass

    def start(self) -> None:
        if self._stream is not None:
            return
        import sounddevice as sd

        try:
            dev_idx, native_sr, label = resolve_input_device(self._device_pref)
            native_block = max(1, int(round(native_sr * (self.block_size / self.sample_rate))))
            self._native_rate = native_sr
            self._active_device_name = label
            self._stream = sd.InputStream(
                device=dev_idx,
                samplerate=native_sr,
                channels=1,
                dtype="float32",
                blocksize=native_block,
                callback=self._callback,
            )
            self._stream.start()
            logger.info(
                "Microphone stream started: %s (%dHz -> 16000Hz).",
                label,
                native_sr,
            )
        except Exception as exc:
            logger.warning(
                "Preferred mic stream failed (%s); falling back to default 16kHz stream.",
                exc,
            )
            self._native_rate = self.sample_rate
            self._active_device_name = "System Default"
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=self.block_size,
                callback=self._callback,
            )
            self._stream.start()
            logger.info(
                "Microphone stream started: System Default (%dHz, block=%d).",
                self.sample_rate,
                self.block_size,
            )

    def stop(self) -> None:
        if self._stream is None:
            return
        try:
            self._stream.stop()
            self._stream.close()
        except Exception as exc:
            logger.debug("Error closing mic stream: %s", exc)
        finally:
            self._stream = None

    def switch_device(self, device: str | int | None) -> str:
        """Reopen the mic stream on a different input device cleanly."""
        was_gated = self._gated.is_set()
        self.stop()
        self.clear_queue()
        with self._lock:
            self._preroll.clear()
        self._device_pref = device
        self.start()
        self.set_gated(was_gated)
        return self._active_device_name

    def set_gated(self, gated: bool) -> None:
        """When True, incoming frames are dropped to prevent speaker echo."""
        if gated:
            self._gated.set()
            with self._lock:
                self._preroll.clear()
            self.clear_queue()
        else:
            self._gated.clear()

    def is_gated(self) -> bool:
        return self._gated.is_set()

    def get_preroll(self) -> list[np.ndarray]:
        with self._lock:
            return list(self._preroll)

    def read_frame(self, timeout: float = 0.1) -> np.ndarray | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def clear_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
