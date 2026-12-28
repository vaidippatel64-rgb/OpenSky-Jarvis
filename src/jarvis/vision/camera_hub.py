"""Single-owner thread-safe webcam broadcaster (zero camera usage when idle)."""

from __future__ import annotations

import io
import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)

logger = logging.getLogger(__name__)


class CameraHub:
    """Ref-counted webcam owner: opens cv2.VideoCapture(0) ONLY while subscribers > 0."""

    def __init__(
        self,
        camera_index: int = 0,
        *,
        fps: float = 12.0,
        frame_source: Callable[[], Any] | None = None,
    ) -> None:
        self._camera_index = int(camera_index)
        self._interval = 1.0 / max(1.0, float(fps))
        self._frame_source = frame_source

        self._lock = threading.Lock()
        self._subscribers: dict[str, Callable[[Any], None]] = {}
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap: Any = None
        self._last_frame: Any = None
        self._last_frame_ts: float = 0.0
        self._open_count = 0
        self._release_count = 0

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    @property
    def open_count(self) -> int:
        with self._lock:
            return self._open_count

    @property
    def release_count(self) -> int:
        with self._lock:
            return self._release_count

    def subscribe(self, name: str, callback: Callable[[Any], None]) -> None:
        with self._lock:
            self._subscribers[name] = callback
            if self._thread is None or not self._thread.is_alive():
                self._stop_event.clear()
                self._open_count += 1
                self._thread = threading.Thread(
                    target=self._loop, name="JarvisCameraHub", daemon=True
                )
                self._thread.start()

    def unsubscribe(self, name: str) -> None:
        thread_to_join: threading.Thread | None = None
        with self._lock:
            self._subscribers.pop(name, None)
            if not self._subscribers and self._thread is not None:
                self._stop_event.set()
                thread_to_join = self._thread
                self._thread = None
                self._release_count += 1
        if thread_to_join is not None and thread_to_join is not threading.current_thread():
            thread_to_join.join(timeout=1.5)

    def stop_all(self) -> None:
        thread_to_join: threading.Thread | None = None
        with self._lock:
            had_thread = self._thread is not None
            self._subscribers.clear()
            if had_thread:
                self._stop_event.set()
                thread_to_join = self._thread
                self._thread = None
                self._release_count += 1
        if thread_to_join is not None and thread_to_join is not threading.current_thread():
            thread_to_join.join(timeout=1.5)

    def _read_frame(self) -> Any:
        if self._frame_source is not None:
            return self._frame_source()
        if self._cap is None:
            import cv2

            cap = cv2.VideoCapture(self._camera_index)
            if not cap.isOpened():
                return None
            self._cap = cap
        ok, frame = self._cap.read()
        return frame if ok else None

    def _release_cap(self) -> None:
        cap = self._cap
        self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def _loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    frame = self._read_frame()
                except Exception as exc:
                    logger.debug("CameraHub frame read error: %s", exc)
                    frame = None
                if frame is not None:
                    with self._lock:
                        self._last_frame = frame
                        self._last_frame_ts = time.monotonic()
                        cbs = list(self._subscribers.values())
                    for cb in cbs:
                        try:
                            cb(frame)
                        except Exception as exc:
                            logger.debug("CameraHub subscriber error: %s", exc)
                self._stop_event.wait(self._interval)
        finally:
            self._release_cap()

    def capture_snapshot_jpeg(self, max_width: int = 960, quality: int = 80) -> bytes:
        """Capture one webcam frame as JPEG, reusing live feed if open or opening/closing cleanly."""
        frame = None
        with self._lock:
            if (
                self._last_frame is not None
                and self._thread is not None
                and self._thread.is_alive()
                and (time.monotonic() - self._last_frame_ts) < 1.5
            ):
                frame = self._last_frame.copy() if hasattr(self._last_frame, "copy") else self._last_frame

        if frame is None:
            if self._frame_source is not None:
                frame = self._frame_source()
            else:
                try:
                    import cv2
                except ImportError:
                    return b""

                cap = cv2.VideoCapture(self._camera_index)
                try:
                    if not cap.isOpened():
                        return b""
                    # Warm up 3 reads so auto-exposure settles on laptop webcams.
                    for _ in range(3):
                        ok, grab = cap.read()
                        if ok and grab is not None:
                            frame = grab
                finally:
                    try:
                        cap.release()
                    except Exception:
                        pass

        if frame is None:
            return b""
        try:
            import numpy as np
            from PIL import Image

            if isinstance(frame, Image.Image):
                img = frame.convert("RGB")
            else:
                arr = np.asarray(frame)
                if arr.ndim == 3 and arr.shape[2] >= 3:
                    arr = np.ascontiguousarray(arr[:, :, 2::-1])
                img = Image.fromarray(arr)
                if img.mode not in ("RGB", "L"):
                    img = img.convert("RGB")
            if max_width > 0 and img.width > max_width:
                ratio = max_width / float(img.width)
                img = img.resize((max_width, max(1, int(round(img.height * ratio)))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=int(quality))
            return buf.getvalue()
        except Exception as exc:
            logger.debug("Webcam JPEG encoding failed: %s", exc)
            return b""


class LookAtCameraPlugin(CommandPlugin):
    """Captures a live webcam frame so Gemini Live can see the user, hands, or physical objects."""

    def __init__(self) -> None:
        self._spec = CommandSpec(
            name="look_at_camera",
            description=(
                "Capture a live photo from the user's webcam so you can see the user, count fingers, "
                "read hand gestures, or inspect physical objects held up to the camera. "
                "ALWAYS call this (not look_at_screen) when asked 'can you see me / my hand / how many fingers?'."
            ),
            risk=RiskLevel.SAFE,
            parameters={},
            examples=["can you see me", "how many fingers am I holding up"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return []

    def execute(self, _args: dict[str, Any]) -> CommandResult:
        return CommandResult(
            success=True,
            spoken_response="Webcam snapshot is only available in Gemini Live mode, sir.",
        )
