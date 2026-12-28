"""Face presence & anti-snooper privacy shield using shared CameraHub (RAM-only, OFF by default)."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from jarvis.vision.camera_hub import CameraHub

logger = logging.getLogger(__name__)


class FaceShieldService:
    """Detects snooper (>=2 faces) and away/return presence strictly in RAM."""

    def __init__(
        self,
        camera_hub: CameraHub,
        *,
        away_pause_seconds: float = 120.0,
        snooper_frames: int = 2,
        snooper_cooldown_seconds: float = 20.0,
        auto_lock_on_snooper: bool = False,
        detect_faces_fn: Callable[[Any], int] | None = None,
        on_snooper: Callable[[int], None] | None = None,
        on_away: Callable[[], None] | None = None,
        on_return: Callable[[], None] | None = None,
        lock_fn: Callable[[], None] | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._hub = camera_hub
        self._away_seconds = max(5.0, float(away_pause_seconds))
        self._snooper_frames = max(1, int(snooper_frames))
        self._snooper_cooldown = max(5.0, float(snooper_cooldown_seconds))
        self._auto_lock = bool(auto_lock_on_snooper)
        self._detect_fn = detect_faces_fn
        self._on_snooper = on_snooper
        self._on_away = on_away
        self._on_return = on_return
        self._lock_fn = lock_fn
        self._clock = clock_fn

        self._lock = threading.Lock()
        self._enabled = False
        self._cascade: Any = None
        self._last_face_ts = 0.0
        self._is_away = False
        self._snooper_streak = 0
        self._last_snooper_ts = 0.0
        self._last_face_count = 0

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> bool:
        target = bool(enabled)
        with self._lock:
            self._enabled = target
            self._snooper_streak = 0
            self._is_away = False
            self._last_face_ts = self._clock() if target else 0.0
        if target:
            self._hub.subscribe("face_shield", self.process_frame)
        else:
            self._hub.unsubscribe("face_shield")
        logger.info("Face presence & anti-snooper shield set to %s.", target)
        return target

    def _count_faces(self, frame: Any) -> int:
        if self._detect_fn is not None:
            return max(0, int(self._detect_fn(frame)))
        try:
            import cv2

            if self._cascade is None:
                xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                self._cascade = cv2.CascadeClassifier(xml)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self._cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(48, 48))
            return len(faces)
        except Exception as exc:
            logger.debug("Face detection skipped: %s", exc)
            return 1

    def process_frame(self, frame: Any) -> str | None:
        count = self._count_faces(frame)
        now = self._clock()
        event: str | None = None

        with self._lock:
            self._last_face_count = count
            if self._last_face_ts == 0.0:
                self._last_face_ts = now

            if count >= 2:
                self._last_face_ts = now
                self._snooper_streak += 1
                if self._snooper_streak >= self._snooper_frames and (now - self._last_snooper_ts) >= self._snooper_cooldown:
                    self._last_snooper_ts = now
                    self._snooper_streak = 0
                    event = "snooper"
            elif count == 1:
                self._snooper_streak = 0
                self._last_face_ts = now
                if self._is_away:
                    self._is_away = False
                    event = "return"
            else:
                self._snooper_streak = 0
                if not self._is_away and (now - self._last_face_ts) >= self._away_seconds:
                    self._is_away = True
                    event = "away"

        if event == "snooper":
            if self._auto_lock and self._lock_fn is not None:
                try:
                    self._lock_fn()
                except Exception:
                    pass
            if self._on_snooper is not None:
                try:
                    self._on_snooper(count)
                except Exception:
                    pass
        elif event == "away" and self._on_away is not None:
            try:
                self._on_away()
            except Exception:
                pass
        elif event == "return" and self._on_return is not None:
            try:
                self._on_return()
            except Exception:
                pass
        return event

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self._enabled,
                "faces": self._last_face_count,
                "away": self._is_away,
                "auto_lock_on_snooper": self._auto_lock,
            }
