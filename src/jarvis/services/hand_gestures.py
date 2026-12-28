"""Iron Man Hand Gesture classifier and CameraHub subscriber (OFF by default)."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from jarvis.vision.camera_hub import CameraHub

logger = logging.getLogger(__name__)


def _pt_xy(lm: Any) -> tuple[float, float]:
    if isinstance(lm, dict):
        return (float(lm["x"]), float(lm["y"]))
    if hasattr(lm, "x") and hasattr(lm, "y"):
        return (float(lm.x), float(lm.y))
    return (float(lm[0]), float(lm[1]))


def classify_hand_landmarks(landmarks: list[Any]) -> str | None:
    """Classify 21 normalized hand landmarks into open_palm, thumbs_up, thumbs_down, peace, or pinch."""
    if not landmarks or len(landmarks) < 21:
        return None
    pts = [_pt_xy(p) for p in landmarks[:21]]
    wrist = pts[0]
    thumb_tip, thumb_ip, thumb_mcp = pts[4], pts[3], pts[2]
    idx_tip, idx_pip = pts[8], pts[6]
    mid_tip, mid_pip = pts[12], pts[10]
    ring_tip, ring_pip = pts[16], pts[14]
    pinky_tip, pinky_pip = pts[20], pts[18]

    def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    # Finger extended check (tip significantly farther from wrist than PIP joint).
    idx_up = _dist(idx_tip, wrist) > _dist(idx_pip, wrist) * 1.12
    mid_up = _dist(mid_tip, wrist) > _dist(mid_pip, wrist) * 1.12
    ring_up = _dist(ring_tip, wrist) > _dist(ring_pip, wrist) * 1.12
    pinky_up = _dist(pinky_tip, wrist) > _dist(pinky_pip, wrist) * 1.12
    hand_scale = max(0.05, _dist(pts[9], wrist))

    # Pinch: thumb tip and index tip close together.
    if _dist(thumb_tip, idx_tip) < hand_scale * 0.28 and (mid_up or ring_up):
        return "pinch"

    # Open palm: all 4 fingers extended.
    if idx_up and mid_up and ring_up and pinky_up:
        return "open_palm"

    # Peace: index + middle extended, ring + pinky curled.
    if idx_up and mid_up and not ring_up and not pinky_up:
        return "peace"

    # Thumbs up / down: fingers curled and thumb clearly vertical above/below MCP.
    if not idx_up and not mid_up and not ring_up and not pinky_up:
        dy = thumb_tip[1] - thumb_mcp[1]
        if abs(dy) > hand_scale * 0.35 and abs(thumb_tip[1] - thumb_ip[1]) > 0.01:
            return "thumbs_up" if dy < 0 else "thumbs_down"

    return None


class HandGestureService:
    """Subscribes to CameraHub when enabled, with 3-frame stability hold + 1.2s cooldown."""

    def __init__(
        self,
        camera_hub: CameraHub,
        *,
        on_gesture: Callable[[str], None] | None = None,
        detect_landmarks_fn: Callable[[Any], list[Any] | None] | None = None,
        model_path: str | Path = "models/mediapipe/hand_landmarker.task",
        stability_frames: int = 3,
        cooldown_seconds: float = 1.2,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._hub = camera_hub
        self._on_gesture = on_gesture
        self._detect_fn = detect_landmarks_fn
        self._model_path = Path(model_path)
        self._stability = max(1, int(stability_frames))
        self._cooldown = max(0.2, float(cooldown_seconds))
        self._clock = clock_fn

        self._lock = threading.Lock()
        self._enabled = False
        self._candidate = ""
        self._streak = 0
        self._last_fired_ts = 0.0
        self._last_gesture = ""
        self._mp_detector: Any = None
        self._mp_mode: str = ""

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> bool:
        target = bool(enabled)
        with self._lock:
            self._enabled = target
            self._candidate = ""
            self._streak = 0
        if target:
            self._hub.subscribe("hand_gestures", self.process_frame)
        else:
            self._hub.unsubscribe("hand_gestures")
            self._close_detector()
        logger.info("Hand gestures set to %s.", target)
        return target

    def _close_detector(self) -> None:
        det = self._mp_detector
        self._mp_detector = None
        self._mp_mode = ""
        if det is not None and hasattr(det, "close"):
            try:
                det.close()
            except Exception:
                pass

    def _detect_landmarks(self, frame: Any) -> list[Any] | None:
        if self._detect_fn is not None:
            return self._detect_fn(frame)
        try:
            import cv2
            import mediapipe as mp

            if self._mp_detector is None:
                if hasattr(mp, "tasks") and self._model_path.exists():
                    from mediapipe.tasks import python as mp_py
                    from mediapipe.tasks.python import vision

                    opts = vision.HandLandmarkerOptions(
                        base_options=mp_py.BaseOptions(model_asset_path=str(self._model_path)),
                        num_hands=1,
                        min_hand_detection_confidence=0.5,
                        min_hand_presence_confidence=0.5,
                        min_tracking_confidence=0.5,
                    )
                    self._mp_detector = vision.HandLandmarker.create_from_options(opts)
                    self._mp_mode = "tasks"
                elif hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
                    self._mp_detector = mp.solutions.hands.Hands(
                        static_image_mode=False,
                        max_num_hands=1,
                        min_detection_confidence=0.6,
                    )
                    self._mp_mode = "solutions"
                else:
                    return None
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if self._mp_mode == "tasks":
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = self._mp_detector.detect(mp_img)
                if getattr(res, "hand_landmarks", None):
                    return list(res.hand_landmarks[0])
            elif self._mp_mode == "solutions":
                res = self._mp_detector.process(rgb)
                if res.multi_hand_landmarks:
                    return list(res.multi_hand_landmarks[0].landmark)
        except Exception as exc:
            logger.debug("MediaPipe hand detection skipped: %s", exc)
        return None

    def process_frame(self, frame: Any) -> str | None:
        landmarks = self._detect_landmarks(frame)
        gesture = classify_hand_landmarks(landmarks) if landmarks else None
        if not gesture:
            with self._lock:
                self._candidate = ""
                self._streak = 0
            return None

        now = self._clock()
        fire = False
        with self._lock:
            if gesture == self._candidate:
                self._streak += 1
            else:
                self._candidate = gesture
                self._streak = 1
            if self._streak >= self._stability and (now - self._last_fired_ts) >= self._cooldown:
                self._last_fired_ts = now
                self._last_gesture = gesture
                self._streak = 0
                fire = True

        if fire and self._on_gesture is not None:
            try:
                self._on_gesture(gesture)
            except Exception as exc:
                logger.debug("Gesture callback error: %s", exc)
        return gesture if fire else None

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {"enabled": self._enabled, "last_gesture": self._last_gesture}
