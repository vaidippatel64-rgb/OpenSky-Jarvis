"""Local ONNX wake-word detection using openWakeWord ('hey_jarvis')."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from jarvis.config import WakeWordConfig

logger = logging.getLogger(__name__)


def _normalize_model_name(name: str) -> str:
    """Map versioned names like 'hey_jarvis_v0.1' to openwakeword's registry key."""
    cleaned = name.strip()
    if cleaned == "hey_jarvis_v0.1":
        return "hey_jarvis"
    return cleaned


class WakeWordDetector:
    """Wraps openWakeWord ONNX inference with threshold, cooldown, and reset."""

    def __init__(
        self,
        config: WakeWordConfig,
        model_override: Any = None,
    ) -> None:
        self._config = config
        self._last_trigger = -1e9
        if model_override is not None:
            self._model = model_override
        else:
            self._model = self._load_model(
                config.model,
                extra_models=list(getattr(config, "extra_models", None) or []),
            )

    @staticmethod
    def _load_model(model_name: str, extra_models: list[str] | None = None) -> Any:
        from pathlib import Path

        import openwakeword
        from openwakeword.model import Model

        key = _normalize_model_name(model_name)
        known_keys = set(getattr(openwakeword, "MODELS", {}).keys())
        target = key if (key in known_keys or model_name not in known_keys) else model_name
        targets = [target]
        for extra in extra_models or []:
            p = Path(str(extra))
            if p.exists() and p.is_file():
                targets.append(str(p))
        logger.info("Loading openWakeWord ONNX model(s): %s...", targets)
        return Model(wakeword_models=targets, inference_framework="onnx")

    def reset(self) -> None:
        try:
            self._model.reset()
        except Exception as exc:
            logger.debug("Wake-word reset warning: %s", exc)

    def process_frame(
        self,
        frame_int16: np.ndarray,
        now: float | None = None,
    ) -> bool:
        """Feed one 16 kHz int16 frame (1280 samples); return True on wake trigger."""
        current = time.monotonic() if now is None else now
        if (current - self._last_trigger) < self._config.cooldown_seconds:
            return False

        predictions = self._model.predict(frame_int16)
        if not predictions:
            return False

        max_score = max(float(v) for v in predictions.values())
        if max_score >= self._config.threshold:
            self._last_trigger = current
            self.reset()
            logger.debug("Wake word score %.3f >= %.3f", max_score, self._config.threshold)
            return True
        return False
