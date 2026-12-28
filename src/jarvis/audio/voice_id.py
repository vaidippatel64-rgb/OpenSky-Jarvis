"""100% local speaker verification (Voice ID) powered by sherpa-onnx."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from jarvis.config import VoiceIDConfig

logger = logging.getLogger(__name__)

ENROLLMENT_PROMPTS: tuple[str, str, str] = (
    "Hey Jarvis, open my browser and check the weather today.",
    "Jarvis, lower the volume and pause the music for a moment.",
    "Hey Jarvis, look at my screen and tell me what you see.",
)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return cosine similarity between two 1-D embedding vectors."""
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    if va.size == 0 or vb.size == 0 or va.size != vb.size:
        return 0.0
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return (arr / norm).astype(np.float32)


class VoiceIdentifier:
    """Verifies wake-word audio locally against the owner's enrolled voiceprint."""

    def __init__(
        self,
        config: VoiceIDConfig,
        embed_fn: Callable[[np.ndarray, int], np.ndarray] | None = None,
    ) -> None:
        self._config = config
        self._embed_fn = embed_fn
        self._enabled = bool(config.enabled)
        self._extractor: Any = None
        self._extractor_attempted = False
        self._voiceprint: np.ndarray | None = None
        self._lock = threading.Lock()
        self.reload()

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def threshold(self) -> float:
        return float(self._config.threshold)

    @property
    def is_enrolled(self) -> bool:
        with self._lock:
            return self._voiceprint is not None

    def set_enabled(self, enabled: bool) -> bool:
        with self._lock:
            self._enabled = bool(enabled)
        logger.info("Voice ID enabled set to %s.", enabled)
        return self._enabled

    def reload(self) -> bool:
        """Load or reload owner_voiceprint.npy from disk."""
        vp_path = Path(self._config.voiceprint_path)
        if not vp_path.exists():
            with self._lock:
                self._voiceprint = None
            return False
        try:
            vec = np.load(str(vp_path))
            norm_vec = _l2_normalize(vec)
            with self._lock:
                self._voiceprint = norm_vec
            logger.info("Loaded Voice ID owner voiceprint from %s (dim=%d).", vp_path, norm_vec.size)
            return True
        except Exception as exc:
            logger.warning("Could not load voiceprint %s: %s", vp_path, exc)
            with self._lock:
                self._voiceprint = None
            return False

    def _ensure_extractor(self) -> Any:
        if self._embed_fn is not None:
            return None
        with self._lock:
            if self._extractor is not None:
                return self._extractor
            if self._extractor_attempted:
                return None
            self._extractor_attempted = True

            model_path = Path(self._config.model_path)
            if not model_path.exists():
                logger.warning("Voice ID model not found at %s; speaker verification inactive.", model_path)
                return None
            try:
                import sherpa_onnx

                cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(model_path),
                    num_threads=2,
                    provider="cpu",
                )
                self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
                logger.info("Loaded sherpa-onnx Voice ID model: %s", model_path.name)
            except Exception as exc:
                logger.warning("Failed to initialize sherpa-onnx Voice ID: %s", exc)
                self._extractor = None
            return self._extractor

    def compute_embedding(
        self, audio_f32: np.ndarray, sample_rate: int = 16000
    ) -> np.ndarray:
        """Compute an L2-normalized speaker embedding from mono float32 audio."""
        samples = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
        if self._embed_fn is not None:
            return _l2_normalize(self._embed_fn(samples, int(sample_rate)))

        extractor = self._ensure_extractor()
        if extractor is None:
            raise RuntimeError(
                f"Voice ID model is unavailable at {self._config.model_path}. "
                "Run scripts/setup_models.py first."
            )
        stream = extractor.create_stream()
        stream.accept_waveform(int(sample_rate), samples)
        stream.input_finished()
        if not extractor.is_ready(stream):
            raise RuntimeError("Audio sample is too short to extract a voiceprint.")
        vec = np.asarray(extractor.compute(stream), dtype=np.float32)
        return _l2_normalize(vec)

    def enroll_from_samples(
        self, samples: list[np.ndarray], sample_rate: int = 16000
    ) -> tuple[Path, float]:
        """Build and atomically save the owner voiceprint from enrollment clips."""
        if not samples:
            raise ValueError("At least one voice sample is required for enrollment.")
        embeddings = [self.compute_embedding(clip, sample_rate) for clip in samples]
        mean_vec = _l2_normalize(np.mean(np.stack(embeddings, axis=0), axis=0))

        # Compute mean pairwise self-similarity for user feedback.
        sims: list[float] = []
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                sims.append(cosine_similarity(embeddings[i], embeddings[j]))
        avg_sim = float(np.mean(sims)) if sims else 1.0

        vp_path = Path(self._config.voiceprint_path)
        vp_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = vp_path.with_name(f".{vp_path.stem}.tmp.npy")
        with open(tmp_path, "wb") as fh:
            np.save(fh, mean_vec)
        os.replace(tmp_path, vp_path)

        with self._lock:
            self._voiceprint = mean_vec
        logger.info(
            "Saved owner voiceprint to %s (samples=%d, self_sim=%.3f).",
            vp_path,
            len(samples),
            avg_sim,
        )
        return vp_path, avg_sim

    def verify(
        self, audio_f32: np.ndarray, sample_rate: int = 16000
    ) -> tuple[bool, float]:
        """Verify whether audio matches the enrolled owner voiceprint.

        Fails open (returns True, 1.0) when disabled, not yet enrolled,
        audio is too short (<0.3s), or the embedding model is unavailable.
        """
        with self._lock:
            enabled = self._enabled
            owner = self._voiceprint

        if not enabled or owner is None:
            return (True, 1.0)

        samples = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
        if samples.size < int(sample_rate * 0.3):
            return (True, 1.0)

        try:
            probe = self.compute_embedding(samples, sample_rate)
        except Exception as exc:
            logger.debug("Voice ID verification skipped (%s); allowing wake.", exc)
            return (True, 1.0)

        score = cosine_similarity(probe, owner)
        return (score >= float(self._config.threshold), score)
