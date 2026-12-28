"""Gemini API key pool with automatic rate-limit cooldown tracking and rotation."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Mapping

logger = logging.getLogger(__name__)


def _parse_keys(raw_multi: str, raw_single: str) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for part in raw_multi.replace(";", ",").split(","):
        key = part.strip()
        if key and key not in seen:
            seen.add(key)
            ordered.append(key)
    single = raw_single.strip()
    if single and single not in seen:
        ordered.insert(0, single)
    return ordered


class GeminiKeyPool:
    """Thread-safe pool of Gemini API keys with cooldown-based rotation (never logs keys)."""

    def __init__(
        self,
        keys: list[str] | None = None,
        *,
        default_cooldown_seconds: float = 90.0,
    ) -> None:
        self._lock = threading.Lock()
        cleaned: list[str] = []
        seen: set[str] = set()
        for k in keys or []:
            val = str(k or "").strip()
            if val and val not in seen:
                seen.add(val)
                cleaned.append(val)
        self._keys = cleaned
        self._index = 0
        self._cooldown_until: dict[int, float] = {}
        self._default_cooldown = max(5.0, float(default_cooldown_seconds))

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        default_cooldown_seconds: float = 90.0,
    ) -> "GeminiKeyPool":
        src = os.environ if env is None else env
        keys = _parse_keys(
            src.get("GEMINI_API_KEYS", ""),
            src.get("GEMINI_API_KEY", ""),
        )
        return cls(keys=keys, default_cooldown_seconds=default_cooldown_seconds)

    @property
    def key_count(self) -> int:
        with self._lock:
            return len(self._keys)

    @property
    def active_key(self) -> str:
        with self._lock:
            if not self._keys:
                return ""
            return self._keys[self._index]

    def mark_rate_limited(
        self,
        key: str | None = None,
        cooldown_seconds: float | None = None,
        now: float | None = None,
    ) -> None:
        ts = time.monotonic() if now is None else float(now)
        cd = (
            self._default_cooldown
            if cooldown_seconds is None
            else max(1.0, float(cooldown_seconds))
        )
        with self._lock:
            if not self._keys:
                return
            target_idx: int | None = None
            if key:
                for idx, candidate in enumerate(self._keys):
                    if candidate == key:
                        target_idx = idx
                        break
            if target_idx is None:
                target_idx = self._index
            self._cooldown_until[target_idx] = ts + cd
            logger.info(
                "Gemini key slot #%d marked rate-limited for %.0fs (%d total key(s)).",
                target_idx + 1,
                cd,
                len(self._keys),
            )

    def next_available_key(self, now: float | None = None) -> str | None:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if not self._keys:
                return None
            total = len(self._keys)
            for offset in range(1, total + 1):
                idx = (self._index + offset) % total
                if ts >= self._cooldown_until.get(idx, 0.0):
                    self._index = idx
                    return self._keys[idx]
            return None

    def has_available_key(self, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if not self._keys:
                return False
            return any(
                ts >= self._cooldown_until.get(idx, 0.0)
                for idx in range(len(self._keys))
            )

    def seconds_until_ready(self, now: float | None = None) -> float:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if not self._keys:
                return 0.0
            remaining = [
                max(0.0, self._cooldown_until.get(idx, 0.0) - ts)
                for idx in range(len(self._keys))
            ]
            return min(remaining)
