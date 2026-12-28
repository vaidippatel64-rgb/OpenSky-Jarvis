"""Shared state enums and immutable event snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class AssistantState(Enum):
    IDLE = "idle"
    LISTENING = "listening"
    FOLLOWUP = "followup"
    THINKING = "thinking"
    SPEAKING = "speaking"
    PAUSED = "paused"
    ERROR = "error"


@dataclass(frozen=True)
class PendingConfirmation:
    command_name: str
    args: dict[str, Any]
    prompt: str
    expires_at: float


@dataclass(frozen=True)
class StateSnapshot:
    state: AssistantState
    generation: int
    pending_confirmation: PendingConfirmation | None = None
    muted: bool = False
    followup_deadline: float | None = None
