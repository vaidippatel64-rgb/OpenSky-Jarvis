"""Thread-safe, Qt-free state machine for Jarvis with generation tokens."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from jarvis.events import AssistantState, PendingConfirmation, StateSnapshot


class AssistantStateMachine:
    """Coordinates voice loop state transitions safely across threads.

    Every wake or interrupt increments a monotonic ``generation`` token so
    stale LLM results, STT transcripts, or follow-up timers cannot corrupt
    a newer interaction.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._lock = threading.RLock()
        self._clock = clock
        self._state = AssistantState.IDLE
        self._generation = 0
        self._pending_confirmation: PendingConfirmation | None = None
        self._muted = False
        self._followup_deadline: float | None = None
        self._listeners: list[Callable[[StateSnapshot], None]] = []

    @property
    def snapshot(self) -> StateSnapshot:
        with self._lock:
            return self._build_snapshot_unlocked()

    @property
    def state(self) -> AssistantState:
        with self._lock:
            return self._state

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def muted(self) -> bool:
        with self._lock:
            return self._muted

    @property
    def pending_confirmation(self) -> PendingConfirmation | None:
        with self._lock:
            return self._pending_confirmation

    def subscribe(self, callback: Callable[[StateSnapshot], None]) -> None:
        with self._lock:
            self._listeners.append(callback)

    def _build_snapshot_unlocked(self) -> StateSnapshot:
        return StateSnapshot(
            state=self._state,
            generation=self._generation,
            pending_confirmation=self._pending_confirmation,
            muted=self._muted,
            followup_deadline=self._followup_deadline,
        )

    def _notify(self, snap: StateSnapshot) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            listener(snap)

    def on_wake(self) -> int:
        with self._lock:
            self._generation += 1
            self._state = AssistantState.LISTENING
            self._followup_deadline = None
            snap = self._build_snapshot_unlocked()
            gen = self._generation
        self._notify(snap)
        return gen

    def on_speech_captured(self, generation: int) -> bool:
        with self._lock:
            if generation != self._generation:
                return False
            if self._state not in (AssistantState.LISTENING, AssistantState.FOLLOWUP):
                return False
            self._state = AssistantState.THINKING
            self._followup_deadline = None
            snap = self._build_snapshot_unlocked()
        self._notify(snap)
        return True

    def on_thinking_done(
        self,
        generation: int,
        will_speak: bool,
        confirmation: PendingConfirmation | None = None,
    ) -> bool:
        with self._lock:
            if generation != self._generation:
                return False
            self._pending_confirmation = confirmation
            self._followup_deadline = None
            self._state = AssistantState.SPEAKING if will_speak else AssistantState.IDLE
            snap = self._build_snapshot_unlocked()
        self._notify(snap)
        return True

    def on_speech_finished(
        self,
        generation: int,
        followup_seconds: float,
        confirm_seconds: float,
    ) -> AssistantState:
        with self._lock:
            if generation != self._generation:
                return self._state
            if self._pending_confirmation is not None and confirm_seconds > 0:
                self._state = AssistantState.FOLLOWUP
                self._followup_deadline = self._clock() + confirm_seconds
            elif followup_seconds > 0:
                self._state = AssistantState.FOLLOWUP
                self._followup_deadline = self._clock() + followup_seconds
            else:
                self._state = AssistantState.IDLE
                self._followup_deadline = None
            snap = self._build_snapshot_unlocked()
            state = self._state
        self._notify(snap)
        return state

    def on_followup_timeout(self, generation: int) -> bool:
        with self._lock:
            if generation != self._generation:
                return False
            if self._state != AssistantState.FOLLOWUP:
                return False
            self._pending_confirmation = None
            self._followup_deadline = None
            self._state = AssistantState.IDLE
            snap = self._build_snapshot_unlocked()
        self._notify(snap)
        return True

    def on_interrupt(self) -> int:
        with self._lock:
            self._generation += 1
            self._pending_confirmation = None
            self._followup_deadline = None
            if self._state != AssistantState.PAUSED:
                self._state = AssistantState.IDLE
            snap = self._build_snapshot_unlocked()
            gen = self._generation
        self._notify(snap)
        return gen

    def on_toggle_pause(self) -> AssistantState:
        with self._lock:
            if self._state == AssistantState.PAUSED:
                self._state = AssistantState.IDLE
            else:
                self._generation += 1
                self._pending_confirmation = None
                self._followup_deadline = None
                self._state = AssistantState.PAUSED
            snap = self._build_snapshot_unlocked()
            state = self._state
        self._notify(snap)
        return state

    def on_toggle_mute(self) -> bool:
        with self._lock:
            self._muted = not self._muted
            snap = self._build_snapshot_unlocked()
            muted = self._muted
        self._notify(snap)
        return muted

    def on_error(self, generation: int | None = None) -> None:
        with self._lock:
            if generation is not None and generation != self._generation:
                return
            self._pending_confirmation = None
            self._followup_deadline = None
            self._state = AssistantState.ERROR
            snap = self._build_snapshot_unlocked()
        self._notify(snap)

    def clear_confirmation(self) -> None:
        with self._lock:
            if self._pending_confirmation is None:
                return
            self._pending_confirmation = None
            snap = self._build_snapshot_unlocked()
        self._notify(snap)

    def return_to_idle(self, generation: int | None = None) -> bool:
        with self._lock:
            if generation is not None and generation != self._generation:
                return False
            if self._state == AssistantState.PAUSED:
                return False
            self._followup_deadline = None
            self._state = AssistantState.IDLE
            snap = self._build_snapshot_unlocked()
        self._notify(snap)
        return True

    def set_live_state(self, state: AssistantState, generation: int | None = None) -> bool:
        """Update orb state during an active bidirectional Gemini Live session."""
        with self._lock:
            if generation is not None and generation != self._generation:
                return False
            if self._state == AssistantState.PAUSED:
                return False
            if self._state == state:
                return True
            self._state = state
            self._followup_deadline = None
            snap = self._build_snapshot_unlocked()
        self._notify(snap)
        return True
