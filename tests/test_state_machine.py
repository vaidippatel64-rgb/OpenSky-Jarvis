"""Tests for AssistantStateMachine transitions and generation guards."""

from jarvis.events import AssistantState, PendingConfirmation, StateSnapshot
from jarvis.state_machine import AssistantStateMachine


def test_happy_path_lifecycle() -> None:
    now = 100.0
    sm = AssistantStateMachine(clock=lambda: now)
    seen: list[AssistantState] = []
    sm.subscribe(lambda snap: seen.append(snap.state))

    gen = sm.on_wake()
    assert sm.state == AssistantState.LISTENING
    assert sm.on_speech_captured(gen) is True
    assert sm.state == AssistantState.THINKING
    assert sm.on_thinking_done(gen, will_speak=True) is True
    assert sm.state == AssistantState.SPEAKING

    next_state = sm.on_speech_finished(gen, followup_seconds=5.0, confirm_seconds=7.0)
    assert next_state == AssistantState.FOLLOWUP
    assert sm.snapshot.followup_deadline == 105.0

    assert sm.on_followup_timeout(gen) is True
    assert sm.state == AssistantState.IDLE
    assert seen == [
        AssistantState.LISTENING,
        AssistantState.THINKING,
        AssistantState.SPEAKING,
        AssistantState.FOLLOWUP,
        AssistantState.IDLE,
    ]


def test_confirmation_uses_confirm_timeout_and_clears_on_timeout() -> None:
    now = 50.0
    sm = AssistantStateMachine(clock=lambda: now)
    gen = sm.on_wake()
    assert sm.on_speech_captured(gen) is True

    confirm = PendingConfirmation(
        command_name="close_app",
        args={"app": "chrome"},
        prompt="Shall I close chrome, sir?",
        expires_at=57.0,
    )
    assert sm.on_thinking_done(gen, will_speak=True, confirmation=confirm) is True
    assert sm.pending_confirmation == confirm

    state = sm.on_speech_finished(gen, followup_seconds=5.0, confirm_seconds=7.0)
    assert state == AssistantState.FOLLOWUP
    assert sm.snapshot.followup_deadline == 57.0

    assert sm.on_followup_timeout(gen) is True
    assert sm.pending_confirmation is None
    assert sm.state == AssistantState.IDLE


def test_rapid_interrupt_rejects_stale_generation() -> None:
    sm = AssistantStateMachine()
    old_gen = sm.on_wake()
    new_gen = sm.on_interrupt()

    assert new_gen > old_gen
    assert sm.state == AssistantState.IDLE
    assert sm.on_speech_captured(old_gen) is False
    assert sm.on_thinking_done(old_gen, will_speak=True) is False
    assert sm.on_speech_finished(old_gen, 5.0, 7.0) == AssistantState.IDLE
    assert sm.on_followup_timeout(old_gen) is False


def test_pause_resume_and_mute_toggle() -> None:
    sm = AssistantStateMachine()
    snapshots: list[StateSnapshot] = []
    sm.subscribe(snapshots.append)

    gen = sm.on_wake()
    confirm = PendingConfirmation("close_app", {"app": "notepad"}, "Close?", 99.0)
    sm.on_thinking_done(gen, will_speak=True, confirmation=confirm)

    assert sm.on_toggle_pause() == AssistantState.PAUSED
    assert sm.pending_confirmation is None
    assert sm.generation > gen

    # Interrupt while paused keeps PAUSED state
    sm.on_interrupt()
    assert sm.state == AssistantState.PAUSED

    assert sm.on_toggle_pause() == AssistantState.IDLE
    assert sm.on_toggle_mute() is True
    assert sm.muted is True
    assert sm.on_toggle_mute() is False
    assert sm.muted is False
