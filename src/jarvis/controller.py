"""Background voice/LLM loop orchestrator supporting Gemini 4 Live and Local modes."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, Signal

from jarvis.audio.mic import compute_rms
from jarvis.config import JarvisConfig
from jarvis.events import AssistantState, StateSnapshot
from jarvis.personas import get_persona
from jarvis.state_machine import AssistantStateMachine

logger = logging.getLogger(__name__)


class JarvisController(QObject):
    """Owns the voice worker loop and exposes clean UI control slots."""

    state_changed = Signal(object)  # StateSnapshot
    audio_level_changed = Signal(float)
    mode_changed = Signal(str)
    persona_changed = Signal(str)
    click_ripple_requested = Signal(float, float)
    ghost_cursor_requested = Signal(float, float, str)
    spotlight_requested = Signal(float, float, float, float)
    annotation_requested = Signal(float, float, float, float, str, str)
    explainer_requested = Signal(object)

    def __init__(
        self,
        config: JarvisConfig,
        state_machine: AssistantStateMachine,
        mic: Any,
        wakeword: Any,
        recorder: Any,
        transcriber: Any,
        router: Any,
        tts: Any,
        chimes: Any,
        live_runner: Any = None,
        stream_player: Any = None,
        ui_guard: Any = None,
        voice_id: Any = None,
        ollama: Any = None,
        screen_memory: Any = None,
        active_mode: str = "local",
        persona: str = "jarvis",
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._sm = state_machine
        self._mic = mic
        self._wakeword = wakeword
        self._recorder = recorder
        self._transcriber = transcriber
        self._router = router
        self._tts = tts
        self._chimes = chimes
        self._live_runner = live_runner
        self._stream_player = stream_player
        self._ui_guard = ui_guard
        self._voice_id = voice_id
        self._ollama = ollama
        self._screen_memory = screen_memory
        self._persona = get_persona(persona)
        self._paused_for_enrollment = False
        self._active_mode = (
            "gemini_live"
            if active_mode == "gemini_live" and live_runner is not None and stream_player is not None
            else "local"
        )
        self._preferred_mode = self._active_mode
        self._quota_cooldown_until = 0.0
        self._key_pool = getattr(live_runner, "key_pool", None)

        self._stop_event = threading.Event()
        self._cancel_event = threading.Event()
        self._wake_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self._sm.subscribe(self._on_state_snapshot)

    @property
    def active_mode(self) -> str:
        return self._active_mode

    def set_mode(self, mode: str) -> str:
        requested = (mode or "local").strip().lower()
        if requested == "gemini_live" and (
            self._live_runner is None or self._stream_player is None
        ):
            logger.warning("Gemini 4 Live requested without GEMINI_API_KEY; staying in local mode.")
            self._active_mode = "local"
            self._preferred_mode = "local"
            self.mode_changed.emit(self._active_mode)
            return self._active_mode

        target = "gemini_live" if requested == "gemini_live" else "local"
        self._preferred_mode = target
        self._quota_cooldown_until = 0.0
        if target != self._active_mode:
            self._cancel_event.set()
            self._wake_event.clear()
            if self._stream_player is not None:
                self._stream_player.clear()
            self._sm.on_interrupt()
            self.audio_level_changed.emit(0.0)
            self._active_mode = target
            logger.info("Switched active engine mode to: %s", self._active_mode)
            self.mode_changed.emit(self._active_mode)
        return self._active_mode

    def set_screen_share(self, enabled: bool) -> bool:
        if self._live_runner is None:
            return False
        return bool(self._live_runner.set_screen_share(enabled))

    def set_ui_automation(self, enabled: bool) -> bool:
        if self._ui_guard is None:
            return False
        return bool(self._ui_guard.set_enabled(enabled))

    def set_dry_run(self, enabled: bool) -> bool:
        if self._ui_guard is None or not hasattr(self._ui_guard, "set_dry_run"):
            return False
        return bool(self._ui_guard.set_dry_run(enabled))

    def set_rapid_mode(self, enabled: bool) -> bool:
        self._config.gemini_live.rapid_mode = bool(enabled)
        if self._live_runner is not None and hasattr(self._live_runner, "set_rapid_mode"):
            return bool(self._live_runner.set_rapid_mode(enabled))
        return bool(enabled)

    def set_slim_toolset(self, enabled: bool) -> bool:
        self._config.gemini_live.slim_toolset = bool(enabled)
        if self._live_runner is not None and hasattr(self._live_runner, "set_slim_toolset"):
            return bool(self._live_runner.set_slim_toolset(enabled))
        return bool(enabled)

    def set_screen_memory_enabled(self, enabled: bool) -> bool:
        self._config.screen_memory.enabled = bool(enabled)
        if self._screen_memory is not None:
            return bool(self._screen_memory.set_enabled(enabled))
        return bool(enabled)

    def set_language_mode(self, language_mode: str) -> str:
        mode = (language_mode or "en").strip().lower()
        if mode not in ("en", "hinglish", "hi", "gu", "auto"):
            mode = "en"
        self._config.ui.language_mode = mode
        if self._live_runner is not None and hasattr(self._live_runner, "set_language_mode"):
            self._live_runner.set_language_mode(mode)
        logger.info("Language mode set to %s.", mode)
        return mode

    def set_sound_pack(self, pack: str) -> str:
        if hasattr(self._chimes, "set_sound_pack"):
            return str(self._chimes.set_sound_pack(pack))
        return pack

    def handle_human_takeover(self, reason: str) -> None:
        logger.info("Human takeover detected (%s); UI automation halted.", reason)
        try:
            self._chimes.play_cancel()
        except Exception:
            pass

    def set_persona(self, persona_key: str) -> str:
        profile = get_persona(persona_key)
        self._persona = profile
        # Interrupt active live session cleanly so next wake uses the new voice & prompt.
        if self._sm.state in (AssistantState.LISTENING, AssistantState.SPEAKING, AssistantState.THINKING, AssistantState.FOLLOWUP):
            self._cancel_event.set()
            self._wake_event.clear()
            if self._stream_player is not None:
                self._stream_player.clear()
            self._sm.on_interrupt()
            self.audio_level_changed.emit(0.0)
        if hasattr(self._tts, "set_voice"):
            self._tts.set_voice(profile.kokoro_voice, profile.kokoro_lang)
        if self._ollama is not None and hasattr(self._ollama, "set_system_prompt"):
            self._ollama.set_system_prompt(profile.local_system_prompt)
        if hasattr(self._chimes, "set_persona"):
            self._chimes.set_persona(profile.key)
        if self._live_runner is not None and hasattr(self._live_runner, "set_persona"):
            self._live_runner.set_persona(profile)
        logger.info("Persona switched to %s.", profile.display_name)
        self.persona_changed.emit(profile.key)
        return profile.key

    def set_voice_id_enabled(self, enabled: bool) -> bool:
        if self._voice_id is None:
            return False
        return bool(self._voice_id.set_enabled(enabled))

    def pause_for_enrollment(self) -> None:
        self._paused_for_enrollment = self._sm.state == AssistantState.PAUSED
        if not self._paused_for_enrollment:
            self._cancel_event.set()
            self._wake_event.clear()
            if self._stream_player is not None:
                self._stream_player.clear()
            self._sm.on_toggle_pause()

    def resume_after_enrollment(self) -> None:
        if not self._paused_for_enrollment and self._sm.state == AssistantState.PAUSED:
            self._sm.on_toggle_pause()
            self._mic.set_gated(False)
            self._mic.clear_queue()
            if self._wakeword is not None:
                self._wakeword.reset()
        self._paused_for_enrollment = False

    def _on_state_snapshot(self, snapshot: StateSnapshot) -> None:
        self.state_changed.emit(snapshot)

    def start(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        try:
            self._mic.start()
        except Exception as exc:
            logger.error("Failed to open microphone: %s", exc)
            self._sm.on_error()
            return
        self._worker_thread = threading.Thread(
            target=self._loop, name="JarvisVoiceLoop", daemon=True
        )
        self._worker_thread.start()
        self.state_changed.emit(self._sm.snapshot)
        self.mode_changed.emit(self._active_mode)

    def stop(self, timeout: float = 2.5) -> None:
        self._stop_event.set()
        self._cancel_event.set()
        self._wake_event.set()
        if self._ui_guard is not None:
            self._ui_guard.trigger_takeover("user_interrupt")
        if self._stream_player is not None:
            try:
                self._stream_player.stop()
            except Exception:
                pass
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=timeout)
            self._worker_thread = None
        try:
            self._mic.stop()
        except Exception:
            pass

    def handle_orb_or_hotkey(self) -> None:
        """Wake immediately when idle/paused; cancel immediately when active."""
        state = self._sm.state
        if state == AssistantState.PAUSED:
            self._sm.on_toggle_pause()
            self._trigger_manual_wake()
            return
        if state in (AssistantState.IDLE, AssistantState.ERROR):
            self._trigger_manual_wake()
            return
        # Active states: LISTENING, FOLLOWUP, THINKING, SPEAKING -> instant interrupt.
        self._cancel_event.set()
        self._wake_event.clear()
        if self._ui_guard is not None:
            self._ui_guard.trigger_takeover("user_interrupt")
        if self._stream_player is not None:
            self._stream_player.clear()
        self._sm.on_interrupt()
        self._chimes.play_cancel()
        self.audio_level_changed.emit(0.0)
        logger.info("Interrupted active interaction.")

    def _trigger_manual_wake(self) -> None:
        self._cancel_event.clear()
        self._sm.on_wake()
        self._chimes.play_wake()
        self._mic.set_gated(False)
        self._wake_event.set()

    def toggle_pause(self) -> None:
        new_state = self._sm.on_toggle_pause()
        if new_state == AssistantState.PAUSED:
            self._cancel_event.set()
            self._wake_event.clear()
            if self._ui_guard is not None:
                self._ui_guard.trigger_takeover("user_interrupt")
            if self._stream_player is not None:
                self._stream_player.clear()
            self._mic.set_gated(True)
            self.audio_level_changed.emit(0.0)
            logger.info("Jarvis paused.")
        else:
            self._mic.set_gated(False)
            self._mic.clear_queue()
            if self._wakeword is not None:
                self._wakeword.reset()
            logger.info("Jarvis resumed.")

    def toggle_mute(self) -> None:
        muted = self._sm.on_toggle_mute()
        if self._stream_player is not None:
            self._stream_player.set_muted(muted)
        logger.info("Voice mute set to %s.", muted)

    def announce_proactive(self, message: str) -> bool:
        """Speak a proactive reminder aloud safely when idle (never interrupts active calls)."""
        text = (message or "").strip()
        if not text:
            return False
        if self._sm.state != AssistantState.IDLE:
            logger.info("Deferring proactive announcement (state=%s): %s", self._sm.state, text)
            return False
        gen = self._sm.on_wake()
        self._cancel_event.clear()
        self._chimes.play_wake()
        self._sm.set_live_state(AssistantState.SPEAKING, generation=gen)
        self._mic.set_gated(True)
        try:
            self._tts.speak(
                text,
                cancel_event=self._cancel_event,
                muted=self._sm.muted,
                on_level=self.audio_level_changed.emit,
            )
            return True
        except Exception as exc:
            logger.warning("Proactive TTS failed: %s", exc)
            return False
        finally:
            self._mic.set_gated(False)
            self._mic.clear_queue()
            if self._wakeword is not None:
                self._wakeword.reset()
            self._sm.return_to_idle(generation=gen)

    def switch_microphone(self, device_pref: str | None) -> str:
        """Switch active microphone device safely while keeping loop responsive."""
        was_active = self._sm.state != AssistantState.IDLE and self._sm.state != AssistantState.PAUSED
        if was_active:
            self._cancel_event.set()
            if self._stream_player is not None:
                self._stream_player.clear()
            self._sm.on_interrupt()
        label = self._mic.switch_device(device_pref)
        if self._wakeword is not None:
            self._wakeword.reset()
        logger.info("Switched active microphone to: %s", label)
        return label

    def _handle_gemini_live_session(self, gen: int) -> None:
        self._cancel_event.clear()
        self._stream_player.set_muted(self._sm.muted)
        reason = self._live_runner.run_session(
            stop_event=self._cancel_event,
            mic=self._mic,
            player=self._stream_player,
            on_state=lambda s: self._sm.set_live_state(s, generation=gen),
            on_level=self.audio_level_changed.emit,
        )
        if self._wakeword is not None:
            self._wakeword.reset()
        self._mic.clear_queue()
        if reason == "rate_limited":
            cooldown_s = 90.0
            if self._key_pool is not None and hasattr(self._key_pool, "seconds_until_ready"):
                ready_in = float(self._key_pool.seconds_until_ready())
                if ready_in > 0.0:
                    cooldown_s = max(30.0, ready_in)
            self._quota_cooldown_until = time.monotonic() + cooldown_s
            logger.warning(
                "Auto-switching from Gemini 4 Live to Local Mode due to quota limit (retry in %.0fs).",
                cooldown_s,
            )
            self._active_mode = "local"
            self.mode_changed.emit("local")
            notice = "My live Gemini quota paused for a moment, sir. Switching to local mode automatically."
            self._sm.set_live_state(AssistantState.SPEAKING, generation=gen)
            try:
                self._mic.set_gated(True)
                self._tts.speak(
                    notice,
                    cancel_event=self._cancel_event,
                    muted=self._sm.muted,
                    on_level=self.audio_level_changed.emit,
                )
            except Exception as exc:
                logger.debug("Fallback notice TTS failed: %s", exc)
            finally:
                self._mic.set_gated(False)
                self._mic.clear_queue()
            self._sm.return_to_idle(generation=gen)
            return
        if reason == "user_ended":
            self._chimes.play_cancel()
            self._sm.return_to_idle(generation=gen)
            return
        if reason == "error":
            self._chimes.play_error()
            self._sm.on_error(generation=gen)
            return
        self._sm.return_to_idle(generation=gen)

    def _handle_active_turn(self, gen: int, is_followup: bool) -> None:
        self._cancel_event.clear()
        self._mic.set_gated(False)

        if is_followup:
            timeout = (
                self._config.stt.confirm_seconds
                if self._sm.pending_confirmation is not None
                else self._config.stt.followup_seconds
            )
            preroll = []
            self._mic.clear_queue()
        else:
            timeout = None
            preroll = self._mic.get_preroll()[-4:]

        audio = self._recorder.record(
            frame_source=self._mic.read_frame,
            cancel_event=self._cancel_event,
            initial_timeout=timeout,
            preroll=preroll,
            on_level=self.audio_level_changed.emit,
        )

        if self._stop_event.is_set() or self._cancel_event.is_set():
            return
        if gen != self._sm.generation:
            return

        if audio is None:
            if is_followup:
                self._sm.on_followup_timeout(gen)
            else:
                self._sm.return_to_idle(gen)
            return

        if not self._sm.on_speech_captured(gen):
            return

        self._chimes.play_ack()
        try:
            transcript = self._transcriber.transcribe(audio)
        except Exception as exc:
            logger.exception("STT transcription failed: %s", exc)
            self._chimes.play_error()
            self._sm.return_to_idle(gen)
            return

        if self._stop_event.is_set() or self._cancel_event.is_set() or gen != self._sm.generation:
            return

        if not transcript or not transcript.strip():
            self._sm.return_to_idle(gen)
            return

        logger.info("Heard: %r", transcript)
        pending = self._sm.pending_confirmation
        outcome = self._router.route(transcript, pending_confirmation=pending)

        if self._stop_event.is_set() or self._cancel_event.is_set() or gen != self._sm.generation:
            return

        next_confirm = outcome.request_confirmation
        reply = outcome.spoken_response.strip()
        if not self._sm.on_thinking_done(
            gen, will_speak=bool(reply), confirmation=next_confirm
        ):
            return

        if reply:
            logger.info(
                "Jarvis (%s): %r",
                "LLM" if outcome.used_llm else (outcome.executed_command or "direct"),
                reply,
            )
            # Gate mic while speaking so laptop speakers never false-trigger wake word.
            self._mic.set_gated(True)
            try:
                completed = self._tts.speak(
                    reply,
                    cancel_event=self._cancel_event,
                    muted=self._sm.muted,
                    on_level=self.audio_level_changed.emit,
                )
            finally:
                self._mic.set_gated(False)
                self._mic.clear_queue()
                if self._wakeword is not None:
                    self._wakeword.reset()
            if not completed or self._cancel_event.is_set() or gen != self._sm.generation:
                return

        self._sm.on_speech_finished(
            gen,
            followup_seconds=self._config.stt.followup_seconds,
            confirm_seconds=self._config.stt.confirm_seconds,
        )

    def _run_wake_turn(self, gen: int) -> None:
        if (
            self._preferred_mode == "gemini_live"
            and self._active_mode == "local"
            and self._quota_cooldown_until > 0.0
            and time.monotonic() >= self._quota_cooldown_until
            and self._live_runner is not None
            and self._stream_player is not None
        ):
            self._quota_cooldown_until = 0.0
            self._active_mode = "gemini_live"
            self.mode_changed.emit("gemini_live")
            logger.info("Gemini quota cooldown elapsed; auto-recovered to gemini_live mode.")
        if (
            self._active_mode == "gemini_live"
            and self._live_runner is not None
            and self._stream_player is not None
        ):
            self._handle_gemini_live_session(gen)
        else:
            self._handle_active_turn(gen, is_followup=False)

    def _loop(self) -> None:
        logger.info("Voice worker loop started (mode=%s).", self._active_mode)
        while not self._stop_event.is_set():
            try:
                state = self._sm.state
                if state == AssistantState.PAUSED:
                    time.sleep(0.08)
                    continue

                if state == AssistantState.ERROR:
                    time.sleep(1.2)
                    self._sm.return_to_idle()
                    continue

                if state == AssistantState.LISTENING and self._wake_event.is_set():
                    self._wake_event.clear()
                    self._run_wake_turn(self._sm.generation)
                    continue

                if state == AssistantState.FOLLOWUP:
                    self._handle_active_turn(self._sm.generation, is_followup=True)
                    continue

                # IDLE: listen passively for "Hey Jarvis" wake word (zero API cost).
                frame = self._mic.read_frame(timeout=0.08)
                if frame is None:
                    continue
                if self._wakeword is not None and self._wakeword.process_frame(frame):
                    # Verify speaker identity locally before waking when Voice ID is enrolled.
                    if self._voice_id is not None and self._voice_id.enabled and self._voice_id.is_enrolled:
                        preroll = self._mic.get_preroll()
                        if preroll:
                            recent = preroll[-18:]
                            active = [f for f in recent if compute_rms(f) >= 0.008]
                            chosen = active if len(active) >= 4 else preroll[-12:]
                            wake_pcm = np.concatenate(chosen).astype(np.float32) / 32768.0
                            ok, score = self._voice_id.verify(wake_pcm, sample_rate=16000)
                            if not ok:
                                logger.info(
                                    "Voice ID rejected wake trigger (score=%.3f < %.2f); ignoring.",
                                    score,
                                    self._voice_id.threshold,
                                )
                                self._wakeword.reset()
                                continue
                    self._cancel_event.clear()
                    gen = self._sm.on_wake()
                    self._chimes.play_wake()
                    logger.info("Wake word detected (gen=%d, mode=%s).", gen, self._active_mode)
                    self._run_wake_turn(gen)
            except Exception as exc:
                logger.exception("Unhandled error in voice loop: %s", exc)
                self._chimes.play_error()
                self._sm.on_error()
                time.sleep(0.4)
        logger.info("Voice worker loop exited.")
