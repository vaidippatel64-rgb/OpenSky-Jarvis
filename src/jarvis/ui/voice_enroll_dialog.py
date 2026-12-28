"""Sleek in-app dialog to enroll the owner's Voice ID from 3 short sentences."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from jarvis.audio.stt import SpeechRecorder
from jarvis.audio.voice_id import ENROLLMENT_PROMPTS, VoiceIdentifier


class VoiceEnrollDialog(QDialog):
    """Guides the user through recording 3 short phrases on the active mic."""

    _clip_done = Signal(object, str)  # np.ndarray | None, status_msg
    enrollment_completed = Signal(float)  # self-similarity score

    def __init__(
        self,
        voice_id: VoiceIdentifier,
        mic: Any,
        recorder: SpeechRecorder,
        accent_hex: str = "#00CDF5",
        on_start_pause: Callable[[], None] | None = None,
        on_finish_resume: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._voice_id = voice_id
        self._mic = mic
        self._recorder = recorder
        self._on_start_pause = on_start_pause
        self._on_finish_resume = on_finish_resume
        self._samples: list[np.ndarray] = []
        self._cancel = threading.Event()
        self._recording = False
        self._resumed = False

        self.setWindowTitle("Voice ID Enrollment")
        self.setFixedWidth(440)
        self.setStyleSheet(
            f"""
            QDialog {{ background-color: #0e141c; color: #e8f1f8; }}
            QLabel {{ color: #e8f1f8; font-size: 13px; }}
            QPushButton {{
                background-color: {accent_hex};
                color: #061018;
                border: none;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: bold;
                font-size: 13px;
            }}
            QPushButton:disabled {{ background-color: #2c3a47; color: #7a8a99; }}
            QProgressBar {{
                background-color: #1b2633;
                border: none;
                border-radius: 4px;
                height: 8px;
            }}
            QProgressBar::chunk {{ background-color: {accent_hex}; border-radius: 4px; }}
            """
        )

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(20, 20, 20, 20)

        title = QLabel("Read 3 short sentences so only your voice wakes the orb:")
        title.setWordWrap(True)
        layout.addWidget(title)

        self._progress = QProgressBar()
        self._progress.setRange(0, len(ENROLLMENT_PROMPTS))
        self._progress.setValue(0)
        self._progress.setTextVisible(False)
        layout.addWidget(self._progress)

        self._prompt_label = QLabel()
        self._prompt_label.setWordWrap(True)
        self._prompt_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._prompt_label.setStyleSheet(
            "font-size: 15px; font-weight: bold; padding: 14px; "
            "background-color: #16202c; border-radius: 8px;"
        )
        layout.addWidget(self._prompt_label)

        self._status_label = QLabel("Click 'Record Sentence' when ready.")
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

        self._record_btn = QPushButton("Record Sentence 1 / 3")
        self._record_btn.clicked.connect(self._start_recording_clip)
        layout.addWidget(self._record_btn)

        self._clip_done.connect(self._on_clip_done)
        self._update_prompt()
        if self._on_start_pause is not None:
            self._on_start_pause()

    def _update_prompt(self) -> None:
        idx = len(self._samples)
        if idx < len(ENROLLMENT_PROMPTS):
            self._prompt_label.setText(f'"{ENROLLMENT_PROMPTS[idx]}"')
            self._record_btn.setText(f"Record Sentence {idx + 1} / {len(ENROLLMENT_PROMPTS)}")
            self._record_btn.setEnabled(True)
        self._progress.setValue(idx)

    def _start_recording_clip(self) -> None:
        if self._recording:
            return
        self._recording = True
        self._cancel.clear()
        self._record_btn.setEnabled(False)
        self._status_label.setText("Listening... speak naturally now.")
        self._mic.set_gated(False)
        self._mic.clear_queue()

        def _worker() -> None:
            try:
                audio = self._recorder.record(
                    frame_source=self._mic.read_frame,
                    cancel_event=self._cancel,
                    initial_timeout=8.0,
                )
                if audio is None or audio.size < 8000:
                    self._clip_done.emit(None, "Didn't catch enough speech — try again.")
                else:
                    self._clip_done.emit(audio, f"Captured {audio.size / 16000:.1f}s cleanly.")
            except Exception as exc:
                self._clip_done.emit(None, f"Recording error: {exc}")

        threading.Thread(target=_worker, name="VoiceEnrollRecord", daemon=True).start()

    def _on_clip_done(self, audio: object, status: str) -> None:
        self._recording = False
        if audio is None:
            self._status_label.setText(status)
            self._record_btn.setEnabled(True)
            return

        self._samples.append(audio)  # type: ignore[arg-type]
        self._status_label.setText(status)
        if len(self._samples) < len(ENROLLMENT_PROMPTS):
            self._update_prompt()
            return

        # All 3 clips recorded -> build & save local voiceprint
        self._progress.setValue(len(ENROLLMENT_PROMPTS))
        try:
            _path, sim = self._voice_id.enroll_from_samples(self._samples, sample_rate=16000)
        except Exception as exc:
            self._status_label.setText(f"Could not save voiceprint: {exc}")
            self._samples.clear()
            self._update_prompt()
            return

        self._status_label.setText(
            f"Voice ID saved! Self-match score: {sim:.2f}. "
            "Other voices and background videos will now be ignored."
        )
        self.enrollment_completed.emit(sim)
        self.accept()

    def _finish_resume_once(self) -> None:
        if self._resumed:
            return
        self._resumed = True
        if self._on_finish_resume is not None:
            self._on_finish_resume()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._cancel.set()
        self._finish_resume_once()
        super().closeEvent(event)

    def done(self, result: int) -> None:
        self._cancel.set()
        self._finish_resume_once()
        super().done(result)
