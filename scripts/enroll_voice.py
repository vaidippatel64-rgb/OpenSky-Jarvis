"""Interactive 3-sentence local Voice ID enrollment script."""

from __future__ import annotations

import threading
import time

import numpy as np

from jarvis.audio.mic import MicStream
from jarvis.audio.stt import SpeechRecorder
from jarvis.audio.voice_id import ENROLLMENT_PROMPTS, VoiceIdentifier
from jarvis.config import load_config


def main() -> int:
    cfg = load_config("config.yaml")
    voice_id = VoiceIdentifier(cfg.voice_id)
    mic = MicStream(sample_rate=16000, block_size=1280, device=cfg.mic.device)
    recorder = SpeechRecorder(cfg.stt)

    print("Jarvis / Ultron — Local Voice ID Enrollment")
    print("=" * 46)
    print(f"Active microphone: {cfg.mic.device or 'System Default'}")
    print("Read each of the 3 sentences naturally when prompted.\n")

    samples: list[np.ndarray] = []
    mic.start()
    try:
        for i, sentence in enumerate(ENROLLMENT_PROMPTS, start=1):
            input(f"[{i}/3] Press Enter, then say:\n      \"{sentence}\"\n")
            mic.clear_queue()
            print("      Listening... (speak now)")
            audio = recorder.record(
                frame_source=mic.read_frame,
                cancel_event=threading.Event(),
                initial_timeout=8.0,
            )
            if audio is None or audio.size < 8000:
                print("      [warn] Didn't capture enough speech. Please re-run enrollment.")
                return 1
            peak = float(np.max(np.abs(audio)))
            print(f"      [ok] Captured {audio.size / 16000:.2f}s (peak={peak:.2f})\n")
            samples.append(audio)
            time.sleep(0.3)
    finally:
        mic.stop()

    vp_path, self_sim = voice_id.enroll_from_samples(samples, sample_rate=16000)
    print(f"[ok] Voiceprint saved to {vp_path}")
    print(f"     Cross-sample match score: {self_sim:.2f} (threshold: {cfg.voice_id.threshold:.2f})")
    print("     Your assistant will now ignore other voices and background videos!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
