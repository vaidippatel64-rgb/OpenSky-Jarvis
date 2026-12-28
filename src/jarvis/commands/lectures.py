"""AI Lecture & Meeting Note-Taker command plugin."""

from __future__ import annotations

from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.services.lecture_recorder import LectureRecorder


class LectureNotesPlugin(CommandPlugin):
    """Starts/stops WASAPI loopback lecture recording and reads saved Markdown notes."""

    def __init__(self, recorder: LectureRecorder) -> None:
        self._recorder = recorder
        self._spec = CommandSpec(
            name="lecture_notes",
            description=(
                "Record live lectures, online classes, or meetings from Windows system audio (WASAPI loopback), "
                "transcribe locally into timestamped Markdown notes under memory/lectures/, and list or read saved notes."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'start', 'stop', 'status', 'list', or 'read'.",
                "title": "Optional lecture/meeting title for 'start', or filename keyword for 'read'.",
            },
            examples=["start lecture notes for Physics", "stop lecture notes"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return []

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "status").strip().lower()
        title = str(args.get("title") or "").strip()

        if action == "start":
            ok, msg = self._recorder.start(title=title or "Lecture Notes")
            return CommandResult(success=ok, spoken_response=msg, data=self._recorder.status())

        if action == "stop":
            ok, path, info = self._recorder.stop()
            if not ok or path is None:
                return CommandResult(success=False, spoken_response="No lecture recording is currently active, sir.", data=info)
            return CommandResult(
                success=True,
                spoken_response=f"Saved lecture notes to {path.name} with {info['segments']} segment(s), sir.",
                data=info,
            )

        if action == "status":
            st = self._recorder.status()
            state_word = f"recording '{st['title']}' ({st['segments']} segments)" if st["recording"] else "idle"
            return CommandResult(success=True, spoken_response=f"Lecture note-taker is {state_word}, sir.", data=st)

        if action == "list":
            notes = self._recorder.list_notes()
            if not notes:
                return CommandResult(success=True, spoken_response="No lecture notes saved yet, sir.", data={"notes": []})
            names = ", ".join(n["name"] for n in notes[:4])
            return CommandResult(success=True, spoken_response=f"Saved lectures: {names}, sir.", data={"notes": notes})

        if action == "read":
            path, content = self._recorder.read_note(title)
            if path is None:
                return CommandResult(success=False, spoken_response="No matching lecture note found, sir.")
            return CommandResult(
                success=True,
                spoken_response=f"Loaded {path.name}, sir.",
                data={"path": str(path), "name": path.name, "content": content},
            )

        return CommandResult(success=False, spoken_response="Unknown lecture_notes action, sir.")
