"""Voice dictation mode with spoken punctuation formatting."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.commands.ui_control import UIAutomationGuard, win32_type_text

logger = logging.getLogger(__name__)

_PUNCT_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bnew\s+paragraph\b", re.IGNORECASE), "\n\n"),
    (re.compile(r"\bnew\s+line\b", re.IGNORECASE), "\n"),
    (re.compile(r"\b(?:period|full\s+stop)\b", re.IGNORECASE), "."),
    (re.compile(r"\bcomma\b", re.IGNORECASE), ","),
    (re.compile(r"\bquestion\s+mark\b", re.IGNORECASE), "?"),
    (re.compile(r"\bexclamation\s+(?:mark|point)\b", re.IGNORECASE), "!"),
    (re.compile(r"\bcolon\b", re.IGNORECASE), ":"),
)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([.,?!:])")
_SPACE_AROUND_NL_RE = re.compile(r"[ \t]*\n[ \t]*")

_START_RE = re.compile(r"^(?:start|enable|begin)\s+(?:voice\s+)?dictation(?:\s+mode)?$")
_STOP_RE = re.compile(r"^(?:stop|end|exit|disable)\s+(?:voice\s+)?dictation(?:\s+mode)?$")


def is_stop_dictation_phrase(text: str) -> bool:
    cleaned = (text or "").strip().lower().rstrip(".!?,")
    return bool(_STOP_RE.match(cleaned)) or cleaned in (
        "stop dictation",
        "exit dictation",
        "dictation off",
        "end dictation",
    )


def format_dictated_text(raw: str) -> str:
    """Convert spoken punctuation cues into clean formatted text."""
    text = (raw or "").strip()
    if not text:
        return ""
    for pat, repl in _PUNCT_REPLACEMENTS:
        text = pat.sub(repl, text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _SPACE_AROUND_NL_RE.sub("\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


class DictationState:
    """Thread-safe flag indicating whether raw speech should type directly."""

    def __init__(self, active: bool = False) -> None:
        self._lock = threading.Lock()
        self._active = bool(active)

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    def set_active(self, active: bool) -> bool:
        with self._lock:
            self._active = bool(active)
        logger.info("Voice dictation mode set to %s.", self._active)
        return self._active


class DictationModePlugin(CommandPlugin):
    """Enables hands-free dictation directly into any active text cursor."""

    def __init__(
        self,
        guard: UIAutomationGuard,
        state: DictationState | None = None,
        type_fn: Callable[[str, bool], None] = win32_type_text,
    ) -> None:
        self._guard = guard
        self._state = state or DictationState()
        self._type_fn = type_fn
        self._spec = CommandSpec(
            name="dictation_mode",
            description=(
                "Start, stop, check status, or dictate formatted text with spoken punctuation "
                "('new line', 'period', 'comma', 'question mark', 'colon') directly into the active cursor."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'start', 'stop', 'status', or 'dictate_text'.",
                "text": "Spoken text to format and type when action is 'dictate_text'.",
                "add_trailing_space": "Boolean; append a trailing space after typing (default false).",
            },
            examples=["start dictation", "stop dictation"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(regex=_START_RE, extractor=lambda _m: {"action": "start"}),
            CommandPattern(regex=_STOP_RE, extractor=lambda _m: {"action": "stop"}),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "status").strip().lower()
        if action == "start":
            self._state.set_active(True)
            return CommandResult(
                success=True,
                spoken_response="Dictation mode active, sir. Say stop dictation when finished.",
                data={"active": True},
            )
        if action == "stop":
            self._state.set_active(False)
            return CommandResult(
                success=True,
                spoken_response="Dictation mode stopped, sir.",
                data={"active": False},
            )
        if action == "status":
            active = self._state.active
            label = "active" if active else "inactive"
            return CommandResult(
                success=True,
                spoken_response=f"Dictation mode is currently {label}, sir.",
                data={"active": active},
            )
        if action == "dictate_text":
            if not self._guard.enabled:
                return CommandResult(
                    success=False,
                    spoken_response="Screen clicks and typing are currently disabled in the tray menu, sir.",
                )
            formatted = format_dictated_text(str(args.get("text") or ""))
            if not formatted:
                return CommandResult(
                    success=False,
                    spoken_response="What would you like me to dictate, sir?",
                )
            if args.get("add_trailing_space") is True:
                formatted += " "
            if self._guard.dry_run:
                return CommandResult(
                    success=True,
                    spoken_response="Dry-run preview: would dictate that text, sir.",
                    data={"dry_run": True, "formatted": formatted},
                )
            try:
                self._type_fn(formatted, False)
            except Exception as exc:
                logger.warning("Dictation typing failed: %s", exc)
                return CommandResult(success=False, spoken_response="I couldn't type that dictation, sir.")
            return CommandResult(
                success=True,
                spoken_response="Typed it in, sir.",
                data={"formatted": formatted, "length": len(formatted)},
            )
        return CommandResult(
            success=False,
            spoken_response="Unknown dictation action, sir. Use start, stop, status, or dictate_text.",
        )
