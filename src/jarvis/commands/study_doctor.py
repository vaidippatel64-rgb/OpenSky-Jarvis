"""Screen-to-Tutor (#8) and Instant Error Doctor (#9) plugin."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.vision.ocr import ScreenOCREngine

logger = logging.getLogger(__name__)

_EXPLAIN_SCREEN_RE = re.compile(r"^(?:explain|tutor\s+me\s+on)\s+(?:what(?:'s| is)\s+on\s+)?(?:my\s+|the\s+)?screen$")
_DIAGNOSE_ERR_RE = re.compile(r"^(?:diagnose|fix|explain)\s+(?:this|the)\s+error(?:\s+on\s+screen)?$")

_ERROR_PATTERNS: list[tuple[str, re.Pattern[str], str, str]] = [
    ("ModuleNotFoundError", re.compile(r"ModuleNotFoundError:\s*No module named ['\"]([^'\"]+)['\"]"), "Missing Python package '{g1}'.", "pip install {g1}"),
    ("ImportError", re.compile(r"ImportError:\s*(.+)"), "Import failed: {g1}", "Verify package version and symbol name."),
    ("SyntaxError", re.compile(r"SyntaxError:\s*(.+)"), "Python syntax issue: {g1}", "Check colons, brackets, quotes, or indentation near the indicated line."),
    ("NameError", re.compile(r"NameError:\s*name ['\"]([^'\"]+)['\"] is not defined"), "Variable or function '{g1}' is used before definition.", "Define or import '{g1}' before referencing it."),
    ("TypeError", re.compile(r"TypeError:\s*(.+)"), "Type mismatch: {g1}", "Inspect function argument types and None values."),
    ("KeyError", re.compile(r"KeyError:\s*(.+)"), "Missing dictionary key {g1}.", "Use .get({g1}) or confirm the key exists before indexing."),
    ("FileNotFoundError", re.compile(r"FileNotFoundError:\s*(.+)"), "File or path not found: {g1}", "Verify the file path and working directory."),
    ("PermissionError", re.compile(r"(?:PermissionError|WinError 5):\s*(.+)"), "Access denied / file locked: {g1}", "Close apps locking the file (or check OneDrive sync) and retry."),
    ("ReferenceError", re.compile(r"ReferenceError:\s*(.+)"), "JS/TS reference missing: {g1}", "Declare or import the identifier in scope."),
    ("HTTP Error", re.compile(r"\b(401|403|404|429|500|502|503)\b[^\n]*"), "HTTP status {g1} encountered.", "Check auth (401/403), URL (404), rate limits (429), or server health (5xx)."),
]
_FILE_LINE_RE = re.compile(r'(?:File\s+"([^"]+)",\s*line\s+(\d+)|([^\s:]+\.(?:py|js|ts|tsx|cpp|c|java|ps1)):(\d+))')


def diagnose_error_text(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        return {"found": False, "error_type": "Unknown", "cause": "No error text provided.", "fix": "Copy the error or keep it visible on screen."}
    file_hit = _FILE_LINE_RE.search(text)
    location = ""
    if file_hit:
        location = f"{file_hit.group(1) or file_hit.group(3)}:{file_hit.group(2) or file_hit.group(4)}"
    for err_type, pat, cause_tpl, fix_tpl in _ERROR_PATTERNS:
        m = pat.search(text)
        if m:
            g1 = m.group(1).strip() if m.groups() else ""
            return {
                "found": True,
                "error_type": err_type,
                "location": location,
                "cause": cause_tpl.format(g1=g1),
                "fix": fix_tpl.format(g1=g1),
                "excerpt": m.group(0)[:240],
            }
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    tail = lines[-1][:240] if lines else text[:240]
    return {
        "found": True,
        "error_type": "GenericError",
        "location": location,
        "cause": tail,
        "fix": "Inspect the failing line and double-check recent edits or inputs.",
        "excerpt": tail,
    }


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    content = json.dumps(payload, indent=2, ensure_ascii=False)
    for attempt in range(5):
        try:
            tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, path)
            return
        except OSError:
            if attempt == 4:
                path.write_text(content, encoding="utf-8")
                tmp.unlink(missing_ok=True)
                return
            time.sleep(0.05 * (attempt + 1))


class StudyAndErrorDoctorPlugin(CommandPlugin):
    """Extracts study concepts/flashcards from screen and diagnoses code/system errors."""

    def __init__(
        self,
        ocr_engine: ScreenOCREngine,
        flashcards_path: Path | None = None,
        read_clip_fn: Callable[[], str] | None = None,
        write_clip_fn: Callable[[str], None] | None = None,
    ) -> None:
        self._ocr = ocr_engine
        self._cards_path = Path(flashcards_path) if flashcards_path else Path("memory/study/flashcards.json")
        self._read_clip = read_clip_fn
        self._write_clip = write_clip_fn
        self._spec = CommandSpec(
            name="study_assistant",
            description=(
                "Screen-to-Tutor and Instant Error Doctor: explain what's currently on screen (code, notes, equations), "
                "save/review flashcards, or diagnose errors/tracebacks from screen OCR or clipboard with suggested fixes."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'explain_screen', 'quiz_me', or 'diagnose_error'.",
                "text": "Optional explicit text, topic, or error snippet (falls back to screen OCR / clipboard).",
                "question": "Optional flashcard question when saving a card during 'quiz_me' or 'explain_screen'.",
                "answer": "Optional flashcard answer.",
                "copy_fix": "Boolean; copy the suggested fix to clipboard in 'diagnose_error'.",
            },
            examples=["explain my screen", "diagnose this error"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(regex=_EXPLAIN_SCREEN_RE, extractor=lambda _m: {"action": "explain_screen"}),
            CommandPattern(regex=_DIAGNOSE_ERR_RE, extractor=lambda _m: {"action": "diagnose_error"}),
        ]

    def _load_cards(self) -> list[dict[str, Any]]:
        if not self._cards_path.exists():
            return []
        try:
            raw = json.loads(self._cards_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, list) else []
        except Exception:
            return []

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "explain_screen").strip().lower()
        explicit = str(args.get("text") or "").strip()

        if action == "explain_screen":
            text = explicit or self._ocr.recognize_screen().text.strip()
            if not text:
                return CommandResult(
                    success=False,
                    spoken_response="I couldn't read any study material on screen right now, sir.",
                )
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            has_eq = any(sym in text for sym in ("=", "+", "-", "∫", "∑", "^"))
            has_code = any(tok in text for tok in ("def ", "class ", "function ", "return ", "import "))
            kind = "code" if has_code else ("equation/math" if has_eq else "notes")
            q = str(args.get("question") or "").strip()
            a = str(args.get("answer") or "").strip()
            if q and a:
                cards = self._load_cards()
                cards.append(
                    {
                        "question": q,
                        "answer": a,
                        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    }
                )
                _write_json_atomic(self._cards_path, cards)
            return CommandResult(
                success=True,
                spoken_response=f"I read {len(lines)} lines of {kind} from your screen, sir. Ready to break it down.",
                data={"content_type": kind, "excerpt": text[:2800], "lines": lines[:40]},
            )

        if action == "quiz_me":
            cards = self._load_cards()
            q = str(args.get("question") or "").strip()
            a = str(args.get("answer") or "").strip()
            if q and a:
                cards.append(
                    {
                        "question": q,
                        "answer": a,
                        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    }
                )
                _write_json_atomic(self._cards_path, cards)
                return CommandResult(
                    success=True,
                    spoken_response=f"Saved flashcard #{len(cards)}, sir. Question: {q}",
                    data={"count": len(cards), "card": cards[-1]},
                )
            if not cards:
                return CommandResult(
                    success=True,
                    spoken_response="You don't have any flashcards saved yet, sir. Ask me to explain a topic or add one.",
                    data={"cards": []},
                )
            card = cards[-1]
            return CommandResult(
                success=True,
                spoken_response=f"Quiz time, sir: {card['question']}",
                data={"question": card["question"], "answer": card["answer"], "total_cards": len(cards)},
            )

        if action == "diagnose_error":
            source = explicit
            if not source and self._read_clip is not None:
                try:
                    source = self._read_clip().strip()
                except Exception:
                    source = ""
            if not source:
                source = self._ocr.recognize_screen().text.strip()
            diag = diagnose_error_text(source)
            if args.get("copy_fix") is True and diag.get("fix") and self._write_clip is not None:
                try:
                    self._write_clip(str(diag["fix"]))
                    diag["copied_fix"] = True
                except Exception:
                    pass
            loc = f" at {diag['location']}" if diag.get("location") else ""
            spoken = f"{diag['error_type']}{loc}: {diag['cause']} Suggested fix: {diag['fix']}"
            return CommandResult(
                success=bool(diag.get("found")),
                spoken_response=spoken[:260],
                data=diag,
            )

        return CommandResult(success=False, spoken_response="Unknown study_assistant action, sir.")
