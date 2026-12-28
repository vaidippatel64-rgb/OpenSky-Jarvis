"""Local WinRT OCR screen-reading and click-by-text command plugin."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.commands.ui_control import (
    UIAutomationGuard,
    emit_click_visual,
    invoke_click_fn,
    is_sensitive_target,
    win32_click,
)
from jarvis.security.scrubber import scrub_sensitive_text
from jarvis.vision.ocr import ScreenOCREngine, find_text_matches

logger = logging.getLogger(__name__)

_READ_OCR_RE = re.compile(r"^(?:read\s+screen\s+text|ocr\s+(?:my\s+|the\s+)?screen)$")
_FIND_OCR_RE = re.compile(r"^find\s+text\s+(.+?)\s+on\s+(?:my\s+|the\s+)?screen$")


class ScreenOCRPlugin(CommandPlugin):
    """Reads all visible screen text or locates/clicks text using local WinRT OCR."""

    def __init__(
        self,
        ocr_engine: ScreenOCREngine,
        guard: UIAutomationGuard | None = None,
        click_fn: Callable[[float, float, str, bool], None] = win32_click,
        on_click_visual: Callable[..., None] | None = None,
        on_highlight_visual: Callable[[float, float, float, float], None] | None = None,
    ) -> None:
        self._ocr = ocr_engine
        self._guard = guard or UIAutomationGuard(enabled=True)
        self._click_fn = click_fn
        self._on_click_visual = on_click_visual
        self._on_highlight_visual = on_highlight_visual
        self._spec = CommandSpec(
            name="read_screen_text",
            description=(
                "Read all visible text on screen locally using Windows OCR, find exact normalized "
                "coordinates of any visible phrase (works inside games, PDFs, images, and WebView2), "
                "or click visible text directly."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'read_all' (default), 'find_text', or 'click_text'.",
                "query": "Text or phrase to locate/click for 'find_text' or 'click_text'.",
                "double_click": "Boolean; true to double-click matched text (default false).",
                "confirmed": "Boolean; required true for sensitive targets (delete, buy, send, etc.).",
            },
            examples=["read screen text", "find text Submit on screen"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(regex=_READ_OCR_RE, extractor=lambda _m: {"action": "read_all"}),
            CommandPattern(
                regex=_FIND_OCR_RE,
                extractor=lambda m: {"action": "find_text", "query": m.group(1).strip()},
            ),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "read_all").strip().lower()
        query = str(args.get("query") or "").strip()

        if action not in ("read_all", "find_text", "click_text"):
            return CommandResult(
                success=False,
                spoken_response="Unknown OCR action, sir. Use read_all, find_text, or click_text.",
            )
        if action == "click_text" and not self._guard.enabled:
            return CommandResult(
                success=False,
                spoken_response="Screen clicks and typing are currently disabled in the tray menu, sir.",
            )
        if action != "read_all" and not query:
            return CommandResult(
                success=False,
                spoken_response="Which text should I look for on screen, sir?",
            )

        result = self._ocr.recognize_screen()
        if action == "read_all":
            text = (result.text or "").strip()
            if not text:
                return CommandResult(
                    success=True,
                    spoken_response="I didn't detect readable text on screen, sir.",
                    data={"text": "", "lines": [], "word_count": 0},
                )
            safe_text = scrub_sensitive_text(text)
            preview = safe_text[:260].replace("\n", " ")
            return CommandResult(
                success=True,
                spoken_response=f"I see: {preview}",
                data={
                    "text": safe_text[:4000],
                    "lines": [scrub_sensitive_text(str(ln)) for ln in result.lines[:60]],
                    "word_count": len(result.words),
                },
            )

        if not query:
            return CommandResult(
                success=False,
                spoken_response="Which text should I look for on screen, sir?",
            )

        matches = find_text_matches(result, query, max_results=6)
        if not matches:
            return CommandResult(
                success=False,
                spoken_response=f"I couldn't find '{query}' on screen, sir.",
                data={"matches": []},
            )

        if action == "find_text":
            top = matches[0]
            return CommandResult(
                success=True,
                spoken_response=f"Found '{top.text}' at ({top.x}, {top.y}), sir.",
                data={
                    "matches": [
                        {
                            "text": m.text,
                            "x": m.x,
                            "y": m.y,
                            "left": m.left,
                            "top": m.top,
                            "right": m.right,
                            "bottom": m.bottom,
                        }
                        for m in matches
                    ]
                },
            )

        if action == "click_text":
            if not self._guard.enabled:
                return CommandResult(
                    success=False,
                    spoken_response="Screen clicks and typing are currently disabled in the tray menu, sir.",
                )
            top = matches[0]
            if is_sensitive_target(top.text) and args.get("confirmed") is not True:
                prompt = f"Shall I click '{top.text}', sir?"
                return CommandResult(
                    success=False,
                    spoken_response=prompt,
                    data={
                        "needs_confirmation": True,
                        "prompt": prompt,
                        "instruction": "Ask the user for verbal confirmation first, then re-call read_screen_text with confirmed=true.",
                    },
                )
            if self._guard.dry_run:
                if self._on_highlight_visual is not None:
                    self._on_highlight_visual(top.left, top.top, top.right, top.bottom)
                elif self._on_click_visual is not None:
                    emit_click_visual(self._on_click_visual, top.x, top.y, top.text)
                return CommandResult(
                    success=True,
                    spoken_response=f"Dry-run preview: would click '{top.text}', sir.",
                    data={"dry_run": True, "text": top.text, "x": top.x, "y": top.y},
                )
            double_click = bool(args.get("double_click", False))
            try:
                self._guard.record_bot_cursor(top.x, top.y)
                emit_click_visual(self._on_click_visual, top.x, top.y, top.text)
                invoke_click_fn(self._click_fn, self._guard, top.x, top.y, "left", double_click)
            except Exception as exc:
                logger.warning("OCR click_text failed at (%d, %d): %s", top.x, top.y, exc)
                return CommandResult(
                    success=False,
                    spoken_response=f"I found '{top.text}', but couldn't click it, sir.",
                )
            return CommandResult(
                success=True,
                spoken_response=f"Clicked '{top.text}', sir.",
                data={"text": top.text, "x": top.x, "y": top.y},
            )

        return CommandResult(
            success=False,
            spoken_response="Unknown OCR action, sir. Use read_all, find_text, or click_text.",
        )
