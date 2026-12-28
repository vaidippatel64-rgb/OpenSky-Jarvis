"""Fast single-step WhatsApp helper using leaf-filtered UIA + Ctrl+F verification."""

from __future__ import annotations

import logging
import os
import re
import time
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
    win32_click,
    win32_press_key,
    win32_type_text,
)
from jarvis.vision.ui_tree import UIElementLocator

logger = logging.getLogger(__name__)

_OPEN_WA_CHAT_RE = re.compile(r"^open\s+whatsapp\s+(?:chat|group)\s+(.+)$")
_OPEN_CHAT_ON_WA_RE = re.compile(r"^open\s+(.+?)\s+(?:chat|group)\s+on\s+whatsapp$")
_DRAFT_WA_RE = re.compile(
    r"^(?:draft|write)\s+(?:a\s+)?whatsapp\s+(?:message\s+)?(?:to\s+)?(.+?)\s+saying\s+(.+)$"
)


def _default_focus_whatsapp() -> bool:
    try:
        from jarvis.commands.windows_mgr import focus_window

        return focus_window("WhatsApp") is not None
    except Exception:
        return False


def _default_launch_whatsapp() -> None:
    if hasattr(os, "startfile"):
        os.startfile("whatsapp:")  # type: ignore[attr-defined]


class WhatsAppActionPlugin(CommandPlugin):
    """Fast 1-step WhatsApp chat opener, safe drafter, and confirmed sender."""

    def __init__(
        self,
        guard: UIAutomationGuard,
        locator: UIElementLocator,
        *,
        window_focus_fn: Callable[[], bool] = _default_focus_whatsapp,
        launch_fn: Callable[[], None] = _default_launch_whatsapp,
        click_fn: Callable[[float, float, str, bool], None] = win32_click,
        type_fn: Callable[[str, bool], None] = win32_type_text,
        press_fn: Callable[[str], None] = win32_press_key,
        on_click_visual: Callable[..., None] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._guard = guard
        self._locator = locator
        self._focus_wa = window_focus_fn
        self._launch_wa = launch_fn
        self._click_fn = click_fn
        self._type_fn = type_fn
        self._press_fn = press_fn
        self._on_click_visual = on_click_visual
        self._sleep = sleep_fn
        self._spec = CommandSpec(
            name="whatsapp_action",
            description=(
                "Fast 1-step WhatsApp helper to open any chat or group, draft a message WITHOUT sending, "
                "or send a message after explicit verbal confirmation. ALWAYS prefer this over multi-step clicking for WhatsApp."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'open_chat' (fast 1-step open), 'draft_message' (replace draft without sending), 'clear_draft' (erase draft text), or 'send_message' (requires confirmed=true).",
                "contact": "Exact or partial chat or group name (e.g. 'Friend Circle', 'Alex').",
                "message": "Message text for draft_message or send_message.",
                "append": "Boolean; default false. Keep false to clear any old draft text before typing; set true only to append.",
                "confirmed": "Boolean; MUST be true ONLY after verbal confirmation when action is 'send_message'.",
            },
            examples=[
                "open whatsapp group Friend Circle",
                "draft a whatsapp message to Alex saying I will be there in 10 minutes",
            ],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_OPEN_WA_CHAT_RE,
                extractor=lambda m: {"action": "open_chat", "contact": m.group(1).strip()},
            ),
            CommandPattern(
                regex=_OPEN_CHAT_ON_WA_RE,
                extractor=lambda m: {"action": "open_chat", "contact": m.group(1).strip()},
            ),
            CommandPattern(
                regex=_DRAFT_WA_RE,
                extractor=lambda m: {
                    "action": "draft_message",
                    "contact": m.group(1).strip(),
                    "message": m.group(2).strip(),
                },
            ),
        ]

    def _click_at(self, x: float, y: float, label: str = "") -> None:
        self._guard.record_bot_cursor(x, y)
        emit_click_visual(self._on_click_visual, x, y, label)
        invoke_click_fn(self._click_fn, self._guard, x, y, "left", False)

    def _ensure_whatsapp_focused(self) -> bool:
        if self._focus_wa():
            return True
        try:
            self._launch_wa()
        except Exception as exc:
            logger.warning("Could not launch WhatsApp: %s", exc)
            return False
        for _ in range(6):
            self._sleep(0.25)
            if self._focus_wa():
                return True
        return False

    def _find_sidebar_chat(self, contact: str, y_min: int = 150) -> Any | None:
        try:
            matches = self._locator.find_elements(
                query=contact,
                window="WhatsApp",
                max_results=3,
                region_x_max=480,
                region_y_min=y_min,
                region_y_max=935,
            )
        except TypeError:
            matches = self._locator.find_elements(query=contact, window="WhatsApp", max_results=3)
        if not matches:
            return None
        return matches[0]

    def _list_visible_chats(self) -> list[str]:
        try:
            hits = self._locator.find_elements(
                query="",
                window="WhatsApp",
                max_results=5,
                region_x_max=480,
                region_y_min=170,
                region_y_max=700,
            )
            return [h.name.split(",", 1)[0].strip() for h in hits if h.name.strip()]
        except Exception:
            return []

    def _open_chat(self, contact: str) -> tuple[bool, str, dict[str, Any]]:
        if not contact:
            return (False, "Which WhatsApp chat or group should I open, sir?", {})
        if not self._ensure_whatsapp_focused():
            return (False, "I couldn't bring WhatsApp to the front, sir.", {})

        # Fast path: chat is already visible in the left sidebar.
        hit = self._find_sidebar_chat(contact, y_min=150)
        if hit is not None:
            chat_label = hit.name.split(",", 1)[0].strip() or contact
            self._click_at(hit.x, hit.y, label=chat_label)
            return (
                True,
                f"Opened {chat_label}, sir.",
                {"x": hit.x, "y": hit.y, "matched_name": hit.name, "used_search": False},
            )

        # Fallback: focus WhatsApp search bar (UIA fast_first or Ctrl+F) and filter.
        search_box = None
        try:
            sb_hits = self._locator.find_elements(
                query="Search",
                window="WhatsApp",
                control_type="edit",
                max_results=1,
                fast_first=True,
            )
            search_box = sb_hits[0] if sb_hits else None
        except Exception:
            search_box = None

        if search_box is not None:
            self._click_at(search_box.x, search_box.y, label="WhatsApp Search")
        else:
            self._press_fn("ctrl+f")
        self._sleep(0.08)
        self._press_fn("ctrl+a")
        self._type_fn(contact, False)
        self._sleep(0.28)

        hit = self._find_sidebar_chat(contact, y_min=170)
        if hit is not None:
            chat_label = hit.name.split(",", 1)[0].strip() or contact
            self._click_at(hit.x, hit.y, label=chat_label)
            return (
                True,
                f"Opened {chat_label}, sir.",
                {"x": hit.x, "y": hit.y, "matched_name": hit.name, "used_search": True},
            )

        # Clear/close the search bar so later typing never lands inside search!
        visible = self._list_visible_chats()
        self._press_fn("escape")
        return (
            False,
            f"I searched WhatsApp for '{contact}', but couldn't verify an exact chat match, sir.",
            {"used_search": True, "contact": contact, "visible_chats": visible},
        )

    def _clear_focused_box(self) -> None:
        self._press_fn("ctrl+a")
        self._sleep(0.03)
        self._press_fn("backspace")
        self._sleep(0.03)

    def _focus_message_box(self) -> tuple[float, float]:
        try:
            hits = self._locator.find_elements(
                query="Type a message",
                window="WhatsApp",
                max_results=1,
                fast_first=True,
            )
            if hits and hits[0].x >= 420 and hits[0].y < 940:
                self._click_at(hits[0].x, hits[0].y, label="Message box")
                return (float(hits[0].x), float(hits[0].y))
        except Exception:
            pass
        try:
            edits = self._locator.find_elements(
                query="",
                window="WhatsApp",
                control_type="edit",
                region_x_min=420,
                region_y_min=780,
                region_y_max=940,
                max_results=3,
            )
            if edits:
                self._click_at(edits[0].x, edits[0].y, label="Message box")
                return (float(edits[0].x), float(edits[0].y))
        except Exception:
            pass
        # Strictly above the Windows 11 taskbar (y=944)!
        self._click_at(620, 912, label="Message box")
        return (620.0, 912.0)

    def execute(self, args: dict[str, Any]) -> CommandResult:
        if not self._guard.enabled:
            return CommandResult(
                success=False,
                spoken_response="Screen clicks and typing are currently disabled in the tray menu, sir.",
            )
        action = str(args.get("action") or "open_chat").strip().lower()
        contact = str(args.get("contact") or "").strip()
        message = str(args.get("message") or "").strip()

        if action == "open_chat":
            if self._guard.dry_run:
                if not contact:
                    return CommandResult(
                        success=False,
                        spoken_response="Which WhatsApp chat or group should I open, sir?",
                    )
                return CommandResult(
                    success=True,
                    spoken_response=f"Dry-run preview: would open WhatsApp chat {contact}, sir.",
                    data={"dry_run": True, "action": "open_chat", "contact": contact},
                )
            ok, msg, data = self._open_chat(contact)
            return CommandResult(success=ok, spoken_response=msg, data=data)

        if action == "clear_draft" or (action == "draft_message" and "message" in args and not message):
            if self._guard.dry_run:
                suffix = f" for {contact}" if contact else ""
                return CommandResult(
                    success=True,
                    spoken_response=f"Dry-run preview: would clear the WhatsApp draft{suffix}, sir.",
                    data={"dry_run": True, "action": "clear_draft", "contact": contact, "cleared": True},
                )
            data = {}
            if contact:
                ok, open_msg, open_data = self._open_chat(contact)
                if not ok:
                    return CommandResult(success=False, spoken_response=open_msg, data=open_data)
                data.update(open_data)
                self._sleep(0.12)
            elif not self._ensure_whatsapp_focused():
                return CommandResult(
                    success=False,
                    spoken_response="I couldn't bring WhatsApp to the front, sir.",
                )
            bx, by = self._focus_message_box()
            self._sleep(0.06)
            self._clear_focused_box()
            data.update({"action": "clear_draft", "cleared": True, "x": bx, "y": by})
            return CommandResult(
                success=True,
                spoken_response="Cleared the WhatsApp draft, sir.",
                data=data,
            )

        if action in ("draft_message", "send_message"):
            append = bool(args.get("append", False))
            if not message:
                return CommandResult(
                    success=False,
                    spoken_response="What message would you like me to write, sir?",
                )
            if action == "send_message" and args.get("confirmed") is not True:
                target_label = contact or "this chat"
                prompt = f"Shall I send '{message}' to {target_label} on WhatsApp, sir?"
                return CommandResult(
                    success=False,
                    spoken_response=prompt,
                    data={
                        "needs_confirmation": True,
                        "prompt": prompt,
                        "instruction": (
                            "Ask the user for verbal confirmation first, then re-call "
                            "whatsapp_action with action='send_message' and confirmed=true only if they say yes."
                        ),
                    },
                )
            if self._guard.dry_run:
                target_label = contact or "this chat"
                verb = "send" if action == "send_message" else "draft"
                suffix = "" if action == "send_message" else " without sending"
                return CommandResult(
                    success=True,
                    spoken_response=f"Dry-run preview: would {verb} a WhatsApp message to {target_label}{suffix}, sir.",
                    data={
                        "dry_run": True,
                        "action": action,
                        "contact": contact,
                        "message": message,
                        "drafted": action == "draft_message",
                        "sent": False,
                    },
                )
            data: dict[str, Any] = {}
            if contact:
                ok, open_msg, open_data = self._open_chat(contact)
                if not ok:
                    return CommandResult(success=False, spoken_response=open_msg, data=open_data)
                data.update(open_data)
                self._sleep(0.15)
            elif not self._ensure_whatsapp_focused():
                return CommandResult(
                    success=False,
                    spoken_response="I couldn't bring WhatsApp to the front, sir.",
                )

            bx, by = self._focus_message_box()
            self._sleep(0.08)
            if not append:
                self._clear_focused_box()
            self._type_fn(message, False)
            data["x"] = bx
            data["y"] = by
            data["drafted"] = True
            if action == "draft_message":
                label = f" for {contact}" if contact else ""
                return CommandResult(
                    success=True,
                    spoken_response=f"Drafted your message{label} without sending, sir.",
                    data=data,
                )

            self._sleep(0.08)
            self._press_fn("enter")
            data["sent"] = True
            label = f" to {contact}" if contact else ""
            return CommandResult(
                success=True,
                spoken_response=f"Sent your WhatsApp message{label}, sir.",
                data=data,
            )

        return CommandResult(
            success=False,
            spoken_response="Unknown WhatsApp action, sir. Use open_chat, draft_message, clear_draft, or send_message.",
        )
