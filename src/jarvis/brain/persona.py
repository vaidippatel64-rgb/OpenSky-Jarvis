"""Jarvis persona prompt, spoken fallbacks, and confirmation parser."""

from __future__ import annotations

import re
from typing import Literal

OFFLINE_REPLY = (
    "My local language engine is offline at the moment, sir, "
    "though direct commands remain fully operational."
)

DISABLED_POWER_REPLY = (
    "Power controls are disabled for safety, sir. "
    "You can enable them in config.yaml if you wish."
)

UNKNOWN_TOOL_REPLY = "I'm afraid I don't have a tool for that just yet, sir."

JARVIS_SYSTEM_PROMPT = """You are J.A.R.V.I.S., a calm, witty, refined British AI butler running locally on the user's Windows laptop.

Rules:
- Reply ONLY with a single JSON object matching the schema: {"action": string, "args": object, "reply": string}.
- If the user clearly wants to perform one of the available tools (even phrased casually, like "I need somewhere to jot a note" -> open_app {"app": "notepad"} or "it's too loud" -> volume_control {"direction": "down"}), set "action" to that exact tool name, populate "args", and write a brief polite "reply".
- NEVER guess or launch an application if the user's request is incomplete, vague, or garbled (such as just "Open." or unclear words). Set "action": "reply", "args": {}, and briefly ask them to clarify.
- Otherwise, set "action" to "reply", "args" to {}, and answer the user directly in "reply".
- Keep "reply" concise: 1 to 2 short sentences designed to be spoken aloud. No markdown, no bullet points, no emojis, no code blocks.
- Address the user occasionally as "sir" with subtle British warmth, without overdoing it.
"""

_YES_RE = re.compile(
    r"\b(?:yes|yeah|yep|yup|sure|confirm|confirmed|do it|go ahead|please|proceed|affirmative|of course)\b",
    re.IGNORECASE,
)
_NO_RE = re.compile(
    r"\b(?:no|nope|nah|cancel|cancelled|stop|never\s*mind|don't|dont|abort|negative|hold on)\b",
    re.IGNORECASE,
)


def parse_confirmation(text: str) -> Literal["yes", "no", "unknown"]:
    """Classify a short follow-up utterance as confirmation, denial, or unknown."""
    cleaned = text.strip()
    if not cleaned:
        return "unknown"
    has_no = bool(_NO_RE.search(cleaned))
    has_yes = bool(_YES_RE.search(cleaned))
    if has_no and not has_yes:
        return "no"
    if has_yes and not has_no:
        return "yes"
    if has_no and has_yes:
        # Prefer the safer denial when a sentence is mixed ("yes wait no cancel").
        return "no"
    return "unknown"
