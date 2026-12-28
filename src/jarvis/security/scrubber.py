"""Scrub API keys, bearer tokens, OTPs, and Luhn-valid card numbers before cloud calls."""

from __future__ import annotations

import re

_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_key", re.compile(r"AIza[0-9A-Za-z\-_]{30,}")),
    ("api_key", re.compile(r"sk-(?:or-v1-|proj-)?[0-9A-Za-z\-_]{20,}")),
    ("api_key", re.compile(r"nvapi-[0-9A-Za-z\-_]{20,}")),
    ("github_token", re.compile(r"gh[po]_[0-9A-Za-z]{30,}")),
    ("aws_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("slack_token", re.compile(r"xox[baprs]-[0-9A-Za-z\-]{10,}")),
    ("bearer_token", re.compile(r"Bearer\s+[0-9A-Za-z_\-\.]{20,}")),
)

_OTP_RE = re.compile(
    r"(?i)\b(otp|one[- ]time\s+(?:password|code)|verification\s+code|passcode|security\s+code)\b"
    r"(\s*(?:is|:|#|-)?\s*)\d{4,8}\b"
)

_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,18}\d(?!\d)")


def _passes_luhn(digits: str) -> bool:
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    parity = len(digits) % 2
    for idx, ch in enumerate(digits):
        d = ord(ch) - 48
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (total % 10) == 0


def _redact_card_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    digits = re.sub(r"[ -]", "", raw)
    if _passes_luhn(digits):
        return "[REDACTED:card]"
    return raw


def scrub_sensitive_text(text: str) -> str:
    """Redact API keys, tokens, OTP codes, and Luhn-valid payment cards from text."""
    if not text:
        return ""
    cleaned = text
    for label, pattern in _TOKEN_PATTERNS:
        cleaned = pattern.sub(f"[REDACTED:{label}]", cleaned)
    cleaned = _OTP_RE.sub(r"\1\2[REDACTED:otp]", cleaned)
    cleaned = _CARD_CANDIDATE_RE.sub(_redact_card_match, cleaned)
    return cleaned
