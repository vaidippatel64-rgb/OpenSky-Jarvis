"""Line-streaming desktop action & annotation DSL inspired by OpenSkydive / SkydiveEvents/1."""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from typing import TypeAlias


class DSLParseError(ValueError):
    """Raised when a streamed DSL line is invalid."""


@dataclass(frozen=True, slots=True)
class DSLClickMark:
    mark_id: int
    expected_name: str = ""
    button: str = "left"
    double_click: bool = False


@dataclass(frozen=True, slots=True)
class DSLClick:
    x: float
    y: float
    button: str = "left"
    double_click: bool = False
    target_description: str = ""


@dataclass(frozen=True, slots=True)
class DSLType:
    text: str
    press_enter: bool = False


@dataclass(frozen=True, slots=True)
class DSLHotkey:
    keys: str


@dataclass(frozen=True, slots=True)
class DSLScroll:
    direction: str = "down"
    amount: int = 3
    x: float | None = None
    y: float | None = None


@dataclass(frozen=True, slots=True)
class DSLWait:
    ms: int


@dataclass(frozen=True, slots=True)
class DSLAnnotate:
    shape: str  # box | circle | arrow | platter
    left: float
    top: float
    right: float
    bottom: float
    label: str = ""


@dataclass(frozen=True, slots=True)
class DSLConfirm:
    prompt: str


@dataclass(frozen=True, slots=True)
class DSLDone:
    summary: str = ""


@dataclass(frozen=True, slots=True)
class DSLFailed:
    reason: str = ""


DSLCommand: TypeAlias = (
    DSLClickMark
    | DSLClick
    | DSLType
    | DSLHotkey
    | DSLScroll
    | DSLWait
    | DSLAnnotate
    | DSLConfirm
    | DSLDone
    | DSLFailed
)

_COORD_PAIR_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*$")
_RECT_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*$"
)


def _clamp_norm(val: float) -> float:
    return max(0.0, min(1000.0, float(val)))


def parse_dsl_line(line: str) -> DSLCommand | None:
    """Parse one DSL line into a typed command AST node, or None for blanks/comments/fences."""
    raw = (line or "").strip()
    if not raw or raw.startswith("#") or raw.startswith("```"):
        return None

    # Split verb and remainder carefully so 'type hello world' preserves raw spacing/punctuation.
    parts = raw.split(None, 1)
    verb = parts[0].strip().lower()
    rest = parts[1].strip() if len(parts) > 1 else ""

    if verb == "done":
        return DSLDone(summary=rest.lstrip(":").strip())
    if verb in ("fail", "failed"):
        return DSLFailed(reason=rest.lstrip(":").strip())
    if verb == "confirm":
        return DSLConfirm(prompt=rest.lstrip(":").strip() or "Shall I proceed, sir?")
    if verb == "type":
        if not rest:
            raise DSLParseError("type requires non-empty text")
        press_enter = False
        text = rest
        if text.startswith("enter:"):
            press_enter = True
            text = text[len("enter:") :].strip()
        elif text.startswith(":"):
            text = text[1:].lstrip()
        return DSLType(text=text, press_enter=press_enter)
    if verb in ("hotkey", "press", "key"):
        if not rest:
            raise DSLParseError("hotkey requires a key combination")
        return DSLHotkey(keys=rest.split()[0].lower())
    if verb == "wait":
        if not rest:
            return DSLWait(ms=250)
        try:
            num = float(rest)
        except ValueError as exc:
            raise DSLParseError(f"invalid wait duration: {rest!r}") from exc
        # Treat values <= 10 as seconds (OpenSkydive syntax) and > 10 as milliseconds.
        ms = int(round(num * 1000.0)) if num <= 10.0 else int(round(num))
        return DSLWait(ms=max(0, min(1500, ms)))
    if verb == "scroll":
        if not rest:
            return DSLScroll(direction="down", amount=3)
        tokens = rest.split()
        first = tokens[0].lower()
        if first in ("down", "up"):
            amt = 3
            if len(tokens) > 1:
                try:
                    amt = max(1, min(10, int(tokens[1])))
                except ValueError:
                    amt = 3
            return DSLScroll(direction=first, amount=amt)
        m_pair = _COORD_PAIR_RE.match(first)
        if m_pair:
            dy = float(m_pair.group(1))
            direction = "up" if dy > 0 else "down"
            amt = max(1, min(10, int(round(abs(dy) / 160.0)) or 3))
            return DSLScroll(direction=direction, amount=amt)
        try:
            dy = float(first)
            direction = "up" if dy > 0 else "down"
            amt = max(1, min(10, int(round(abs(dy) / 160.0)) or 3))
            return DSLScroll(direction=direction, amount=amt)
        except ValueError as exc:
            raise DSLParseError(f"invalid scroll argument: {rest!r}") from exc
    if verb == "click_mark":
        if not rest:
            raise DSLParseError("click_mark requires mark_id")
        try:
            tokens = shlex.split(rest)
        except ValueError:
            tokens = rest.split()
        try:
            mark_id = int(tokens[0].lstrip("#[]").rstrip("]"))
        except ValueError as exc:
            raise DSLParseError(f"invalid mark_id: {tokens[0]!r}") from exc
        button = "left"
        double_click = False
        name_parts: list[str] = []
        for tok in tokens[1:]:
            low = tok.lower()
            if low in ("left", "right") and not name_parts:
                button = low
            elif low in ("double", "2") and not name_parts:
                double_click = True
            elif tok != ":":
                name_parts.append(tok)
        return DSLClickMark(
            mark_id=mark_id,
            expected_name=" ".join(name_parts).strip(),
            button=button,
            double_click=double_click,
        )
    if verb == "click":
        if not rest:
            raise DSLParseError("click requires coordinates 'x,y'")
        tokens = rest.split()
        m_pair = _COORD_PAIR_RE.match(tokens[0])
        if not m_pair:
            raise DSLParseError(f"invalid click coordinates: {tokens[0]!r}")
        x = _clamp_norm(float(m_pair.group(1)))
        y = _clamp_norm(float(m_pair.group(2)))
        button = "left"
        double_click = False
        label_tokens: list[str] = []
        for tok in tokens[1:]:
            low = tok.lower()
            if low in ("left", "right") and not label_tokens:
                button = low
            elif low in ("double", "2") and not label_tokens:
                double_click = True
            elif low == "1" and not label_tokens:
                continue
            elif tok != ":":
                label_tokens.append(tok)
        return DSLClick(
            x=x,
            y=y,
            button=button,
            double_click=double_click,
            target_description=" ".join(label_tokens).strip(),
        )
    if verb in ("circle", "arrow", "box", "platter"):
        label = ""
        body = rest
        if ":" in rest:
            body, label = rest.split(":", 1)
            body = body.strip()
            label = label.strip()
        if not body:
            raise DSLParseError(f"{verb} requires coordinates")
        first_tok = body.split()[0]
        m_rect = _RECT_RE.match(first_tok)
        if m_rect:
            coords = [float(m_rect.group(i)) for i in range(1, 5)]
            if verb == "arrow":
                return DSLAnnotate(
                    shape="arrow",
                    left=_clamp_norm(min(coords[0], coords[2])),
                    top=_clamp_norm(min(coords[1], coords[3])),
                    right=_clamp_norm(max(coords[0], coords[2])),
                    bottom=_clamp_norm(max(coords[1], coords[3])),
                    label=label,
                )
            return DSLAnnotate(
                shape=verb,
                left=_clamp_norm(min(coords[0], coords[2])),
                top=_clamp_norm(min(coords[1], coords[3])),
                right=_clamp_norm(max(coords[0], coords[2])),
                bottom=_clamp_norm(max(coords[1], coords[3])),
                label=label,
            )
        nums = [float(p) for p in first_tok.split(",") if p.strip()]
        if len(nums) == 3:
            cx, cy, rad = nums
            return DSLAnnotate(
                shape=verb,
                left=_clamp_norm(cx - rad),
                top=_clamp_norm(cy - rad),
                right=_clamp_norm(cx + rad),
                bottom=_clamp_norm(cy + rad),
                label=label,
            )
        if len(nums) == 2:
            cx, cy = nums
            return DSLAnnotate(
                shape=verb,
                left=_clamp_norm(cx - 28.0),
                top=_clamp_norm(cy - 28.0),
                right=_clamp_norm(cx + 28.0),
                bottom=_clamp_norm(cy + 28.0),
                label=label,
            )
        raise DSLParseError(f"invalid {verb} coordinates: {first_tok!r}")

    raise DSLParseError(f"unknown DSL command: {verb!r}")


class StreamingDSLFeed:
    """Buffers streamed model text chunks and emits each parsed command on trailing '\\n'."""

    def __init__(self) -> None:
        self._buf = ""

    def reset(self) -> None:
        self._buf = ""

    def feed(self, chunk: str) -> list[DSLCommand]:
        if not chunk:
            return []
        self._buf += chunk
        emitted: list[DSLCommand] = []
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            cmd = parse_dsl_line(line)
            if cmd is not None:
                emitted.append(cmd)
        return emitted

    def flush(self) -> list[DSLCommand]:
        tail = self._buf.strip()
        self._buf = ""
        if not tail:
            return []
        cmd = parse_dsl_line(tail)
        return [cmd] if cmd is not None else []
