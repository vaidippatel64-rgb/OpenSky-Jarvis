"""Base abstractions for modular Jarvis command plugins."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RiskLevel(Enum):
    SAFE = "safe"
    CONFIRM = "confirm"
    DISABLED = "disabled"


@dataclass(frozen=True)
class CommandPattern:
    regex: re.Pattern[str]
    extractor: Callable[[re.Match[str]], dict[str, Any]]


@dataclass(frozen=True)
class CommandSpec:
    name: str
    description: str
    risk: RiskLevel
    parameters: dict[str, Any] = field(default_factory=dict)
    examples: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CommandResult:
    success: bool
    spoken_response: str
    data: dict[str, Any] | None = None


class CommandPlugin(ABC):
    """Contract implemented by every Jarvis command plugin."""

    @property
    @abstractmethod
    def spec(self) -> CommandSpec:
        """Return metadata and risk classification for this command."""

    @property
    @abstractmethod
    def patterns(self) -> list[CommandPattern]:
        """Return regex patterns matched against normalized utterances."""

    def confirm_prompt(self, args: dict[str, Any]) -> str:
        """Spoken confirmation prompt used when risk == RiskLevel.CONFIRM."""
        return f"Shall I proceed with {self.spec.name.replace('_', ' ')}, sir?"

    @abstractmethod
    def execute(self, args: dict[str, Any]) -> CommandResult:
        """Execute the command and return a concise spoken result."""
